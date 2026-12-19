"""Roundtrip live HF models through Slime TP2 weight export on CUDA."""

import argparse
import copy
import gc
import hashlib
import importlib
import json
import os
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parent
MIB = 1 << 20
VARIANTS = ("baseline", "candidate")
# hidden, FFN, layers, query groups, tie LM head, MoE
SPECS = {
    "4b": (2560, 9728, 36, 8, True, False),
    "8b": (4096, 12288, 36, 8, False, False),
    "moe8": (2048, 6144, 8, 4, False, True),
}


def log(event, **data):
    if dist.get_rank() == 0:
        print(json.dumps(dict(event=event, **data), ensure_ascii=False), flush=True)


def shim(name, **attrs):
    mod = ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def install_runtime():
    # Only topology, metadata and unused serialization/initialization hooks are supplied.
    mpu = SimpleNamespace(
        get_tensor_model_parallel_world_size=dist.get_world_size,
        get_tensor_model_parallel_group=lambda: dist.group.WORLD,
        get_expert_tensor_parallel_world_size=dist.get_world_size,
        get_expert_tensor_parallel_group=lambda: dist.group.WORLD,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_expert_model_parallel_world_size=lambda: 1,
    )
    shim("megatron")
    shim("megatron.core", mpu=mpu)
    shim("megatron.core.transformer")
    shim("megatron.core.transformer.transformer_layer", get_transformer_layer_offset=None)
    shim("slime")
    shim("slime.utils", accelerator=torch.cuda)
    shim("slime.utils.types", ParamInfo=SimpleNamespace)
    shim("slime.utils.distributed_utils", get_gloo_group=None)
    shim("slime.backends")
    shim("slime.backends.megatron_utils")
    sys.modules["slime.backends.megatron_utils.misc_utils"] = importlib.import_module("baseline.misc_utils")
    for variant in VARIANTS:
        shim(variant + ".sglang", monkey_patch_torch_reductions=lambda: None)
    modules = {v: importlib.import_module(v + ".update_weight.hf_weight_iterator_direct") for v in VARIANTS}
    for module in modules.values():
        module.tqdm = lambda seq, **kw: seq
    return modules


def make_model(kind, seed):
    from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    hidden, ff, layers, groups, tied, moe = SPECS[kind]
    cfg = (Qwen3MoeConfig if moe else Qwen3Config)(
        hidden_size=hidden,
        intermediate_size=ff,
        num_hidden_layers=layers,
        num_attention_heads=32,
        num_key_value_heads=groups,
        head_dim=128,
        vocab_size=151936,
        tie_word_embeddings=tied,
        rope_theta=1000000.0,
        use_cache=False,
        attention_dropout=0.0,
        attn_implementation="sdpa",
        **(
            dict(num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768, norm_topk_prob=True) if moe else {}
        ),
    )
    cfg.head_dim = 128
    torch.manual_seed(seed)
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            model = (Qwen3MoeForCausalLM if moe else Qwen3ForCausalLM)(cfg).eval()
    finally:
        torch.set_default_dtype(dtype)
    for p in model.parameters():
        assert p.dtype == torch.bfloat16 and p.is_cuda
        dist.broadcast(p.data, src=0)
    return model


def megatron_layout(kind):
    _, _, layers, _, tied, moe = SPECS[kind]
    yield "module.module.embedding.word_embeddings.weight", 0, 1
    if not tied:
        yield "module.module.output_layer.weight", 0, 1
    yield "module.module.decoder.final_layernorm.weight", None, 1
    for idx in range(layers):
        prefix = f"module.module.decoder.layers.{idx}."
        for suffix, dim in (
            ("linear_qkv.weight", 0),
            ("linear_proj.weight", 1),
            ("linear_qkv.layer_norm_weight", None),
            ("q_layernorm.weight", None),
            ("k_layernorm.weight", None),
        ):
            yield prefix + "self_attention." + suffix, dim, 1
        if moe:
            yield prefix + "pre_mlp_layernorm.weight", None, 1
            yield prefix + "mlp.router.weight", None, 1
            for expert in range(128):
                yield prefix + f"mlp.experts.linear_fc1.weight{expert}", 0, 2
                yield prefix + f"mlp.experts.linear_fc2.weight{expert}", 0, 1
        else:
            yield prefix + "mlp.linear_fc1.layer_norm_weight", None, 1
            yield prefix + "mlp.linear_fc1.weight", 0, 2
            yield prefix + "mlp.linear_fc2.weight", 1, 1


class Reader(dict):
    get_tensor = dict.__getitem__


@torch.no_grad()
def shard(kind, source):
    from baseline.hf_to_megatron.common import _tensor_parallel_shard
    from baseline.hf_to_megatron.qwen import qwen_hf_tensor, qwen_moe_hf_tensor

    read = qwen_moe_hf_tensor if kind == "moe8" else qwen_hf_tensor
    reader = Reader(source.named_parameters())
    weights, infos = {}, []
    for name, dim, stride in sorted(megatron_layout(kind)):
        full = read(name, reader, source.config)
        part = _tensor_parallel_shard(
            name,
            full,
            parallel_size=2 if dim is not None else 1,
            parallel_rank=dist.get_rank(),
            partition_dim=dim,
            partition_stride=stride,
        )
        if dim is None:
            part = part.detach().clone()
        weights[name] = part
        attrs = dict(
            tensor_model_parallel=dim is not None,
            partition_dim=dim,
            partition_stride=stride,
            partition_sections=None,
            parallel_mode=None,
        )
        infos.append(
            SimpleNamespace(
                name=name, shape=part.shape, dtype=part.dtype, src_rank=dist.get_rank(), size=part.nbytes, attrs=attrs
            )
        )
    return weights, infos


def make_iterator(module, kind, infos, bucket):
    cls = module.HfWeightIteratorDirect
    it = cls.__new__(cls)
    h, _, _, g, _, moe = SPECS[kind]
    it.args = SimpleNamespace(
        hidden_size=h, num_attention_heads=32, num_query_groups=g, kv_channels=128, vocab_size=151936, q_lora_rank=None
    )
    it.model_name = "qwen3moe" if moe else "qwen3"
    it.quantization_config = None
    it.transform_ue8m0 = True
    it.megatron_local_param_info_buckets = module.pack_param_info_buckets(infos, bucket * MIB)
    return it


def train_step(model, opt, generator):
    # Real single-step synthetic causal LM training, with gradients averaged across two replicas.
    model.train()
    ids = torch.randint(0, 151936, (2, 128), device="cuda", generator=generator)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    assert torch.isfinite(loss)
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
    model.eval()
    return loss.item()


@torch.no_grad()
def synthetic_update(model, step):
    # Bounded, version-specific changes to every attention block and rotating expert shards.
    for layer in model.model.layers:
        layer.self_attn.q_proj.weight[step % 31 :: 31].neg_()
        layer.self_attn.o_proj.weight[step % 23 :: 23].neg_()
        if hasattr(layer.mlp, "experts"):
            for expert in layer.mlp.experts[step % 8 :: 8]:
                expert.down_proj.weight[step % 19 :: 19].neg_()
        else:
            layer.mlp.down_proj.weight[step % 19 :: 19].neg_()


@torch.no_grad()
def run_one(iterator, weights, receiver, params, ids):
    dist.barrier()
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    seen = set()
    for chunk in iterator.get_hf_weight_chunks(weights):
        for name, value in chunk:
            target = params[name]
            assert target.shape == value.shape and target.dtype == value.dtype, name
            target.copy_(value)
            assert name not in seen, name
            seen.add(name)
        del value, chunk
    assert seen == params.keys(), seen ^ params.keys()
    torch.cuda.synchronize()
    copied = time.perf_counter()
    extra = (torch.cuda.max_memory_allocated() - initial) / MIB
    logits = receiver(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    torch.cuda.synchronize()
    stop = time.perf_counter()
    return logits, [
        (copied - start) * 1000,
        (stop - start) * 1000,
        extra,
        (torch.cuda.max_memory_allocated() - initial) / MIB,
    ]


@torch.no_grad()
def validate(original, targets, outputs, previous, source, ids, oracle_forward):
    for name, ref in original.items():
        for dest in targets.values():
            assert torch.equal(ref, dest[name]), name
    a, b = outputs["baseline"], outputs["candidate"]
    assert torch.isfinite(a).all() and torch.equal(a, b), "receiver outputs diverged"
    if oracle_forward:
        ref = source(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        assert torch.equal(ref, a), "source and receiver logits differ"
    assert previous is None or not torch.equal(previous, a), "stale receiver logits"
    return a


FIELDS = ("receive_ms", "receive_forward_ms", "receive_peak_mib", "receive_forward_peak_mib")


def summarize(rows):
    result = {}
    for key in FIELDS:
        old, new = ([row[v][key] for row in rows] for v in VARIANTS)
        a, b = statistics.median(old), statistics.median(new)
        rel = sorted(100 * (1 - y / x) for x, y in zip(old, new, strict=True))
        result[key] = dict(
            old=a,
            new=b,
            reduction_pct=100 * (1 - b / a),
            paired_p50_pct=statistics.median(rel),
            paired_p10_pct=rel[len(rel) // 10],
            wins=sum(x > 0 for x in rel),
        )
    return result


def experiment(modules, args, kind, seed):
    log("model_start", model=kind, seed=seed)
    source = make_model(kind, seed)
    receivers = {v: copy.deepcopy(source).eval().requires_grad_(False) for v in VARIANTS}
    ref = dict(source.named_parameters())
    targets = {v: dict(m.named_parameters()) for v, m in receivers.items()}
    assert all(ref.keys() == group.keys() for group in targets.values())
    ids = torch.arange(1, 65, device="cuda").view(1, -1)
    gen = torch.Generator(device="cuda").manual_seed(17000 + seed * 10 + dist.get_rank())
    training = kind == "4b"
    opt = torch.optim.SGD(source.parameters(), lr=0.025, foreach=True) if training else None
    step = 0
    previous = None
    log("model_ready", model=kind, parameters=sum(t.numel() for t in ref.values()), n_tensors=len(ref))
    for pressure in ([False] if training else [False, True]):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
        reserve = max(0, free - 18 * 1024 * MIB) if pressure else 0
        ballast = torch.empty(reserve // (256 * MIB) * (256 * MIB), dtype=torch.uint8, device="cuda")
        for bucket in args.buckets:
            case = dict(model=kind, seed=seed, bucket_mib=bucket, pressure=pressure)
            rows = []
            log(
                "case_start",
                **case,
                ballast_mib=ballast.nbytes // MIB,
                allocated_mib=torch.cuda.memory_allocated() / MIB,
            )
            for i in range(-args.warmup, args.pairs):
                step += 1
                if training:
                    loss = train_step(source, opt, gen)
                else:
                    synthetic_update(source, step)
                    loss = None
                weights, infos = shard(kind, source)
                it = {v: make_iterator(m, kind, infos, bucket) for v, m in modules.items()}
                order = VARIANTS if (step + seed) % 2 == 0 else VARIANTS[::-1]
                outputs, measurements = {}, {}
                for v in order:
                    outputs[v], measurements[v] = run_one(it[v], weights, receivers[v], targets[v], ids)
                previous = validate(ref, targets, outputs, previous, source, ids, i in {-1, 0, args.pairs - 1})
                packed = torch.tensor([measurements[v] for v in VARIANTS], device="cuda", dtype=torch.float64)
                dist.all_reduce(packed, op=dist.ReduceOp.MAX)
                row = {
                    v: dict(zip(FIELDS, values, strict=True))
                    for v, values in zip(VARIANTS, packed.tolist(), strict=True)
                }
                if i >= 0:
                    rows.append(row)
                    log("pair", **case, index=i, version=step, order=order, loss=loss, **row)
                del weights, infos, it, outputs
            log(
                "summary",
                **case,
                pairs=len(rows),
                all_weights_equal=True,
                all_logits_equal=True,
                stale_versions=0,
                **summarize(rows),
            )
        del ballast
    log("model_complete", model=kind, seed=seed, steps=step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(SPECS), default=list(SPECS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 53])
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--buckets", nargs="+", type=int, default=[128, 512, 1024])
    args = parser.parse_args()
    assert args.pairs > 0 and args.warmup > 0 and min(args.buckets) > 0
    assert torch.cuda.is_available() and dist.is_nccl_available()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    try:
        assert dist.get_world_size() == 2
        import transformers
        import transformers.utils.import_utils as optional

        optional._torchvision_available = False
        optional._librosa_available = False
        manifest = json.loads((ROOT / "manifest.json").read_text())
        for name, sha in manifest["files"].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
        log(
            "setup",
            args=vars(args),
            head=manifest["head"],
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            nccl=torch.cuda.nccl.version(),
        )
        modules = install_runtime()
        start = time.perf_counter()
        for seed in args.seeds:
            for kind in args.models:
                experiment(modules, args, kind, seed)
                gc.collect()
                torch.cuda.empty_cache()
        log("complete", elapsed_seconds=time.perf_counter() - start)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
