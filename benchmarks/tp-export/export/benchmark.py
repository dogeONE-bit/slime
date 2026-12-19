"""TP/ETP reconstruction and Qwen HF export from model-shaped BF16 shards."""

import argparse
import gc
import hashlib
import json
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

import baseline
import candidate

ROOT = Path(__file__).resolve().parent
MIB = 1 << 20
CONFIG = {
    "qwen3-4b": (2560, 9728, 36, 8, False),
    "qwen3-8b": (4096, 12288, 36, 8, True),
    "qwen3-30b-a3b-experts-2layers": (2048, 768, 2, 4, False),
}


def model_specs(model):
    hidden, ff, layers, groups, untied = CONFIG[model]
    if "experts" in model:
        for layer in range(layers):
            prefix = f"module.module.decoder.layers.{layer}.mlp.experts."
            for expert in range(128):
                yield prefix + f"linear_fc1.weight{expert}", (2 * ff, hidden), 0, 2
                # Megatron grouped FC2 declares 0 and splits the hidden projection on dimension 1.
                yield prefix + f"linear_fc2.weight{expert}", (hidden, ff), 0, 1
        return
    yield "module.module.embedding.word_embeddings.weight", (151936, hidden), 0, 1
    if untied:
        yield "module.module.output_layer.weight", (151936, hidden), 0, 1
    yield "module.module.decoder.final_layernorm.weight", (hidden,), None, 1
    for layer in range(layers):
        p = f"module.module.decoder.layers.{layer}."
        yield p + "self_attention.linear_qkv.weight", (
            (32 + 2 * groups) * 128,
            hidden,
        ), 0, 1
        yield p + "self_attention.linear_proj.weight", (hidden, 32 * 128), 1, 1
        yield p + "self_attention.linear_qkv.layer_norm_weight", (hidden,), None, 1
        yield p + "self_attention.q_layernorm.weight", (128,), None, 1
        yield p + "self_attention.k_layernorm.weight", (128,), None, 1
        yield p + "mlp.linear_fc1.weight", (2 * ff, hidden), 0, 2
        yield p + "mlp.linear_fc1.layer_norm_weight", (hidden,), None, 1
        yield p + "mlp.linear_fc2.weight", (hidden, ff), 1, 1


def materialize(model, seed, buffer_mib):
    generator = torch.Generator(device="cuda").manual_seed(seed * 100 + dist.get_rank())
    weights, infos = {}, []
    for name, full_shape, dim, stride in sorted(model_specs(model)):
        shape = list(full_shape)
        if dim is None:
            local = torch.ones(shape, dtype=torch.bfloat16, device="cuda")
        else:
            world = (
                candidate.mpu.get_expert_tensor_parallel_world_size() if ".experts." in name else dist.get_world_size()
            )
            split_dim = 1 if "linear_fc2" in name else dim
            assert shape[split_dim] % world == 0
            shape[split_dim] //= world
            local = torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
        attrs = dict(
            tensor_model_parallel=dim is not None,
            partition_dim=dim,
            partition_stride=stride,
            partition_sections=None,
        )
        for key, val in attrs.items():
            setattr(local, key, val)
        weights[name] = local
        infos.append(
            SimpleNamespace(
                name=name,
                attrs=attrs,
                src_rank=dist.get_rank(),
                shape=local.shape,
                dtype=local.dtype,
                size=local.nbytes,
            )
        )
    buckets = candidate.pack_param_info_buckets(infos, buffer_mib * MIB)
    hidden, _, _, groups, _ = CONFIG[model]
    decoder = SimpleNamespace(
        num_attention_heads=32,
        num_query_groups=groups,
        hidden_size=hidden,
        kv_channels=128,
    )
    return weights, buckets, decoder


def check_layouts():
    rows = 16 * dist.get_world_size()
    inputs, expected = [], []
    for name, dim, stride, sections in (
        ("linear_qkv.weight", 0, 1, None),
        ("linear_proj.weight", 1, 1, None),
        ("linear_fc1.weight", 0, 2, None),
        ("linear_fc1.bias", 0, 2, None),
        ("mlp.experts.linear_fc2.weight0", 0, 1, None),
        ("mlp.experts.linear_fc1.weight0", 0, 2, None),
        ("in_proj.weight", 0, 1, (rows // 4, rows // 2, rows // 4)),
        ("shared_experts.linear_fc1.weight", 0, 1, (rows,)),
        ("norm.weight", None, 1, None),
    ):
        group = candidate.mpu.etp_group if ".experts." in name else dist.group.WORLD
        full = torch.arange(rows * 32, device="cuda", dtype=torch.float32).view(rows, 32)
        if "bias" in name:
            full = full[:, 0].contiguous()
        local = candidate._tensor_parallel_shard(
            name,
            full,
            parallel_size=dist.get_world_size(group) if dim is not None else 1,
            parallel_rank=dist.get_rank(group),
            partition_dim=dim,
            partition_stride=stride,
            partition_sections=sections,
        )
        if name == "linear_proj.weight":
            local = local.T.contiguous().T
        local.tensor_model_parallel = dim is not None
        local.partition_dim, local.partition_stride, local.partition_sections = (
            dim,
            stride,
            sections,
        )
        inputs.append((SimpleNamespace(name=name, attrs=dict(partition_sections=sections)), local))
        expected.append(full)
    for result in (
        [candidate.all_gather_param(i.name, t) for i, t in inputs],
        candidate.all_gather_params_async(inputs),
    ):
        for actual, full, (info, _) in zip(result, expected, inputs, strict=True):
            assert torch.equal(actual, full), info.name
            assert actual.is_contiguous(), info.name
            assert getattr(actual, "partition_sections", None) == info.attrs["partition_sections"], info.name


def export_bucket(module, bucket, weights, decoder, mode):
    if mode == "async":
        params = module._get_megatron_full_params(bucket, weights)
    else:
        params = [module.all_gather_param(i.name, weights[i.name]) for i in bucket]
    hf = []
    for info, full in zip(bucket, params, strict=True):
        convert = module.convert_qwen3moe_to_hf if ".experts." in info.name else module.convert_qwen2_to_hf
        hf.extend(convert(decoder, info.name, full))
    return hf


def verify_export(weights, buckets, decoder, mode):
    count = size = 0
    for bucket in buckets:
        ref, new = [export_bucket(m, bucket, weights, decoder, mode) for m in (baseline, candidate)]
        for (name, old), (new_name, result) in zip(ref, new, strict=True):
            assert name == new_name and old.dtype == result.dtype and old.shape == result.shape, name
            assert torch.equal(
                old.contiguous().view(torch.uint8),
                result.contiguous().view(torch.uint8),
            ), name
            count += 1
            size += old.nbytes
        del ref, new
    return dict(hf_tensors=count, hf_bytes=size, bucket_count=len(buckets), bytewise_equal=True)


def measure(module, inputs, mode, inner):
    weights, buckets, decoder = inputs
    dist.barrier()
    torch.cuda.synchronize()
    start_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(inner):
        for bucket in buckets:
            export_bucket(module, bucket, weights, decoder, mode)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000 / inner
    peak = (torch.cuda.max_memory_allocated() - start_mem) / MIB
    metrics = torch.tensor([elapsed, peak], dtype=torch.float64, device="cuda")
    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
    ms, mib = metrics.tolist()
    return dict(ms=ms, extra_peak_mib=mib)


def report(event, **fields):
    if dist.get_rank() == 0:
        print(json.dumps(dict(event=event, **fields), sort_keys=True), flush=True)


def summarize(rows):
    def median(variant, field):
        return statistics.median(row[variant][field] for row in rows)

    result = {}
    for metric in ("ms", "extra_peak_mib"):
        old, new = median("baseline", metric), median("candidate", metric)
        savings = [100 * (1 - row["candidate"][metric] / row["baseline"][metric]) for row in rows]
        result[metric] = dict(
            baseline_median=old,
            candidate_median=new,
            reduction_percent=100 * (1 - new / old),
            paired_median_percent=statistics.median(savings),
            paired_wins=sum(s > 0 for s in savings),
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(CONFIG), default=list(CONFIG))
    parser.add_argument("--modes", nargs="+", choices=["async", "sync"], default=["async", "sync"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--inner", type=int, default=2)
    parser.add_argument("--buffer-mib", type=int, default=512)
    args = parser.parse_args()
    assert min(args.warmup, args.pairs, args.inner, args.buffer_mib) > 0
    assert torch.cuda.is_available() and dist.is_nccl_available(), "This experiment requires CUDA and NCCL"
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        assert world in {2, 4, 8} and world == int(os.environ["LOCAL_WORLD_SIZE"])
        manifest = json.loads((ROOT / "manifest.json").read_text())
        for name, sha in manifest["files"].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
        etp = max(2, world // 2)
        group = dist.group.WORLD
        if etp != world:
            for start in range(0, world, etp):
                members = list(range(start, start + etp))
                current = dist.new_group(members, backend="nccl")
                if rank in members:
                    group = current
        candidate.mpu.etp_group = baseline.mpu.etp_group = group
        report(
            "setup",
            tp=world,
            etp=etp,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            nccl=torch.cuda.nccl.version(),
            args=vars(args),
            head=manifest["head"],
            files=manifest["files"],
        )
        check_layouts()
        dist.barrier()
        # ETP=1 must leave expert weights alone even when dense TP is enabled.
        for member in range(world):
            singleton = dist.new_group([member], backend="nccl")
            if rank == member:
                local_group = singleton
        candidate.mpu.etp_group = local_group
        check_layouts()
        candidate.mpu.etp_group = group
        dist.barrier()
        report("layout_checks_passed", etp_checked=[1, etp])
        for model in args.models:
            by_mode = {m: [] for m in args.modes}
            for seed in args.seeds:
                gc.collect()
                torch.cuda.empty_cache()
                inputs = materialize(model, seed, args.buffer_mib)
                for mode in args.modes:
                    case = dict(model=model, mode=mode, seed=seed)
                    check = verify_export(*inputs, mode)
                    dist.barrier()
                    report("verified", **case, **check)
                    for _ in range(args.warmup):
                        for module in (baseline, candidate):
                            measure(module, inputs, mode, 1)
                    for pair in range(args.pairs):
                        order = [baseline, candidate] if pair % 2 == 0 else [candidate, baseline]
                        row = {module.__name__: measure(module, inputs, mode, args.inner) for module in order}
                        by_mode[mode].append(row)
                        report(
                            "pair",
                            **case,
                            pair=pair,
                            order=[m.__name__ for m in order],
                            **row,
                        )
                del inputs
            for mode, rows in by_mode.items():
                report(
                    "summary",
                    model=model,
                    mode=mode,
                    pairs=len(rows),
                    **summarize(rows),
                )
        report("complete")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
