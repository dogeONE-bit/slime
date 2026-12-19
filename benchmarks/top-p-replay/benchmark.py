"""CUDA-only paired measurements of Slime's actor replay path.

Use torchrun. No network or model downloads. This tests policy optimization
on fixed synthetic rollouts, excluding rollout generation and scheduling.
"""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if "LOCAL_RANK" in os.environ:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
sys.path.insert(0, str(ROOT / "tests"))
import _cp_dist_helpers  # noqa: E402, F401
from megatron.core import mpu  # noqa: E402
from slime.backends.megatron_utils import loss as candidate  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Import both unmodified baseline files while sharing unchanged dependencies.
candidate_ppo = sys.modules["slime.utils.ppo_utils"]
try:
    sys.modules["slime.utils.ppo_utils"] = load_module("baseline_ppo", "baseline/ppo_utils.py")
    baseline = load_module("slime.backends.megatron_utils.baseline_loss", "baseline/loss.py")
finally:
    sys.modules["slime.utils.ppo_utils"] = candidate_ppo


def emit(event, **fields):
    if dist.get_rank() == 0:
        print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def max_rank(*values):
    tensor = torch.tensor(values, dtype=torch.float64, device="cuda")
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


class VocabParallelProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden):
        return hidden

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad)
        return grad


class VocabParallelLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local):
        total = local.clone()
        dist.all_reduce(total)
        return total

    @staticmethod
    def backward(ctx, grad):
        return grad


def make_backbone(name, rank, size):
    from transformers import Qwen2Config, Qwen2Model, Qwen3Config, Qwen3Model

    config_type, cls = (Qwen2Config, Qwen2Model) if name.startswith("Qwen2") else (Qwen3Config, Qwen3Model)
    cfg = config_type.from_json_file(str(ROOT / (name + ".json")))
    cfg._attn_implementation = "sdpa"
    cfg.use_cache = False
    model = cls(cfg)
    # Keep a single tied, vocabulary-parallel input/output embedding, with
    # the complete decoder replicated on TP ranks.
    weight = model.get_input_embeddings().weight.detach().chunk(size, 0)[rank].clone()
    model.set_input_embeddings(torch.nn.Embedding.from_pretrained(weight, freeze=False))
    return model.to(device="cuda", dtype=torch.float32).train()


def make_batch(rows, vocab, width, seed):
    # Fixed synthetic ragged support with a variable tail, empty environment
    # spans and sampled targets. No sampler distributions are inferred.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(vocab, (rows,), generator=gen)
    response = rows * 3 // 4
    lengths = torch.randint(1, 2 * width, (response,), generator=gen)
    lengths[::97] = 0
    lengths[29::193] = width * 8
    offsets = F.pad(lengths.cumsum(0), (1, 0))
    ids = torch.randint(vocab, (int(offsets[-1]),), generator=gen)
    active = lengths > 0
    ids[offsets[:-1][active]] = tokens[-response:][active]
    advantages = torch.randn(response, generator=gen) * active
    return dict(
        unconcat_tokens=[tokens.cuda()],
        total_lengths=[rows],
        response_lengths=[response],
        advantages=[advantages.cuda()],
        loss_masks=[active.cuda()],
        rollout_top_p_token_ids=[ids.int()],
        rollout_top_p_token_offsets=[offsets.int()],
    )


def parameters(chunk, temperature):
    return argparse.Namespace(
        allgather_cp=False,
        rollout_temperature=temperature,
        rollout_top_p=0.95,
        log_probs_chunk_size=chunk,
        entropy_coef=0.0,
        use_rollout_logprobs=False,
        use_opsm=False,
        advantage_estimator="grpo",
        eps_clip=0.2,
        eps_clip_high=0.28,
        eps_clip_c=None,
        get_mismatch_metrics=False,
        use_tis=False,
        use_kl_loss=False,
        use_score_centering=False,
        calculate_per_token_loss=True,
    )


def measure(case, options, budget):
    name, rows, width, chunk, temperature, seed = case
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(seed)
    vocab = 151936
    assert vocab % world == 0
    local = vocab // world
    args = parameters(chunk, temperature)
    batch = make_batch(rows, vocab, width, seed + 1)
    tokens = batch["unconcat_tokens"][0]
    mask = batch["loss_masks"][0]
    num_valid = mask.sum()
    simple = name in ("old_policy", "actor_loss")
    inference = name == "old_policy"
    fixed = model = opt = None
    if simple:
        fixed = torch.randn(
            (1, rows, local), device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed + rank)
        )
        fixed.requires_grad_(not inference)
    else:
        model = make_backbone(name, rank, world)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0, fused=True)
        original = [p.detach().clone() for p in model.parameters()]

    def logits():
        if simple:
            return fixed
        ids = tokens - rank * local
        embedding = model.get_input_embeddings()
        part = embedding(ids.clamp(0, local - 1))
        part = part.masked_fill(((ids < 0) | (ids >= local))[:, None], 0)
        inputs = VocabParallelLookup.apply(part)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model(inputs_embeds=inputs[None], use_cache=False).last_hidden_state
            output = F.linear(VocabParallelProjection.apply(hidden), embedding.weight)
        return output.float()

    def old(module):
        with torch.no_grad():
            _, out = module.get_log_probs_and_entropy(
                logits(),
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=batch["total_lengths"],
                response_lengths=batch["response_lengths"],
                top_p_token_ids=batch["rollout_top_p_token_ids"],
                top_p_token_offsets=batch["rollout_top_p_token_offsets"],
                with_entropy=False,
            )
            return out["log_probs"][0]

    def reduce_loss(per_token):
        return (per_token * mask).sum() / num_valid

    def step(module):
        if inference:
            return old(module)
        if simple:
            fixed.grad = None
        else:
            opt.zero_grad(set_to_none=True)
        objective, metrics = module.policy_loss_function(args, batch, logits(), reduce_loss)
        objective.backward()
        if not simple:
            opt.step()
        return torch.stack([metrics[k] for k in ("loss", "pg_loss", "entropy_loss", "ppo_kl")])

    @torch.no_grad()
    def reset():
        if simple:
            fixed.grad = None
            return
        opt.zero_grad(set_to_none=True)
        for p, value in zip(model.parameters(), original, strict=True):
            p.copy_(value)
        for state in opt.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    value.zero_()

    def gradients():
        return [fixed.grad] if simple else [p.grad for p in model.parameters() if p.grad is not None]

    # All parity checks are performed on CUDA, before warmups and timing.
    prior = old(baseline)
    replay = old(candidate)
    delta = (replay - prior).abs().max()
    batch["log_probs"] = [prior]
    try:
        reference = step(baseline)
        if not inference:
            if simple:
                ref_grads = [fixed.grad]
            else:
                # Store reference tensors on the host while running the other arm.
                ref_grads = [g.cpu() for g in gradients()]
        reset()
        updated = step(candidate)
        grad_err = torch.zeros((), device="cuda", dtype=torch.float64)
        grad_norm = torch.zeros_like(grad_err)
        if not inference:
            for g, ref in zip(gradients(), ref_grads, strict=True):
                for left, right in zip(g.view(-1).split(2**21), ref.view(-1).split(2**21), strict=True):
                    right = right.cuda()
                    grad_err += (left - right).square().sum(dtype=torch.float64)
                    grad_norm += right.square().sum(dtype=torch.float64)
            del ref_grads, ref, left, right, g
        worst = max_rank(
            delta.item(),
            (reference - updated).abs().max().item(),
            (grad_err / grad_norm.clamp_min(1e-28)).sqrt().item(),
        )
        sparse = 64 * batch["rollout_top_p_token_ids"][0].numel() <= rows * local
        emit(
            "parity",
            case=case,
            max_abs_logp=worst[0],
            max_abs_metric=worst[1],
            max_relative_gradient_l2=worst[2],
            sparse=sparse,
            support=batch["rollout_top_p_token_ids"][0].numel(),
        )
        if not (worst[0] <= 8e-6 and worst[1] <= 8e-6 and worst[2] <= (2e-5 if simple else 0.005)):
            raise RuntimeError("GPU parity gate failed")
        for module in (baseline, candidate):
            reset()
            for _ in range(options.warmup):
                step(module)
        reset()
        torch.cuda.synchronize()
        timings = {"base": [], "patch": []}
        peaks = {"base": [], "patch": []}
        start_time = time.monotonic()
        for block in range(options.blocks):
            order = [("base", baseline), ("patch", candidate)]
            if block % 2:
                order.reverse()
            ends = {}
            for key, module in order:
                reset()
                torch.cuda.synchronize()
                dist.barrier()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(options.steps):
                    end = step(module)
                torch.cuda.synchronize()
                elapsed = 1e3 * (time.perf_counter() - t0) / options.steps
                ends[key] = end
                ms, mem = max_rank(elapsed, torch.cuda.max_memory_allocated() / 2**20)
                timings[key].append(ms)
                peaks[key].append(mem)
            drift = (ends["base"] - ends["patch"]).abs().max().item()
            drift, elapsed = max_rank(drift, time.monotonic() - start_time)
            emit(
                "pair",
                case=case,
                block=block,
                base_ms=timings["base"][-1],
                patch_ms=timings["patch"][-1],
                base_peak_mib=peaks["base"][-1],
                patch_peak_mib=peaks["patch"][-1],
                final_metric_drift=drift,
            )
            if not drift < (8e-6 if simple else 2e-3):
                raise RuntimeError("paired optimization trajectory diverged")
            if elapsed > budget and block + 1 >= options.min_blocks:
                break
        reductions = [100 * (1 - b / a) for a, b in zip(timings["base"], timings["patch"], strict=True)]
        emit(
            "summary",
            case=case,
            blocks=len(reductions),
            base_p50_ms=statistics.median(timings["base"]),
            patch_p50_ms=statistics.median(timings["patch"]),
            paired_reduction_pct=statistics.median(reductions),
            faster_blocks=sum(x > 0 for x in reductions),
            base_peak_mib=max(peaks["base"]),
            patch_peak_mib=max(peaks["patch"]),
        )
    finally:
        if opt is not None:
            opt.zero_grad(set_to_none=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="Qwen2.5-0.5B-Instruct,Qwen3-0.6B")
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--blocks", type=int, default=60)
    parser.add_argument("--min-blocks", type=int, default=10)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seeds", default="402,2026")
    options = parser.parse_args()
    if not torch.cuda.is_available() or not dist.is_nccl_available():
        raise SystemExit("CUDA + NCCL required")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        if world not in (1, 2, 4, 8):
            raise ValueError("use 1, 2, 4 or 8 participating GPUs for this TP layout")
        mpu.get_tensor_model_parallel_group = lambda: dist.group.WORLD
        mpu.get_tensor_model_parallel_rank = lambda: rank
        mpu.get_context_parallel_world_size = lambda: 1
        mpu.get_context_parallel_rank = lambda: 0
        free = torch.tensor(torch.cuda.mem_get_info()[0], device="cuda")
        dist.all_reduce(free, op=dist.ReduceOp.MIN)
        roomy = free.item() > 36 * 2**30
        version = None
        if options.models:
            import transformers

            version = transformers.__version__
        emit(
            "setup",
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            nccl=torch.cuda.nccl.version(),
            free_bytes=free.item(),
            tp=world,
            cp=1,
            transformers=version,
            source=(ROOT / "HEAD").read_text().strip(),
            patch=hashlib.sha256((ROOT / "replay.patch").read_bytes()).hexdigest(),
            options=vars(options),
        )
        cases = [
            (stage, rows, width, chunk, temp, 771)
            for stage in ("old_policy", "actor_loss")
            for rows, width, chunk, temp in [
                (1024, 16, 128, 0.8),
                (2048, 128, 512, 1.0),
                (4096 if roomy or world >= 2 else 2048, 256, 128, 0.8),
                (1024, 64, -1, 1.0),
            ]
        ]
        for seed in map(int, options.seeds.split(",")):
            for name in filter(bool, options.models.split(",")):
                for rows, width, chunk, temp in [
                    (1024, 16, 128, 0.8),
                    (2048 if roomy or world >= 2 else 1024, 128, 512, 0.8),
                    (4096 if roomy else 1024, 64, 128, 1.0),
                ]:
                    cases.append((name, rows, width, chunk, temp, seed))
        t0 = time.monotonic()
        for i, case in enumerate(cases):
            (elapsed,) = max_rank(time.monotonic() - t0)
            if elapsed >= options.seconds:
                raise RuntimeError("budget exhausted before completing the case matrix")
            budget = (options.seconds - elapsed) / (len(cases) - i)
            if case[0] in ("old_policy", "actor_loss"):
                budget *= 0.25
            emit("begin", case=case, budget=budget)
            measure(case, options, budget)
            gc.collect()
            torch.cuda.empty_cache()
        emit("complete", cases=len(cases), seconds=time.monotonic() - t0)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
