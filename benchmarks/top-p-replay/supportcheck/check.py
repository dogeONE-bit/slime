"""Optional CUDA-only support distribution and optimizer-step stress checks for slime-replay."""

import argparse
import gc
import math
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from fetch import MODELS, verify

BUNDLE = Path(os.environ.get("SLIME_BUNDLE", Path.cwd())).resolve()
if not (BUNDLE / "baseline/loss.py").is_file():
    raise SystemExit("Run from the extracted slime-replay directory, or set SLIME_BUNDLE")
sys.path.insert(0, str(BUNDLE))
from benchmark import (  # noqa: E402
    VocabParallelLookup,
    VocabParallelProjection,
    baseline,
    candidate,
    emit,
    max_rank,
    mpu,
    parameters,
)

V = 151936


def share(data, dtype=torch.long):
    """Share a variable-size flat CUDA array without serializing Python objects."""
    rank = dist.get_rank()
    n = torch.tensor([data.numel() if rank == 0 else 0], dtype=torch.long, device="cuda")
    dist.broadcast(n, 0)
    buf = (
        data.contiguous().to(device="cuda", dtype=dtype).view(-1)
        if rank == 0
        else torch.empty(int(n.item()), device="cuda", dtype=dtype)
    )
    dist.broadcast(buf, 0)
    return buf


@torch.no_grad()
def nucleus(scores, temp, top_p, entries=None):
    """Match Transformers' ascending top-p convention. Exact-size cases deliberately use top-k."""
    lengths, flat = [], []
    n = scores.shape[0]
    for start in range(0, n, 32):
        chunk = scores[start : start + 32].float() / temp
        values, ids = chunk.sort(dim=-1)
        if entries is None:
            keep = values.softmax(-1).cumsum(-1) > 1 - top_p
            keep[:, -1] = True
        else:
            rows = torch.arange(start, start + len(chunk), device="cuda")
            width = entries // n + (rows < entries % n).long()
            keep = torch.arange(V, device="cuda")[None, :] >= (V - width[:, None])
        lengths.append(keep.sum(1))
        flat.append(ids[keep].int())
    return torch.cat(lengths), torch.cat(flat)


def split_batch(seqs, responses, lengths, ids):
    offsets = F.pad(lengths.cumsum(0), (1, 0)).cpu()
    ids = ids.cpu()
    supports, spans = [], []
    start = 0
    for r in responses:
        local = offsets[start : start + r + 1]
        supports.append(ids[int(local[0]) : int(local[-1])])
        spans.append((local - local[0]).int())
        start += r
    assert start == len(lengths)
    return dict(
        total_lengths=[len(seq) for seq in seqs],
        unconcat_tokens=seqs,
        response_lengths=responses,
        advantages=[torch.sin(torch.arange(r, device="cuda") * 0.71 + i + 0.31) for i, r in enumerate(responses)],
        rollout_top_p_token_ids=supports,
        rollout_top_p_token_offsets=spans,
    )


@torch.no_grad()
def synthetic(rows, local):
    # Long-tailed Zipf rows, alternating between peaked and high-entropy positions.
    rank = dist.get_rank()
    n = rows * 3 // 4
    position = torch.arange(rows, device="cuda")
    exponent = 1.38 + 0.53 * (position.float() * 0.227).sin()
    order = (torch.arange(V, device="cuda")[None, :] * 31 + position[:, None] * 7919) % V
    full = -exponent[:, None] * (order.float() + 1).log()
    full.add_(0.03 * torch.randn_like(full))
    del order
    target_scores = full[rows - n - 1 : rows - 1]
    # Stochastic targets from the untruncated teacher distribution may require force-keeping.
    tokens = torch.zeros(rows, device="cuda", dtype=torch.long)
    tokens[-n:] = torch.multinomial((target_scores / 0.8).softmax(-1), 1).squeeze(1)
    dist.broadcast(tokens, 0)
    shard = full[:, rank * local : (rank + 1) * local].contiguous().unsqueeze(0).requires_grad_()
    return [tokens], [n], target_scores, shard


@torch.no_grad()
def pretrained(name, root, local, new_tokens, examples):
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    rank = dist.get_rank()
    path = root / name
    meta = MODELS[name]
    ok = torch.tensor([int(verify(path / "model.safetensors", meta)) if rank == 0 else 0], device="cuda")
    dist.broadcast(ok, 0)
    if not ok.item():
        raise RuntimeError("No verified official weights for " + name)
    cfg_cls, model_cls = (
        (Qwen2Config, Qwen2ForCausalLM) if name.startswith("Qwen2") else (Qwen3Config, Qwen3ForCausalLM)
    )
    cfg = cfg_cls.from_json_file(str(BUNDLE / (name + ".json")))
    model = model_cls.from_pretrained(
        str(path),
        config=cfg,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
        local_files_only=True,
        use_safetensors=True,
    )
    assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    model = model.cuda().eval()
    prompts = [torch.tensor(ids, device="cuda") for ids in meta["ids"][:examples]]
    scores = out = lens = None
    if rank == 0:
        width = max(map(len, prompts))
        padded = torch.stack([F.pad(seq, (width - len(seq), 0), value=151643) for seq in prompts])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sampled = model.generate(
                input_ids=padded,
                attention_mask=(padded != 151643).long(),
                do_sample=True,
                top_k=0,
                top_p=0.95,
                temperature=0.8,
                pad_token_id=151643,
                eos_token_id=151645,
                max_new_tokens=new_tokens,
                use_cache=True,
                return_dict_in_generate=True,
                output_logits=True,
            )
        generated = sampled.sequences[:, width:]
        lens = torch.where((generated == 151645).any(1), (generated == 151645).int().argmax(1) + 1, generated.size(1))
        raw = torch.stack(sampled.logits, dim=1)
        valid = torch.arange(generated.size(1), device="cuda")[None, :] < lens[:, None]
        scores = raw[valid].float()
        out = generated[valid]
    responses = share(lens).tolist()
    seqs = [torch.cat((p, r)) for p, r in zip(prompts, share(out).split(responses), strict=True)]
    decoder = model.model
    weight = decoder.get_input_embeddings().weight[rank * local : (rank + 1) * local].detach().clone()
    decoder.set_input_embeddings(torch.nn.Embedding.from_pretrained(weight, freeze=False))
    decoder.train()
    emit(
        "pretrained",
        model=name,
        source_revision=meta["revision"],
        weights_sha256=meta["sha256"],
        generated_lengths=responses,
        generation_temperature=0.8,
        generation_top_p=0.95,
    )
    return seqs, responses, scores, decoder


def norm_diff(lhs, rhs):
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    norm = torch.zeros_like(total)
    for left, right in zip(lhs, rhs, strict=True):
        for a, b in zip(left.reshape(-1).split(2**21), right.reshape(-1).split(2**21), strict=True):
            total += (a - b).square().sum(dtype=torch.float64)
            norm += b.square().sum(dtype=torch.float64)
    return (total / norm.clamp_min(1e-28)).sqrt().item()


def compare(label, tokens, responses, scores, net, temp, top_p, entries, options):
    rank, world = dist.get_rank(), dist.get_world_size()
    local = V // world
    artificial = torch.is_tensor(net)
    sizes = ids = None
    if rank == 0:
        sizes, ids = nucleus(scores, temp, top_p, entries)
    sizes = share(sizes)
    ids = share(ids, torch.int32)
    batch = split_batch(tokens, responses, sizes, ids)
    rows = sum(batch["total_lengths"])
    total = sum(responses)
    targets = torch.cat([t[-r:] for t, r in zip(tokens, responses, strict=True)])
    match = (ids == torch.repeat_interleave(targets, sizes, output_size=len(ids))).sum().item()
    cap = rows * local // 64
    key = dict(
        label=label,
        temperature=temp,
        top_p=top_p,
        exact_support=entries,
        rows=rows,
        responses=total,
        support=len(ids),
        cap=cap,
        expected_path="sparse" if len(ids) <= cap else "dense",
        forced_targets=total - match,
        p50=float(sizes.float().median()),
        p95=float(sizes.float().quantile(0.95)),
        max=int(sizes.max()),
    )
    emit("support", **key)
    args = parameters(128, temp)
    args.rollout_top_p = top_p
    padded = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=0)
    lens = batch["total_lengths"]

    def forward():
        if artificial:
            return net
        # Causal masking prevents right padding from changing any consumed row.
        own = padded - local * rank
        embedding = net.get_input_embeddings()
        inp = embedding(own.clamp(0, local - 1)).masked_fill(((own < 0) | (own >= local)).unsqueeze(-1), 0)
        inputs = VocabParallelLookup.apply(inp)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = net(inputs_embeds=inputs, use_cache=False).last_hidden_state
            packed = torch.cat([row[:length] for row, length in zip(h, lens, strict=True)])
            output = F.linear(VocabParallelProjection.apply(packed), embedding.weight)
        return output.float().unsqueeze(0)

    params = [net] if artificial else list(net.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-6, weight_decay=0, fused=True)
    original = [p.detach().clone() for p in params]

    @torch.no_grad()
    def reset():
        optimizer.zero_grad(set_to_none=True)
        for p, state in zip(params, original, strict=True):
            p.copy_(state)
        for moment in optimizer.state.values():
            for value in moment.values():
                if isinstance(value, torch.Tensor):
                    value.zero_()

    @torch.no_grad()
    def old(module):
        _, outputs = module.get_log_probs_and_entropy(
            forward(),
            args=args,
            unconcat_tokens=tokens,
            total_lengths=lens,
            response_lengths=responses,
            top_p_token_ids=batch["rollout_top_p_token_ids"],
            top_p_token_offsets=batch["rollout_top_p_token_offsets"],
        )
        return torch.cat(outputs["log_probs"])

    def step(module, update=True):
        optimizer.zero_grad(set_to_none=True)
        objective, metrics = module.policy_loss_function(args, batch, forward(), torch.mean)
        objective.backward()
        if update:
            optimizer.step()
        return torch.stack([metrics[k] for k in ("loss", "ppo_kl", "entropy_loss")])

    original_builder = candidate._build_topp_keep_mask
    seen = []

    def track(*a, **kw):
        result = original_builder(*a, **kw)
        seen.append("sparse" if isinstance(result, list) else "dense")
        return result

    prior = old(baseline)
    batch["log_probs"] = list(prior.split(responses))
    candidate._build_topp_keep_mask = track
    try:
        replay = old(candidate)
        base = step(baseline)
        base_grad = [p.grad.detach().clone() for p in params if p.grad is not None]
        base_delta = [p.detach() - state for p, state in zip(params, original, strict=True)]
        post_base = old(baseline)
        reset()
        changed = step(candidate)
        post_changed = old(candidate)
    finally:
        candidate._build_topp_keep_mask = original_builder
    assert seen == [key["expected_path"]] * 3, seen
    grad_rel = norm_diff((p.grad for p in params if p.grad is not None), base_grad)
    update_rel = norm_diff((p.detach() - state for p, state in zip(params, original, strict=True)), base_delta)
    del base_grad, base_delta
    checks = max_rank(
        (prior - replay).abs().max().item(),
        (base - changed).abs().max().item(),
        grad_rel,
        update_rel,
        (post_base - post_changed).abs().max().item(),
        (post_base - post_changed).abs().mean().item(),
    )
    emit(
        "parity",
        **key,
        actual_paths=seen,
        max_logp=checks[0],
        max_metrics=checks[1],
        relative_grad_l2=checks[2],
        relative_update_l2=checks[3],
        post_step_max_logp=checks[4],
        post_step_mae=checks[5]
    )
    if not all(math.isfinite(x) for x in checks):
        raise RuntimeError("nonfinite check")
    if checks[0] > 8e-6 or checks[1] > 8e-6 or checks[2] > (2e-5 if artificial else 5e-3):
        raise RuntimeError("pre-update parity failed")
    if artificial and (checks[4] > 8e-6 or checks[5] > 8e-6):
        raise RuntimeError("synthetic post-step parity failed")
    # Report post-update discrepancies for review. BF16 quantization can
    # magnify small gradient differences after a complete optimizer step.
    if not artificial:
        emit("post_update_review", **key, relative_update_l2=checks[3], logp_max=checks[4], logp_mae=checks[5])
    for phase in ("forward", "forward_backward", "training"):

        def op(module):
            return old(module) if phase == "forward" else step(module, update=phase == "training")

        paired = []
        for block in range(-1, options.blocks):
            order = [("base", baseline), ("patch", candidate)]
            if block % 2:
                order.reverse()
            record = {}
            for arm, module in order:
                reset()
                torch.cuda.synchronize()
                dist.barrier()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(options.steps):
                    value = op(module)
                torch.cuda.synchronize()
                duration = 1000 * (time.perf_counter() - t0) / options.steps
                record[arm] = max_rank(duration, torch.cuda.max_memory_allocated() / 2**20)
                if not torch.isfinite(value).all():
                    raise RuntimeError("nonfinite measurement")
            if block >= 0:
                paired.append(record)
        reductions = [100 * (1 - t["patch"][0] / t["base"][0]) for t in paired]
        emit(
            "result",
            **key,
            phase=phase,
            base_ms=statistics.median(t["base"][0] for t in paired),
            patch_ms=statistics.median(t["patch"][0] for t in paired),
            paired_reduction=statistics.median(reductions),
            faster_blocks=sum(x > 0 for x in reductions),
            timings_ms_and_peak_mib=paired
        )
    reset()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--models", default="", help="comma-separated official local model names")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--examples", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--local-rank", "--local_rank")
    options = parser.parse_args()
    if min(options.new_tokens, options.steps, options.blocks) < 1:
        raise ValueError("new-tokens, steps and blocks must be positive")
    if not torch.cuda.is_available() or not dist.is_nccl_available():
        raise SystemExit("CUDA and NCCL required")
    dist.init_process_group("nccl")
    try:
        size, rank = dist.get_world_size(), dist.get_rank()
        assert size in (1, 2, 4, 8)
        mpu.get_tensor_model_parallel_group = lambda: dist.group.WORLD
        mpu.get_tensor_model_parallel_rank = lambda: rank
        mpu.get_context_parallel_world_size = lambda: 1
        mpu.get_context_parallel_rank = lambda: 0
        emit(
            "setup",
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            nccl=torch.cuda.nccl.version(),
            tp=size,
            cp=1,
            blocks=options.blocks,
            steps=options.steps,
        )
        models = list(filter(bool, options.models.split(",")))
        if not options.skip_synthetic:
            models.insert(0, "synthetic_zipf")
        if not models:
            raise ValueError("no scenarios selected")
        for name in models:
            torch.manual_seed(2253)
            local = V // size
            artificial = name == "synthetic_zipf"
            if artificial:
                seqs, responses, scores, net = synthetic(512, local)
            else:
                seqs, responses, scores, net = pretrained(
                    name, options.weights, local, options.new_tokens, options.examples
                )
            cases = [(0.8, 0.95, None), (0.6, 0.9, None), (1.0, 0.95, None), (1.25, 0.995, None)]
            if artificial:
                cap = sum(map(len, seqs)) * local // 64
                cases.extend((0.8, 0.95, cap + offset) for offset in (-1, 0, 1))
            for temp, p, n in cases:
                compare(name, seqs, responses, scores, net, temp, p, n, options)
                gc.collect()
                torch.cuda.empty_cache()
            del seqs, responses, scores, net
            gc.collect()
            torch.cuda.empty_cache()
        emit("complete", sources=models)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
