"""Run in slime-replay after activating the original environment.
python -m torch.distributed.run --standalone --nproc-per-node=2 diag.py
"""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path.cwd()))
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import benchmark as b


def emit(event, **values):
    for i in range(2):
        if i == dist.get_rank():
            print(json.dumps({"event": event, "rank": i, **values}, allow_nan=False), flush=True)
        dist.barrier()


@torch.no_grad()
def difference(left, right):
    x, y = left.float(), right.float()
    d = x - y
    return torch.stack(
        (d.square().sum(dtype=torch.float64), y.square().sum(dtype=torch.float64), d.abs().max(), (x != y).sum())
    )


def stats(row):
    se, norm, peak, count = row
    return {"rel_l2": (se / max(norm, 1e-28)) ** 0.5, "max_abs": peak, "changed": int(count)}


def diagnose(mode):
    rank = dist.get_rank()
    deterministic = mode.endswith("_det")
    math_backend = mode.startswith("math")
    torch.manual_seed(402)
    name = "Qwen2.5-0.5B-Instruct"
    args = b.parameters(512, 0.8)
    batch = b.make_batch(2048, 151936, 128, 403)
    tokens = batch["unconcat_tokens"][0]
    mask = batch["loss_masks"][0]
    num_valid = mask.sum()
    model = b.make_backbone(name, rank, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0, fused=True)
    params = dict(model.named_parameters())
    initial = {k: v.detach().clone() for k, v in params.items()}
    observed = []
    build = b.candidate._build_topp_keep_mask

    def track(*a, **kw):
        result = build(*a, **kw)
        observed.append("sparse" if isinstance(result, list) else "dense")
        return result

    @torch.no_grad()
    def reset():
        opt.zero_grad(set_to_none=True)
        for name, p in params.items():
            p.copy_(initial[name])
        moments = [v for state in opt.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
        for v in moments:
            v.zero_()
        bad = torch.stack([torch.count_nonzero(p != initial[n]) for n, p in params.items()]).sum().item()
        moment_bad = sum(int(torch.count_nonzero(x)) for x in moments)
        assert bad == moment_bad == 0 and all(p.grad is None for p in params.values())
        return dict(changed_params=bad, nonzero_state_entries=moment_bad, optimizer_state_tensors=len(moments))

    def project():
        own = tokens - rank * 75968
        emb = model.get_input_embeddings()
        x = emb(own.clamp(0, 75967)).masked_fill(((own < 0) | (own >= 75968))[:, None], 0)
        x = b.VocabParallelLookup.apply(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model(inputs_embeds=x[None], use_cache=False).last_hidden_state
            head = F.linear(b.VocabParallelProjection.apply(hidden), emb.weight)
        assert head.dtype == torch.bfloat16
        return hidden, head, head.float()

    def step(module):
        state = reset()
        torch.use_deterministic_algorithms(deterministic)
        hidden, head, fp = project()
        # Isolate the model's SDPA/backward behavior. Never force deterministic
        # mode during the Slime loss, which would hide the sparse branch.
        torch.use_deterministic_algorithms(False)

        def reducer(x):
            return (x * mask).sum() / num_valid

        objective, metrics = module.policy_loss_function(args, batch, fp, reducer)
        head.retain_grad()
        hidden.retain_grad()
        (d_fp,) = torch.autograd.grad(objective, fp)
        torch.use_deterministic_algorithms(deterministic)
        fp.backward(d_fp)
        torch.use_deterministic_algorithms(False)
        tensors = {
            "projection_logits_fp32": fp.detach(),
            "projection_grad_fp32": d_fp,
            "projection_grad_bf16": head.grad,
            "hidden_grad_tp": hidden.grad,
        }
        grads = {n: p.grad.detach() for n, p in params.items() if p.grad is not None}
        opt.step()
        return tensors, grads, metrics["loss"].item(), state

    b.candidate._build_topp_keep_mask = track
    try:
        with sdpa_kernel([SDPBackend.MATH]) if math_backend else nullcontext():
            torch.use_deterministic_algorithms(deterministic)
            with torch.no_grad():
                _, initial_scores = b.baseline.get_log_probs_and_entropy(
                    project()[2],
                    args=args,
                    unconcat_tokens=[tokens],
                    total_lengths=[2048],
                    response_lengths=batch["response_lengths"],
                    top_p_token_ids=batch["rollout_top_p_token_ids"],
                    top_p_token_offsets=batch["rollout_top_p_token_offsets"],
                )
                batch["log_probs"] = initial_scores["log_probs"]
            torch.use_deterministic_algorithms(False)
            ref, ref_grad, ref_loss, state = step(b.baseline)
            emit("reference", mode=mode, loss=ref_loss, reset=state, params_with_grad=len(ref_grad))
            for label, module in (("AA", b.baseline), ("AB", b.candidate)):
                values, grad, loss, state = step(module)
                assert grad.keys() == ref_grad.keys()
                names = list(grad)
                raw = torch.stack([difference(grad[k], ref_grad[k]) for k in names]).tolist()
                groups = {}
                for name, row in zip(names, raw, strict=True):
                    prefix = ".".join(name.split(".")[:2]) if name.startswith("layers.") else name.split(".")[0]
                    for key in (prefix, "all"):
                        g = groups.setdefault(key, [0.0, 0.0, 0.0, 0])
                        g[0] += row[0]
                        g[1] += row[1]
                        g[2] = max(g[2], row[2])
                        g[3] += int(row[3])
                stage = {k: stats(difference(v, ref[k]).tolist()) for k, v in values.items()}
                emit(
                    "diagnostic",
                    mode=mode,
                    comparison=label,
                    loss_abs=abs(loss - ref_loss),
                    reset=state,
                    observed_candidate_paths=observed,
                    projection=stage,
                    gradient_gate_005=stats(groups["all"])["rel_l2"] <= 0.005,
                    layers={k: stats(v) for k, v in groups.items()},
                )
                del values, grad
    finally:
        torch.use_deterministic_algorithms(False)
        b.candidate._build_topp_keep_mask = build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="default,math_det")
    parser.add_argument("--local-rank", "--local_rank")
    opts = parser.parse_args()
    dist.init_process_group("nccl")
    try:
        assert dist.get_world_size() == 2
        b.mpu.get_tensor_model_parallel_group = lambda: dist.group.WORLD
        b.mpu.get_tensor_model_parallel_rank = dist.get_rank
        b.mpu.get_context_parallel_world_size = lambda: 1
        b.mpu.get_context_parallel_rank = lambda: 0
        emit("environment", torch=torch.__version__, gpu=torch.cuda.get_device_name(), case=[2048, 128, 512, 0.8, 402])
        for mode in opts.modes.split(","):
            assert mode in ("default", "math", "math_det", "default_det")
            diagnose(mode)
            torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
