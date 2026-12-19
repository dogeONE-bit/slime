# GPU observations

Each JSONL file contains the measurement program's structured output. Run `python summarize.py` one directory up to recompute the pretrained and synthetic support timings, including dense dispatch. Use `bash run.sh` from the prepared fixture after following the [setup instructions](../README.md).

| File | Reproduction | Observations |
| --- | --- | --- |
| replay.jsonl | `bash run.sh replay` | 8 pretrained replay cases and 7 synthetic ones. All 15 reported zero differences for log-probabilities, objective metrics, gradients, parameter deltas and post-update log-probabilities. |
| default-incomplete.jsonl | Default attention command below | Stopped at Qwen2.5, 2048 rows, seed 402. The relative parameter-gradient L2 error was 0.006401, above the 0.005 limit. Log-probabilities and metrics agreed. |
| diagnostic.jsonl | `bash run.sh diag` | Default-attention baseline vs. itself reached 0.008202 relative gradient L2 on one rank. Math SDPA with deterministic model operations gave zero. |
| controls.jsonl | `bash run.sh controls` | At the same failing input, compare default and math SDPA, with and without deterministic model operations. The projection gradient was identical throughout. With default attention and ordinary execution the maximum gradient differences were 0.007939 (baseline vs. itself) and 0.007605 (baseline vs. candidate). Both were zero under the other three conditions. The loss used the sparse path in all candidate runs. |
| math-sdpa.jsonl | `bash run.sh stable` | All 20 checks had zero log-probability, objective and gradient differences. All 160 blocks had zero final metric difference. The 12 randomly initialized model configurations saved 3.0–7.2% of optimizer-step time by ratio of medians. |
| longer-blocks.jsonl | Longer blocks command below | The shortest fixed-logit scoring case was sensitive to order with three calls per block. Its patch median was 9.16 ms versus 6.18 ms for the base, winning 4/8. With 24 calls per block it measured 4.23 ms versus 11.11 ms, winning 24/24. Both runs are retained. Model timings use separate workloads. |

The controls are consistent with attention backward variability. Default execution may still exceed the strict full-model gradient comparison limit. The diagnostic temporarily applies deterministic algorithms only to the model to avoid switching Slime to its dense fallback. The production patch keeps deterministic runs on the original path.

## Additional commands

Run from the prepared fixture, on an otherwise idle pair of GPUs, with the environment from `run.sh`. The first command uses the original thresholds and can exit early on the gradient check.

```bash
export PYTHONPATH="$PWD:$PWD/tests" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
python -m torch.distributed.run --standalone --nproc-per-node=2 benchmark.py \
  --blocks 16 --min-blocks 8 --steps 6 --warmup 3 --seconds 1250
```

To isolate the first scoring case, keep the measurement function untouched and select one case immediately before the timing loop.

```bash
sed '/^        for i, case in enumerate(cases):/i\        cases = cases[:1]' benchmark.py > short_blocks.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m torch.distributed.run --standalone --nproc-per-node=2 short_blocks.py \
  --models '' --blocks 24 --min-blocks 24 --steps 24 --warmup 8 --seconds 120
```

## Source integrity

The setup events contain the SHA-256 of the original packaged diff, `3b22089a940b99de72af96fa1df10852756a109e9f1bc809f60740962b9850db`. A test-only revision changed the small-tail check to require exact parity with the existing FP32 implementation. The complete test file was rerun with that revision. The old diff file remained in the fixture as metadata. The production portion of both diffs has SHA-256 `96b45352af57881297f04bffd310cc612a0ad8787a2f7d83a50ee03ad6b78f89`. Run `sed '/^diff --git a\/tests/,$d' replay.patch | sha256sum` to verify it. The deployed PPO and loss modules, baseline modules, final GPU test file and benchmark match the individual digests in the [manifest](../SHA256SUMS).
