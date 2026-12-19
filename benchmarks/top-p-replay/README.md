# Reproduce the Slime top-p replay benchmark

The paired runs compare [Slime `7acc881`](https://github.com/THUDM/slime/commit/7acc88139631af1678dddb2abf7430c29135d26e) with candidate `969db2977a4b7a306270b66086c2737db43f1689`. A full clone of the fork contains both commits.

```bash
git clone -b bench/sparse-top-p-replay https://github.com/dogeONE-bit/slime.git slime-replay
cd slime-replay
export SLIME_REPO="$PWD"
cd benchmarks/top-p-replay
```

## Setup

The reference environment used Linux, Python 3.12, two A800 80 GB GPUs on one host, PyTorch 2.12.1+cu130, NCCL 2.29.7 and Transformers 4.53.3. Start in this directory with CUDA PyTorch and its matching Triton installed. Set `SLIME_REPO` to the checkout location.

```bash
python -m pip install transformers==4.53.3 safetensors numpy httpx packaging pytest
python prepare.py --repo "$SLIME_REPO" --out run
cd run
sha256sum -c --quiet SHA256SUMS
bash run.sh test
bash run.sh diag
bash run.sh controls
bash run.sh stable
```

`prepare.py` reads committed files with `git show`, checks shared dependencies against both revisions, generates the diff and verifies SHA-256 hashes before writing the fixture. It never switches branches. Run from the generated directory to keep its imports isolated. For the entire GPU test file, install Megatron Core 0.16.0 and its dependencies and run `bash run.sh suite`. A skipped CUDA test leaves that part of the comparison unverified.

## Pretrained replay

The two model files total about 2.5 GB. The following optional downloads use public revisions and SHA-256 checks from `supportcheck/sources.json`. To reuse local files, set `WEIGHTS` to a directory containing `<model name>/model.safetensors` for each model and skip both downloads.

```bash
python supportcheck/fetch.py Qwen2.5-0.5B-Instruct --source huggingface --limit 900
python supportcheck/fetch.py Qwen3-0.6B --source huggingface --limit 900
bash run.sh replay
```

Rank zero samples up to 128 new tokens on each of eight prompts per checkpoint with temperature 0.8 and top-p 0.95. Three additional temperature and top-p settings rescore the same tokens. The harness reconstructs supports from generation logits, counts targets added back into the support, and records sparse or dense dispatch. Separate synthetic Zipf and exact-width cases exercise the dispatch boundary.

## Read the output

- `diag` compares baseline against itself and against the candidate at 2,048 rows. It reports projection and per-layer gradient differences under default attention and deterministic model execution with math SDPA. The latter keeps the loss outside deterministic mode so the sparse branch remains observable.
- `stable` uses math SDPA with fixed synthetic replay on logits and randomly initialized Qwen decoders. It requests eight paired blocks of three steps after two warmups. The time budget can shorten a case to six blocks. Its full-model gradient relative L2 limit is 0.005.
- `replay` uses ten paired blocks of three steps. It reports scoring, forward plus backward, and AdamW step timings separately. Check the `parity`, `post_update_review` and `result` records, including dense cases. Inspect post-update drift even when the final `complete` event is present.

The harness uses Slime's policy loss and test helper for Megatron group lookups with real NCCL collectives. The decoder is replicated, the tied embedding and output projection are vocabulary-sharded, and token advantages are synthetic. Timings exclude sampling, rollout scheduling and weight transfer. Each pair starts from matching parameters and optimizer state. Arm order alternates. The JSON field `paired_reduction` is the median of `100 × (1 − candidate / baseline)` over pairs using synchronized slowest-rank wall times. The PR compares medians of the two arms. Run `python summarize.py` from this directory to compute both statistics from the published observations. Peak allocated memory includes resident reset snapshots.
