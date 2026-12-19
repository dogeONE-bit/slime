# TP weight export on two A800 GPUs

This directory reproduces the measurements for [the weight export change](https://github.com/dogeONE-bit/slime/commit/b2a2019ce10c0147aa807dde7c47023864666507) against [the base revision](https://github.com/THUDM/slime/commit/7acc88139631af1678dddb2abf7430c29135d26e). The benchmark lives on a separate branch to keep it out of the upstream diff.

## Reproduce

Use a Linux host with two 80 GB A800 GPUs and NVLink. The measured environment used Python 3.12, PyTorch 2.12.1+cu130, NCCL 2.29.7, driver 580.126.09 and Transformers 4.53.3. Install a matching CUDA build of PyTorch first. The models use random initialization and require no external weights.

```bash
git clone -b bench/nccl-tp-weight-export https://github.com/dogeONE-bit/slime.git slime-export
cd slime-export/benchmarks/tp-export
python -m pip install transformers==4.53.3 safetensors
python prepare.py
set -o pipefail
bash export/run.sh 2 | tee default.log
for bucket in 128 2048
do
  bash export/run.sh 2 --buffer-mib "$bucket" --modes async --seeds 107 319 --pairs 12 --inner 3 | tee "$bucket.log"
done
bash receiver/run.sh | tee receiver.log
python summarize_extension.py receiver.log > receiver.csv
```

Run the commands sequentially on idle GPUs. Use the printed completion events and exit codes to distinguish a full run from a partial log. The preparation script regenerates the tested functions or modules from Git objects and checks their SHA-256 hashes against the files used on the GPUs.

## What is timed

The export harness measures TP2 or ETP2 reconstruction and HF conversion from resident BF16 shards. It extracts the functions listed in the manifest from Slime. It supplies process-group lookup, single-stage metadata and a no-op serialization hook. The asynchronous path includes Slime's direct full-parameter gather. The synchronous path calls the individual parameter helper. Every case compares the two outputs byte for byte. The dense cases contain 36 layers at Qwen3-4B and Qwen3-8B shapes. The expert case covers two layers with 128 experts each at Qwen3-30B-A3B shapes.

The receiver harness loads the full weight iterator and conversion modules. It builds two independent Transformers receivers on each rank. At each version it exports identical TP shards, copies the converted tensors into each receiver and runs a 64-token forward. It compares every parameter with the source and checks the last-token logits for exact equality between receivers. It verifies that each new version changes the result and also checks selected versions against the source model. The 4B source runs BF16 SGD with gradients averaged over both devices. The 8B and eight-layer MoE sources receive controlled weight changes. The pressure cases allocate extra GPU memory before sharding.

Both harnesses alternate the order of the two implementations. They synchronize CUDA and use the slower rank's elapsed wall time. Peak memory is the increase in PyTorch allocated memory above the starting allocation on each rank, maximized across ranks. Training, source sharding, validation, Ray, SGLang IPC and rollout generation are outside the timing region. The harnesses use real NCCL collectives with local group adapters.

The result files contain paired observations, setup values and summaries. Each percentage in the PR compares the medians of the two implementations for the same model and configuration. The receiver summary also reports paired wins and a block bootstrap interval, stratified by seed.
