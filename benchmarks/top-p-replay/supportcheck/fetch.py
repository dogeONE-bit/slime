"""Fetch one public safetensors file and verify against the published LFS SHA256."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "sources.json").read_text())


def verify(path, meta):
    if not path.is_file() or path.stat().st_size != meta["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == meta["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--source", choices=["modelscope", "huggingface"], default="modelscope")
    parser.add_argument("--limit", type=int, default=180)
    a = parser.parse_args()
    meta = MODELS[a.name]
    file = a.weights / a.name / "model.safetensors"
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.exists():
        if not verify(file, meta):
            raise SystemExit("Existing file failed verification, leaving it alone")
    else:
        partial = file.with_suffix(".safetensors.partial")
        url = (
            f"https://modelscope.cn/models/Qwen/{a.name}/resolve/master/model.safetensors"
            if a.source == "modelscope"
            else f"https://huggingface.co/Qwen/{a.name}/resolve/{meta['revision']}/model.safetensors"
        )
        if not verify(partial, meta):
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--silent",
                    "--show-error",
                    "--connect-timeout",
                    "10",
                    "--max-time",
                    str(a.limit),
                    "-C",
                    "-",
                    "--output",
                    str(partial),
                    url,
                ],
                check=True,
            )
        if not verify(partial, meta):
            raise SystemExit("SHA256 mismatch. Retaining the partial download for inspection.")
        partial.rename(file)
    print("verified", file, meta["sha256"])
