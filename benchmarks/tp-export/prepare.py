"""Rebuild each measured script from two pinned Git objects, then verify it."""

import ast
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
BASE = "7acc88139631af1678dddb2abf7430c29135d26e"
PATCH = "b2a2019ce10c0147aa807dde7c47023864666507"
SOURCE = Path("slime/backends/megatron_utils")
COMMON = SOURCE / "update_weight/common.py"


def content(rev, path):
    return subprocess.check_output(["git", "show", f"{rev}:{path}"])


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"source hash mismatch for {path}")


def receiver():
    folder = HERE / "receiver"
    entries = json.loads((folder / "manifest.json").read_text())["files"]
    for file, digest in entries.items():
        dest = folder / file
        if file != "verify.py":
            dest.parent.mkdir(parents=True, exist_ok=True)
            variant, path = file.split("/", 1)
            if path in ("__init__.py", "hf_to_megatron/__init__.py", "update_weight/__init__.py"):
                dest.write_bytes(b"")
            else:
                revision = PATCH if variant == "candidate" else BASE
                dest.write_bytes(content(revision, SOURCE / path))
        verify(dest, digest)


def extract(rev, path, names):
    text = content(rev, path).decode()
    lines = text.splitlines(keepends=True)
    funcs = {
        node.name: "".join(lines[node.lineno - 1 : node.end_lineno])
        for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef)
    }
    return "\n\n".join(funcs[name] for name in names)


def export():
    folder = HERE / "export"
    manifest = json.loads((folder / "manifest.json").read_text())
    sources = manifest["source"]
    shared = "\n\n".join(extract(BASE, path, info["names"]) for path, info in sources.items() if ":" not in path)
    for label, rev in (("baseline", BASE), ("candidate", PATCH)):
        target = folder / (label + ".py")
        functions = extract(rev, COMMON, sources[f"{label}:{COMMON}"]["names"])
        target.write_text(HEADER + functions + "\n\n" + shared)
    for file, digest in manifest["files"].items():
        verify(folder / file, digest)


HEADER = """# Generated from THUDM/slime. See manifest.json for the input paths and hashes.
from __future__ import annotations

import re
from collections import deque
from types import SimpleNamespace

import torch
import torch.distributed as dist

# In this single-stage benchmark all parameters already reside on the source GPU.
# There is no multiprocessing serialization or SGLang process in the timing region.
mpu = SimpleNamespace(
    get_tensor_model_parallel_world_size=dist.get_world_size,
    get_tensor_model_parallel_group=lambda: dist.group.WORLD,
    get_expert_tensor_parallel_world_size=lambda: dist.get_world_size(mpu.etp_group),
    get_expert_tensor_parallel_group=lambda: mpu.etp_group,
    get_pipeline_model_parallel_world_size=lambda: 1,
    get_expert_model_parallel_world_size=lambda: 1,
)
accelerator = torch.cuda
monkey_patch_torch_reductions = lambda: None


"""


if __name__ == "__main__":
    receiver()
    export()
    print("Verified all source files.")
