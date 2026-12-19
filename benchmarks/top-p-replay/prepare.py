"""Build a verified, local two-revision Slime replay fixture."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

BASE = "7acc88139631af1678dddb2abf7430c29135d26e"
CANDIDATE = "969db2977a4b7a306270b66086c2737db43f1689"
ROOT = Path(__file__).resolve().parent
BASELINE_MODULES = {
    "baseline/loss.py": "slime/backends/megatron_utils/loss.py",
    "baseline/ppo_utils.py": "slime/utils/ppo_utils.py",
}
CHANGED = {*BASELINE_MODULES.values(), "tests/test_ppo_logprob_entropy_gpu.py"}


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"},
    )


def read_file(repo, path):
    if path == "HEAD":
        return (BASE + "\n").encode()
    if path == "CANDIDATE":
        return (CANDIDATE + "\n").encode()
    if path == "replay.patch":
        return git(
            repo,
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--abbrev=7",
            "--diff-algorithm=myers",
            "--unified=3",
            BASE,
            CANDIDATE,
            "--",
            *sorted(CHANGED),
        )
    if path in BASELINE_MODULES:
        return git(repo, "show", f"{BASE}:{BASELINE_MODULES[path]}")
    if path == "LICENSE" or path.startswith(("slime/", "tests/")):
        payload = git(repo, "show", f"{CANDIDATE}:{path}")
        if path not in CHANGED and payload != git(repo, "show", f"{BASE}:{path}"):
            raise SystemExit(f"Unexpected difference in shared dependency {path}")
        return payload
    return (ROOT / path).read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Slime checkout containing both commits")
    parser.add_argument("--out", type=Path, default=Path("run"), help="New directory for the fixture")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Choose an unused output directory. {args.out} already exists.")
    for sha in (BASE, CANDIDATE):
        if git(args.repo, "rev-parse", "--verify", sha + "^{commit}").decode().strip() != sha:
            raise SystemExit(f"Missing Slime commit {sha}")
    diff_names = set(git(args.repo, "diff", "--name-only", BASE, CANDIDATE).decode().splitlines())
    if diff_names != CHANGED:
        raise SystemExit(f"Unexpected changed paths {sorted(diff_names)}")

    # Validate all material before creating the output directory.
    files = {}
    manifest = (ROOT / "SHA256SUMS").read_bytes()
    for line in manifest.decode().splitlines():
        digest, path = line.split("  ", 1)
        if Path(path).is_absolute() or ".." in Path(path).parts or path in files:
            raise SystemExit(f"Invalid manifest entry {path}")
        payload = read_file(args.repo, path)
        actual = hashlib.sha256(payload).hexdigest()
        if actual != digest:
            raise SystemExit(f"SHA256 mismatch for {path}. Expected {digest}, got {actual}.")
        files[path] = payload

    args.out.mkdir(parents=True)
    for path, data in files.items():
        dest = args.out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (args.out / "SHA256SUMS").write_bytes(manifest)
    print(f"Verified {len(files)} files in {args.out}")


if __name__ == "__main__":
    main()
