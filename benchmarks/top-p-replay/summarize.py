"""Recompute paired statistics from the raw replay observations."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median


def summarize(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    if records[-1]["event"] != "complete":
        raise ValueError("Incomplete replay output")
    output = csv.writer(sys.stdout)
    output.writerow(
        [
            "model", "temperature", "top_p", "entries", "branch", "phase", "blocks",
            "base_ms", "patch_ms", "reduction_pct", "median_paired_pct", "wins",
            "base_peak_mib", "patch_peak_mib",
        ]
    )
    for row in records:
        if row["event"] != "result":
            continue
        pairs = row["timings_ms_and_peak_mib"]
        base, patch = (median(pair[key][0] for pair in pairs) for key in ("base", "patch"))
        reductions = [100 * (1 - pair["patch"][0] / pair["base"][0]) for pair in pairs]
        peaks = [max(pair[key][1] for pair in pairs) for key in ("base", "patch")]
        wins = sum(delta > 0 for delta in reductions)
        if (base, patch, wins) != (row["base_ms"], row["patch_ms"], row["faster_blocks"]):
            raise ValueError(f"Summary mismatch for {row['label']} {row['phase']}")
        fields = [
            row["label"], row["temperature"], row["top_p"], row["support"], row["expected_path"],
            row["phase"], len(pairs), base, patch, 100 * (1 - patch / base), median(reductions), wins, *peaks,
        ]
        output.writerow([round(value, 4) if isinstance(value, float) else value for value in fields])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?", default=Path(__file__).parent / "results/replay.jsonl")
    summarize(parser.parse_args().log)
