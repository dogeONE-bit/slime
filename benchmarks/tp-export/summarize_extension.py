"""Validate and summarize extension.log on the local host after the GPU run."""

import argparse
import collections
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

FIELDS = ("receive_ms", "receive_forward_ms", "receive_peak_mib", "receive_forward_peak_mib")
VARIANTS = ("baseline", "candidate")
median = statistics.median


def parse(path):
    events = []
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            marker = line.find('{"event"')
            if marker >= 0:
                obj, _ = decoder.raw_decode(line[marker:])
                events.append(obj)
    if not events or events[0]["event"] != "setup" or events[-1]["event"] != "complete":
        raise ValueError("Run is incomplete. Check the exit code and the original log.")
    if sum(e["event"] == "setup" for e in events) != 1 or sum(e["event"] == "complete" for e in events) != 1:
        raise ValueError("Do not concatenate multiple runs.")
    args = events[0]["args"]
    if args["pairs"] % 2:
        raise ValueError("An even number of paired trials is required for balanced ordering.")
    starts, grouped, summaries, complete = {}, collections.defaultdict(list), {}, {}
    for e in events:
        if e["event"] == "model_complete":
            complete[e["model"], e["seed"]] = e["steps"]
            continue
        if e["event"] not in {"case_start", "pair", "summary"}:
            continue
        key = (e["model"], e["bucket_mib"], e["pressure"], e["seed"])
        if e["event"] == "case_start":
            assert key not in starts
            starts[key] = e
        elif e["event"] == "pair":
            grouped[key].append(e)
        else:
            assert key not in summaries
            summaries[key] = e
    expected = {
        (m, b, pressure, seed)
        for m in args["models"]
        for b in args["buckets"]
        for pressure in ([False] if m == "4b" else [False, True])
        for seed in args["seeds"]
    }
    assert expected == set(grouped) == set(summaries) == set(starts)
    for key, pairs in grouped.items():
        m, b, pressure, seed = key
        assert (starts[key]["ballast_mib"] > 0) == pressure, key
        assert complete[m, seed] == len(args["buckets"]) * (1 if m == "4b" else 2) * (args["pairs"] + args["warmup"])
        summary = summaries[key]
        assert summary["all_weights_equal"] and summary["all_logits_equal"] and summary["stale_versions"] == 0
        assert len(pairs) == args["pairs"] == summary["pairs"]
        assert [p["index"] for p in pairs] == list(range(args["pairs"]))
        assert all(p["version"] == pairs[0]["version"] + i for i, p in enumerate(pairs))
        assert sum(p["order"][0] == VARIANTS[0] for p in pairs) * 2 == len(pairs)
        assert all(math.isfinite(p["loss"]) for p in pairs if m == "4b")
        for field in FIELDS:
            for v, stat in zip(VARIANTS, ("old", "new"), strict=True):
                vals = [row[v][field] for row in pairs]
                assert all(math.isfinite(x) and x > 0 for x in vals)
                assert math.isclose(median(vals), summary[field][stat], rel_tol=1e-8)
    print(
        f"Validated {len(summaries)} cases, {sum(map(len, grouped.values()))} paired versions, "
        f"{events[-1]['elapsed_seconds']:.1f} s, {events[0]['head']}",
        file=sys.stderr,
    )
    return grouped


def effects(data):
    before, after = zip(*data, strict=True)
    old, new = median(before), median(after)
    return old, new, 100 * (1 - new / old)


def estimate(per_seed, resamples):
    data = [p for pairs in per_seed for p in pairs]
    old, new, relative = effects(data)
    by_seed = [effects(pairs)[2] for pairs in per_seed]
    paired = [100 * (1 - y / x) for x, y in data]
    if min(map(len, per_seed)) >= 16 and all(len(rows) % 4 == 0 for rows in per_seed) and resamples:
        # Stratify by seed and resample adjacent 4-pair blocks to preserve AB/BA balance.
        rng = random.Random(423728)
        blocks = [[pairs[i : i + 4] for i in range(0, len(pairs), 4)] for pairs in per_seed]
        boot = sorted(
            effects([pair for group in blocks for block in rng.choices(group, k=len(group)) for pair in block])[2]
            for _ in range(resamples)
        )
        lo, hi = boot[int(0.025 * resamples)], boot[min(len(boot) - 1, int(0.975 * resamples))]
    else:
        lo = hi = None
    return dict(
        n_pairs=len(data),
        old_p50=old,
        new_p50=new,
        pct_saved=relative,
        seed_min_pct=min(by_seed),
        seed_max_pct=max(by_seed),
        paired_p50_pct=median(paired),
        wins=sum(x > 0 for x in paired),
        block_bootstrap_pct_low=lo,
        block_bootstrap_pct_high=hi,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--resamples", type=int, default=2000)
    args = p.parse_args()
    data = parse(args.log)
    writer = None
    for model, bucket, pressure in sorted(set(k[:3] for k in data)):
        blocks = [data[k] for k in sorted(data) if k[:3] == (model, bucket, pressure)]
        for field in FIELDS:
            pairs = [[(p["baseline"][field], p["candidate"][field]) for p in group] for group in blocks]
            row = dict(
                model=model, bucket_mib=bucket, pressure=pressure, metric=field, **estimate(pairs, args.resamples)
            )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row))
                writer.writeheader()
            writer.writerow({k: round(x, 4) if isinstance(x, float) else x for k, x in row.items()})


if __name__ == "__main__":
    main()
