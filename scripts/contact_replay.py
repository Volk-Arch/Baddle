"""Compare wiring on identical recorded binocular stimuli. No world or user memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory.crystal import K_BONDS, N_UNITS, contact_sites
from memory.field import BeliefCore
from scripts import spatial_probe, wrist_vision
from scripts.checks import pin


def history_effect(rows):
    """Subtract the change caused by the same sight after empty tables.

    Empty trials are in absolute A−B coordinates. Other trials face their
    familiar side, so the B histories require both a swap and a sign change.
    """
    empty = {r["seed"]: r for r in rows if r["familiar"] == "empty"}
    comparisons = []
    for r in rows:
        if r["familiar"] == "empty":
            continue
        control = empty[r["seed"]]
        sign = 1 if r["familiar"] == "a" else -1
        for branch, other in (("same", "different"), ("different", "same")):
            observed = r[branch] - r["prior"]
            reference = sign * (control[branch if sign == 1 else other] - control["prior"])
            comparisons.append(dict(seed=r["seed"], familiar=r["familiar"], reveal=branch,
                                    observed=observed, empty=reference, excess=observed-reference))
    return comparisons


def summarize(rows, wrists):
    pairs = [r for r in rows if r["familiar"] != "empty"]
    def count(items):
        return [sum(items), len(items)]
    return dict(prior=count([r["prior"] > 0 for r in pairs]),
                distinction=count([r["different"] > r["same"] for r in pairs]),
                recall=count([r["learned"] < r["other"] for r in wrists if r["test"] == "recall"]),
                transfer=count([r["learned"] < r["other"] for r in wrists if r["test"] == "transfer"]))


def compare(folder, seeds, *, full):
    paths = [folder/name for name in ("eyes.npz", "wrists.npz", "weaker.npz")]
    report = dict(sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    lights, readings = spatial_probe.images(paths[0])
    strong, weak = map(wrist_vision.pairs, paths[1:])
    n, k = (N_UNITS, K_BONDS) if full else (512, 16)
    report.update(units=n, neighbors=k, seeds=seeds)
    for layout in ("legacy", "coupled", "spread"):
        sites = contact_sites(n, k, spread=layout == "spread")
        rows, wrists = [], []
        for seed in range(seeds):
            def fresh():
                pin(seed)
                return BeliefCore(n, seed=seed, k_bonds=k, coupled=layout != "legacy", sites=sites)
            for reverse in (False, True):
                wrists.extend(wrist_vision.trial(fresh(), strong, reverse, transfer=weak))
            for history in ("a", "b", "empty"):
                a, b = [spatial_probe.trial(fresh(), lights, readings, history, side)
                        for side in ("a", "b")]
                if a["prior"] != b["prior"]:
                    raise RuntimeError("Unequal inputs before reveal")
                sign = -1 if history == "b" else 1
                matched, other = (a, b) if history != "b" else (b, a)
                # With no history report raw A−B projections only.
                rows.append(dict(seed=seed, familiar=history, prior=sign*a["prior"]["contrast"],
                                 same=sign*matched["first"]["contrast"],
                                 different=sign*other["first"]["contrast"]))
            print(layout, seed, summarize(rows, wrists), flush=True)
        report[layout] = dict(summary=summarize(rows, wrists), tables=rows, wrists=wrists,
                              effect=history_effect(rows))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.seeds < 1:
        parser.error("Choose a new file and at least one seed")
    result = compare(args.recordings, args.seeds, full=args.full)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
