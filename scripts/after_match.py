"""Can the next expectation arise after its predecessor is actually met?

Train disjoint two-event exposures, clearing activity between pairs. At test,
A is followed by the familiar B, an equally familiar Y, or silence. There is
no test-time A→B bond write across the six-second gap. The observer checks
which learned outgoing transition and actuator polarity follow the second cue.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.resonance_motor import PORT, calibrate, record
from scripts.resonance_probe import BeliefCore, GRAIN_S, T, fresh_copy, inputs, read, tick


def train(seed, crossed, repeats):
    bc = BeliefCore(512, seed=seed, k_bonds=16)
    z = inputs(bc)
    c, other = (5, 2) if crossed else (2, 5)
    pairs = ((0, 1), (3, 4), (1, c), (4, other))
    for epoch in range(repeats):
        for first, second in (pairs if epoch % 2 == 0 else reversed(pairs)):
            bc.wake_at(bc.lived_to)
            tick(bc, z[first])
            tick(bc, z[second])
    bc.wake_at(0.)
    return bc, z


def trial(seed, crossed, repeats=64):
    memory, z = train(seed, crossed, repeats)
    rows = []
    for wiring in (1, -1):
        before = None
        for case, pulse in (("met", 1), ("changed", 4), ("silence", None)):
            bc = fresh_copy(memory)
            calibrate(bc, z, wiring, 32)
            start = record(bc, z, (0,), 4*T+1)[-1]
            if before is not None and before != start:
                raise RuntimeError("Unequal histories before the second cue")
            before = start
            tick(bc, None if pulse is None else z[pulse])
            immediate = read(bc, z, GRAIN_S)
            bc.motor_flow(PORT, GRAIN_S)
            end = record(bc, z, (), 4*T-1)[-1]
            c = bool(crossed) == (case == "changed")
            key, foil, sign = ("C", "Z", wiring) if c else ("Z", "C", -wiring)
            rows.append(dict(seed=seed, crossed=crossed, wiring=wiring, case=case,
                             b_before=start["B"], b_after=immediate["B"],
                             released=immediate["released"]-start["released"],
                             next_before=start[key], next_after=end[key], alternative=end[foil],
                             selected=end[key] > max(0., end[foil]),
                             direction=sign*end["output"], contribution=sign*end["effect"]))
    return rows


def study(seeds=4):
    rows = [r for seed in range(seeds) for cross in (False, True) for r in trial(seed, cross)]
    summary = {}
    for case in ("met", "changed", "silence"):
        samples = [r for r in rows if r["case"] == case]
        means = {k: sum(r[k] for r in samples)/len(samples)
                 for k in ("b_before", "b_after", "released", "next_before", "next_after", "alternative")}
        summary[case] = dict(count=len(samples), selected=sum(r["selected"] for r in samples),
                             directed=sum(r["direction"] > 0 for r in samples),
                             contribution=sum(r["contribution"] > 0 for r in samples), means=means)
    return dict(summary=summary, trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = study()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result["summary"], indent=2))
