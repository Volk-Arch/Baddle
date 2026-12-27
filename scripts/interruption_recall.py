"""Retained activity vs recall from the same sensory cue.

Repeat the isolated current-pulse histories of interruption_probe. A fourth
control omits the prelude, pulse and outcome, preserving elapsed time and
the common distractor. Measure the surviving drive. Then wake each copy,
verify that the fast state is silent and present the original contact alone.
The motor output stays disconnected. There is no new visual sample on recall.

This is a controlled test of cued reinstatement. There is no free recall,
sleep simulation, semantic task label or claim of a human memory effect.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory.field import BeliefCore, TAU_S
from scripts.interruption_probe import CASES, PORT, cue, new_core, pulse, read, stimulus, train
from world.room import couple_drive
from world.room_link import DT


HISTORIES = (*CASES, "absent")


def history(bc, contacts, side, sign, light, distractor):
    if light is not None:
        cue(bc, contacts, side, 4*DT)
    for k in (1, 2, 3):
        bc.live_to(k*DT)
        bc.motor_flow(PORT, DT)
    if light is None:
        bc.live_to(4*DT)
    else:
        pulse(bc, sign, light)
    bc.motor_flow(PORT, DT)
    bc.retina(distractor, 4*DT, 7*DT)
    steps = round(TAU_S / DT)
    for k in range(1, steps+1):
        bc.live_to((4+k)*DT)
        if k != steps:
            bc.motor_flow(PORT, DT)


def recall(bc, contacts, side, sign, electrode):
    """Only the standard wake operation separates retention from retrieval."""
    held = read(bc, electrode, sign)
    bc.wake_at(0.)
    if bc.expectation() is not None or bc.H.any() or bc._motor_wave != 0. or bc._front is not None:
        raise RuntimeError("Activity survived the state reset")
    zero = read(bc, electrode, sign)
    if any(zero.values()):
        raise RuntimeError("Drive already present before the contact")
    cue(bc, contacts, side, 3*DT)
    readings = dict(held=held, reset=zero)
    for k in (1, 2, 3):
        bc.live_to(k*DT)
        if k == 2:
            bc.motor_flow(PORT, DT)
        else:
            readings["onset" if k == 1 else "recall"] = read(bc, electrode, sign)
    return readings


def branches(seed, wiring, cycles=8):
    contacts, (pattern, other, distractor) = stimulus(seed)
    meter = new_core(seed)
    meter.retina(pattern, 0., DT)
    meter.live_to(DT)
    electrode = meter._front[1]
    trained = train(seed, wiring, contacts, pattern, cycles)
    trials = []
    for side in (1, -1):
        sign = wiring * side
        outcomes = side * pattern, 0. * pattern, side * other, None
        for name, light in zip(HISTORIES, outcomes, strict=True):
            bc = BeliefCore.from_dict(trained)
            bc.wake_at(0.)
            couple_drive(bc, PORT)
            history(bc, contacts, side, sign, light, distractor)
            trace = recall(bc, contacts, side, sign, side * electrode)
            trials.append(dict(seed=seed, wiring=wiring, side=side, case=name, trace=trace))
    return trials


def summarize(trials):
    matched = {}
    for row in trials:
        key = row["seed"], row["wiring"], row["side"]
        group = matched.setdefault(key, {})
        if row["case"] in group:
            raise ValueError("Duplicate condition")
        group[row["case"]] = row["trace"]
    if not matched or any(set(t) != set(HISTORIES) for t in matched.values()):
        raise ValueError("Incomplete controls")
    groups = [matched[k] for k in sorted(matched)]
    result = {}
    for point in ("held", "reset", "onset", "recall"):
        result[point] = {}
        for key in ("visual", "effect", "fresh_effect", "outlet"):
            scores = {case: np.array([t[case][point][key] for t in groups]) for case in HISTORIES}
            interrupted = scores["interrupted"]
            result[point][key] = dict(
                means={case: float(v.mean()) for case, v in scores.items()},
                interrupted_minus={case: float((interrupted-v).mean()) for case, v in scores.items()
                                   if case != "interrupted"},
                interrupted_gt={case: int((interrupted > v).sum()) for case, v in scores.items()
                                if case != "interrupted"},
                positive={case: int((v > 0).sum()) for case, v in scores.items()})
    return result


def experiment(seeds=8, cycles=8):
    if seeds < 1 or cycles < 0:
        raise ValueError("Positive seed count and nonnegative training cycles required")
    trials = [row for seed in range(seeds) for wiring in (1, -1) for row in branches(seed, wiring, cycles)]
    return dict(seeds=seeds, cycles=cycles, groups=4*seeds, delay_s=TAU_S, cue_s=3*DT,
                summary=summarize(trials), trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = experiment(args.seeds, args.cycles)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"]["recall"], indent=2))
