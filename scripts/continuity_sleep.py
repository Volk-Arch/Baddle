"""Time on the ordinary memory ladder, then a single sensory cue.

Each duration starts with the same learned contacts. The motor has been
calibrated separately. Between the two phases all short-lived fields are
cleared. The only new input is A. No physical scene or autonomous replay.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["OMP_NUM_THREADS"] = "1"
    if "--full" not in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.resonance_motor import calibrate, measure
from scripts.resonance_probe import BeliefCore, fresh_copy, inputs, learn, pin


MINUTES = (0, 5, 30, 120, 480)


def assess(seed, crossed, full, minutes=MINUTES):
    pin(seed)
    memory = BeliefCore(seed=seed, **({} if full else dict(n_units=512, k_bonds=16)))
    z = inputs(memory)
    learn(memory, z, 64, crossed)
    target, foil = ("Z", "C") if crossed else ("C", "Z")
    trials = []
    for duration in minutes:
        bc = fresh_copy(memory)
        calibrate(bc, z, 1, 32)
        bc.wake_at(0., slept=60.*duration)
        if (bc.expectation() is not None or bc._polarization is not None or
                bc.H.any() or bc._front is not None or bc._motor_wave != 0.):
            raise RuntimeError("Residual activity across reset")
        trace = measure(bc, z)
        end = trace[-1]
        trials.append(dict(seed=seed, crossed=crossed, minutes=duration, target=target,
                           first=trace[0][target], last=end[target], alternative=end[foil],
                           signed_command=(-1 if crossed else 1)*end["output"],
                           hit=end[target] > max(0., end[foil]), supply=end["supply"]))
        del bc
    return trials


def summarize(rows):
    result = {}
    for t in sorted({r["minutes"] for r in rows}):
        trials = [r for r in rows if r["minutes"] == t]
        result[t] = dict(total=len(trials), continuation=sum(r["hit"] for r in trials),
                         motor=sum(r["signed_command"] > 0 for r in trials),
                         projection=sum(r["last"] for r in trials)/len(trials),
                         command=sum(r["signed_command"] for r in trials)/len(trials))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seeds", type=int, default=4)
    cli.add_argument("--full", action="store_true")
    args = cli.parse_args()
    if args.seeds < 1:
        cli.error("Expected one or more initializations")
    runs = [r for seed in range(args.seeds) for swap in (False, True) for r in assess(seed, swap, args.full)]
    report = dict(full=args.full, seeds=args.seeds, trials=runs, summary=summarize(runs))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(report["summary"])
