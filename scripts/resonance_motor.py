"""Does an internally continued sequence reach a learned bidirectional port?

The stand separately measures the two outcomes of an isolated actuator, then
disconnects it. A single receptor pulse is the only input in the test. Swap
the learned sequence and the physical polarity independently. The sign of
the expected movement is used exclusively in the analysis.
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

from scripts.resonance_probe import (
    BeliefCore, GRAIN_S, OpenCircuit, T, fresh_copy, inputs, learn, pin, read, tick,
)
from world.room_link import DT
from memory.crystal import EAR


PORT = ["axis"]


def calibrate(bc, z, wiring, cycles):
    """Two different receptor responses to opposite strokes from rest."""
    changes = [bc._lat.hop(bc.medium.wire(z[j], EAR)) for j in (2, 5)]
    for k in range(cycles):
        for i in (k % 2, 1 - k % 2):
            motor, predicted = bc.motor_echo(PORT, [wiring * (1. if i == 0 else -1.)])
            bc.motor_return(motor, changes[i] - predicted, DT)
    bc.wake_at(0.)


def record(bc, z, pulses, count):
    poles = bc._poles(PORT)
    rows = []
    for k in range(count):
        tick(bc, z[pulses[k]] if k < len(pulses) else None)
        sample = k < len(pulses) or (bc._k - 1) % 10 == 0
        if sample:
            # One counterfactual from the very same instantaneous inertia.
            # Only the real current advances the motor wave.
            free = bc.motor_response(bc._motor_wave, bc.motor_current(None), GRAIN_S)
            without = float((poles.conj() @ free).real.tanh().item())
            state = read(bc, z, GRAIN_S)
        output = bc.motor_flow(PORT, GRAIN_S)[0]
        if sample:
            rows.append(dict(**state, output=output, without=without, effect=output-without))
    if bc._front is not None or bc._m or bc.H_goal is not None:
        raise RuntimeError("An external drive survived the cue")
    return rows


def measure(bc, z):
    return record(bc, z, (0,), 4*T + 1)


def trials(seed, crossed, full, repeats=64, cycles=32, *, duration=8*T):
    pin(seed)
    memory = BeliefCore(seed=seed, **({} if full else dict(n_units=512, k_bonds=16)))
    z = inputs(memory)
    learn(memory, z, repeats, crossed)
    rows = []
    for wiring in (1, -1):
        traces, recovery = {}, {}
        target, foil = (5, 2) if crossed else (2, 5)
        for name, cls, pulses in (("open", OpenCircuit, ()), ("closed", BeliefCore, ()),
                                  ("both", BeliefCore, (1, target)),
                                  ("wrong_end", BeliefCore, (1, foil))):
            bc = fresh_copy(memory, cls)
            calibrate(bc, z, wiring, cycles)
            history = measure(bc, z)
            if name in ("closed", "open"):
                traces[name] = history
            elif history != traces["closed"]:
                raise RuntimeError("Different states before external confirmation")
            if name != "open":
                recovery[name] = record(bc, z, pulses, 4*T)
                if name == "closed" and duration > 8*T:
                    traces["sustained"] = history + recovery[name] + record(bc, z, (), duration-8*T)
            del bc
        if traces["closed"][0] != traces["open"][0]:
            raise RuntimeError("Initial fields differ")
        rows.append(dict(seed=seed, crossed=crossed, wiring=wiring,
                         sign=-wiring if crossed else wiring, traces=traces, recovery=recovery))
    return rows


def summary(rows):
    result = {}
    for mode in ("open", "closed"):
        result[mode] = {}
        for i, point in ((0, "initial"), (-1, "final")):
            readings = {}
            for field in ("output", "effect"):
                values = [r["sign"] * r["traces"][mode][i][field] for r in rows]
                readings[field] = dict(positive=sum(x > 0 for x in values), mean=sum(values)/len(values))
            result[mode][point] = readings
    result["recovery"] = {}
    for mode in ("closed", "both", "wrong_end"):
        output = [r["recovery"][mode][-1]["output"] for r in rows]
        result["recovery"][mode] = dict(mean_abs=sum(map(abs, output))/len(rows))
    if "sustained" in rows[0]["traces"]:
        def sustained(row):
            target, other = ("Z", "C") if row["crossed"] else ("C", "Z")
            tail = [s for s in row["traces"]["sustained"] if s["t"] >= 4*T*GRAIN_S]
            return dict(end=tail[-1]["t"], correct_all=all(s[target] > max(0., s[other]) for s in tail),
                        sign_all=all(row["sign"]*s["output"] > 0 for s in tail),
                        weakest=min(s[target] for s in tail), final=tail[-1][target],
                        first=tail[0][target], confirmed=tail[-1]["released"]-tail[0]["released"])
        runs = [sustained(r) for r in rows]
        initial = sum(r["first"] for r in runs)
        result["sustained"] = dict(seconds=runs[0]["end"], total=len(runs),
                                   correct_all=sum(r["correct_all"] for r in runs),
                                   sign_all=sum(r["sign_all"] for r in runs),
                                   lowest_projection=min(r["weakest"] for r in runs),
                                   max_confirmation=max(abs(r["confirmed"]) for r in runs),
                                   final_vs_6s=sum(r["final"] for r in runs)/initial if initial else None)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    p.add_argument("--minute", action="store_true", help="Continue each quiet motor run for 60 s")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.seeds < 1:
        p.error("Expected at least one seed")
    rows = []
    for seed in range(args.seeds):
        for crossed in (False, True):
            rows.extend(trials(seed, crossed, args.full, duration=(40 if args.minute else 8)*T))
            print(seed, crossed, summary(rows)["closed"]["final"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(full=args.full, seeds=args.seeds, summary=summary(rows), trials=rows)
    args.output.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
