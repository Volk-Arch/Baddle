"""Interrupted response on an isolated bidirectional actuator.

The rig holds one of two anonymous contacts and sends a single current pulse.
A signed pattern on the retina is measured during training. In the test the
same pulse produces either the learned pattern, darkness or an orthogonal
pattern of equal power. All branches then receive the same distractor and
silence. The motor outlet is disconnected downstream of the field after the
pulse. Its current is measured, with no teacher, target or reward.

All scalar motor readings are signed by the examiner so positive means a
current that would reproduce the trained optical change for that wiring.
The visual reading is the projection on the trained signed receptor wave.
This tests residual drive. Episodic recall and voluntary action selection
require separate experiments.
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
from world.room import couple_drive, emission
from world.room_link import DT


PORT = ["axis"]
CASES = ("complete", "interrupted", "unrelated")
UNITS = 512


def new_core(seed):
    return BeliefCore(n_units=UNITS, k_bonds=16, seed=seed)


def stimulus(seed):
    rng = np.random.default_rng(seed)
    vectors, _ = np.linalg.qr(rng.standard_normal((17, 3)))
    contacts = rng.uniform(0., 2*np.pi, (2, UNITS))
    return contacts, vectors.T


def cue(bc, contacts, side, stop):
    """Present the same contact before and during the pulse."""
    i = int(side < 0)
    bc.feel(str(i), contacts[i], 0., stop, np.sqrt(bc.n))


def pulse(bc, drive, light, *, learn=True):
    """Exactly one opening from rest. Measurement precedes the MM update."""
    stroke, change = emission(bc, np.zeros(1), np.array([drive]))
    source, prediction = bc.motor_echo(PORT, stroke, change=change)
    bc.expect_motion(prediction)
    bc.retina(light, 3*DT, 4*DT)
    bc.live_to(4*DT)
    # The optional passive control does not supply a motor for credit
    # assignment or an axial load. It retains the same prior and input.
    return bc.settle_motion(source if learn else None, DT)


def train(seed, wiring, contacts, pattern, cycles):
    bc = new_core(seed)
    for step in range(cycles):
        for side in ((1, -1) if step % 2 == 0 else (-1, 1)):
            bc.wake_at(0.)
            cue(bc, contacts, side, 4*DT)
            bc.live_to(3*DT)
            pulse(bc, wiring * side, side * pattern)
    return bc.to_dict()


def read(bc, target, motor_sign):
    """Issue one output. Evaluate alternatives from the same initial wave."""
    rest = bc.expectation()
    def alternative(field, *, fresh=False):
        current, direct = bc.motor_sources(field)
        wave = bc.motor_response(0. if fresh else bc._motor_wave, current, DT)
        bypass = bc.motor_response(0. if fresh else bc._direct_wave, direct, DT)
        y = bc.motor_output(PORT, wave, bypass, previous=0. if fresh else bc._opening)
        return motor_sign * float(y.item())

    without = alternative(None)
    fresh = alternative(rest, fresh=True)
    baseline = alternative(None, fresh=True)
    actual = motor_sign * bc.motor_flow(PORT, DT)[0]
    projection = 0. if rest is None else float((rest.conj() @ target).real / bc.n)
    return dict(visual=projection, outlet=actual, without=without,
                effect=actual-without, fresh=fresh, fresh_effect=fresh-baseline)


def branches(seed, wiring, cycles=8, *, passive=False):
    if wiring not in (-1, 1):
        raise ValueError("Expected one of the two actuator polarities")
    contacts, (pattern, other, distractor) = stimulus(seed)
    # A separate, untrained receiver gives the raw phase of the optical
    # electrode. The trained crystal never sees this calibration.
    meter = new_core(seed)
    meter.retina(pattern, 0., DT)
    meter.live_to(DT)
    electrode = meter._front[1]
    learned = train(seed, wiring, contacts, pattern, cycles)
    rows = []
    for side in (1, -1):
        for case, light in zip(CASES, (side * pattern, 0. * pattern, side * other), strict=True):
            bc = BeliefCore.from_dict(learned)
            bc.wake_at(0.)
            couple_drive(bc, PORT)
            cue(bc, contacts, side, 4*DT)
            trace = {}
            for i in range(1, 4):
                bc.live_to(i*DT)
                if i < 3:
                    bc.motor_flow(PORT, DT)
                else:
                    trace["before"] = read(bc, side*electrode, wiring*side)
            sample = pulse(bc, wiring * side, light, learn=not passive)
            # Check immediately. Normal aging continues during the pause.
            if passive and bc.MM is not None and not np.array_equal(bc.MM.cpu().numpy(), learned["crystal_MM"]):
                raise RuntimeError("The passive pulse altered MM")
            trace["after"] = read(bc, side*electrode, wiring*side)
            # A common unrelated stream starts immediately after the pulse.
            bc.retina(distractor, 4*DT, 7*DT)
            for k in range(1, round(TAU_S / DT) + 1):
                bc.live_to((4+k)*DT)
                if k in (3, round(TAU_S / DT)):
                    trace["distracted" if k == 3 else "delayed"] = read(bc, side*electrode, wiring*side)
                else:
                    bc.motor_flow(PORT, DT)
            rows.append(dict(seed=seed, wiring=wiring, side=side, case=case,
                             observed=float(sample.observed.norm()) * bc.x_min,
                             predicted=float(sample.expected.norm()) * bc.x_min,
                             error=float(sample.error.norm()) * bc.x_min, trace=trace))
    return rows


def summarize(rows):
    """Compare matched triples within each seed, wiring and contact."""
    matched = {}
    for row in rows:
        key = row["seed"], row["wiring"], row["side"]
        triple = matched.setdefault(key, {})
        if row["case"] in triple:
            raise ValueError("Duplicate condition")
        triple[row["case"]] = row["trace"]
    if not matched or any(set(t) != set(CASES) for t in matched.values()):
        raise ValueError("Incomplete matched trial")
    triples = [matched[k] for k in sorted(matched)]
    sides = [(s, d) for s, w, d in matched if w == 1 and (s, -1, d) in matched]
    result = {}
    for point in ("before", "after", "distracted", "delayed"):
        result[point] = {}
        for key in ("visual", "outlet", "without", "effect", "fresh", "fresh_effect"):
            c, i, u = (np.array([t[case][point][key] for t in triples]) for case in CASES)
            reversed_pairs = sum(all(matched[s, w, d]["interrupted"][point][key] > 0 for w in (1, -1))
                                 for s, d in sides)
            result[point][key] = dict(complete=float(c.mean()), interrupted=float(i.mean()),
                                      unrelated=float(u.mean()), interrupted_rms=float(np.sqrt(np.mean(i*i))),
                                      interrupted_gt_complete=int((i > c).sum()),
                                      unrelated_gt_complete=int((u > c).sum()), interrupted_positive=int((i > 0).sum()),
                                      both_wirings_positive=reversed_pairs, wiring_pairs=len(sides))
        # Count strict sign reversals only. An exact zero has no direction.
        result[point]["interrupted_sign_reversals"] = sum(
            s["outlet"] * s["without"] < 0 for s in (t["interrupted"][point] for t in triples))
    return result


def experiment(seeds=8, cycles=8, *, passive=False):
    if seeds < 1 or cycles < 0:
        raise ValueError("Positive seed count and nonnegative training cycles required")
    rows = [row for seed in range(seeds) for wiring in (1, -1)
            for row in branches(seed, wiring, cycles, passive=passive)]
    return dict(seeds=seeds, cycles=cycles, passive=passive, triplets=seeds*4, delay_s=TAU_S,
                distractor_s=3*DT, summary=summarize(rows), trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--passive", action="store_true", help="Omit motor attribution on the test pulse")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = experiment(args.seeds, args.cycles, passive=args.passive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["summary"]["delayed"], indent=2))
