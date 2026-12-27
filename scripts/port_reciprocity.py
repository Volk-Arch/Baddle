"""Virtual work of a single actuator, including both edges of a pulse.

The instrument sees the wave before the command nonlinearity. All projections
use the same history. No alternative readout is transmitted to a controller.
The two-sample adjoint is an offline measurement (available one sample late).
The local contrast removes the expectation drive only during the measurement.
The path contrast suppresses it throughout, including the buildup of inertia.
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

from scripts.interruption_probe import PORT, BeliefCore, TAU_S, cue, pulse, stimulus, train
from world.room import emission
from world.room_link import DT


def emit(bc, previous, opening):
    hold, slope = emission(bc, np.array([previous]), np.array([opening]))
    return bc.motor_echo(PORT, hold, change=slope)


def work(pole, wave):
    return float((pole.conj() @ wave).real)


class Port:
    """Differential of the actual room transducer for a unit perturbation."""

    def __init__(self, bc):
        positive, negative = bc._pairs(PORT)
        self.difference = (positive-negative)[0]
        self.common = (positive+negative)[0]
        self.opening, self.open_prediction = emit(bc, 0., 1.)
        self.closing, _ = emit(bc, 1., 0.)
        # Only for comparing amplitudes through the same tanh. The two
        # coefficients of the pulse form a single vector over two samples.
        ref = float(self.difference.norm())
        self.scale = ref / float(self.opening.norm())
        self.pulse_scale = ref / np.hypot(float(self.opening.norm()), float(self.closing.norm()))

    def project(self, first, second):
        head = work(self.opening, first)
        return dict(difference=work(self.difference, first),
                    opening=self.scale*head,
                    pair=self.pulse_scale*(head+work(self.closing, second)))

    def compare_work(self, bc):
        """Compare MM applied forward and backward before inertia and tanh."""
        rest = bc.expectation()
        if rest is None or bc.MM is None:
            return dict(difference=0., common=0., expected=0., returned=0.)
        incident = bc._lat.gather(rest)
        back = bc._read_hop(bc._MM_tot, incident)
        return dict(difference=work(self.difference, back), common=work(self.common, back),
                    expected=work(self.open_prediction, incident), returned=work(self.opening, back))


def advance(bc, shadow):
    """Track an alternative motor inertia. Both outlets are disconnected."""
    shadow = bc.motor_response(shadow, bc.motor_current(None), DT)
    bc.motor_flow(PORT, DT)
    return shadow


def inspect(bc, shadow, sign, final_step):
    port = Port(bc)
    flux = port.compare_work(bc)
    free = bc.motor_response(bc._motor_wave, bc.motor_current(None), DT)
    shadow = advance(bc, shadow)
    first = bc._motor_wave
    # Measured adjacent response. Propagate the counterfactual inertia over
    # both samples without changing the physical observations or memory.
    bc.live_to(final_step * DT)
    free_next = bc.motor_response(free, bc.motor_current(None), DT)
    shadow_next = advance(bc, shadow)
    raw = port.project(first, bc._motor_wave)
    baseline = port.project(free, free_next)
    control = port.project(shadow, shadow_next)
    readings = {}
    for name in raw:
        total = sign*float(np.tanh(raw[name]))
        background = sign*float(np.tanh(baseline[name]))
        path = sign*float(np.tanh(control[name]))
        readings[name] = dict(output=total, without=background, effect=total-background,
                              without_path=path, path_effect=total-path)
    return dict(work=flux, projections=readings)


def branches(seed, wiring, cycles):
    contacts, (pattern, _, distractor) = stimulus(seed)
    learned = train(seed, wiring, contacts, pattern, cycles)
    for side in (1, -1):
        sign = wiring*side
        for case, light in (("complete", side*pattern), ("interrupted", 0.*pattern)):
            bc = BeliefCore.from_dict(learned)
            bc.wake_at(0.)
            shadow = 0.
            cue(bc, contacts, side, 4*DT)
            for step in (1, 2, 3):
                bc.live_to(step*DT)
                shadow = advance(bc, shadow)
            pulse(bc, sign, light)
            shadow = advance(bc, shadow)
            bc.retina(distractor, 4*DT, 7*DT)
            last = 4 + round(TAU_S/DT)
            for step in range(5, last+1):
                bc.live_to(step*DT)
                if step < last:
                    shadow = advance(bc, shadow)
            yield dict(seed=seed, wiring=wiring, side=side, case=case,
                       **inspect(bc, shadow, sign, last+1))


def summarize(rows):
    result = {}
    for case in ("complete", "interrupted"):
        subset = [r for r in rows if r["case"] == case]
        scores = {}
        for name in ("difference", "opening", "pair"):
            values = [r["projections"][name] for r in subset]
            stats = {}
            for key in ("output", "effect", "without", "path_effect", "without_path"):
                a = np.asarray([v[key] for v in values])
                stats[key] = dict(mean=float(a.mean()), rms=float(np.sqrt(np.mean(a*a))),
                                  positive=int((a > 0).sum()))
            scores[name] = stats
        result[case] = scores
    return result


def experiment(seeds, cycles=8):
    if seeds < 1 or cycles < 0:
        raise ValueError("Expected positive seed count and nonnegative cycles")
    rows = [r for seed in range(seeds) for wiring in (1, -1) for r in branches(seed, wiring, cycles)]
    return dict(seeds=seeds, cycles=cycles, conditions=4*seeds, delay_s=TAU_S, dt=DT,
                summary=summarize(rows), trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = experiment(args.seeds, args.cycles)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report["summary"], indent=2))
