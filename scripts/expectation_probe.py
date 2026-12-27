"""Competing expectations on an isolated crystal. No student checkpoint or scene.

The rig excites one motor port in each direction, measuring two anonymous
sensations. Two independent retinal patterns were paired with those sensations.
After priming either pattern, both remain equally intense. The sign of the
expectation's contribution is measured upstream of inertia and saturation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memory.core import GRAIN_S, TAU_S
from memory.field import BeliefCore
from memory.crystal import SKIN
from world.room_link import DT


def branches(seed):
    rng = np.random.default_rng(seed)
    bc = BeliefCore(n_units=512, k_bonds=16, seed=seed)
    patterns = rng.normal(size=(2, 17))
    patterns /= np.linalg.norm(patterns, axis=1, keepdims=True)
    phases = rng.uniform(0, 2*np.pi, (2, bc.n))
    outcomes = [bc.medium.wire(bc._z(z), SKIN) for z in phases]
    port = ["axis"]

    def expose(indices, seconds, skin=None):
        start = bc.lived_to
        for index in indices:
            bc.retina(patterns[index], start, start+seconds)
        if skin is not None:
            bc.feel(str(skin), phases[skin], start, start+seconds, np.sqrt(bc.n))
        bc.live_to(start+seconds)

    for i in (0, 1, 1, 0):
        expose([i], .6, i)
        bc.live_to(bc.lived_to+2*GRAIN_S)
    for _ in range(32):
        for sign, outcome in zip((1., -1.), outcomes):
            wave, predicted = bc.motor_echo(port, [sign])
            bc.motor_return(wave, bc._lat.hop(outcome)-predicted, DT)

    initial = bc.to_dict()

    def pressure():
        change = bc.motor_current(bc.expectation()) - bc.motor_current(None)
        return float((bc._poles(port).conj() @ change).real.item())

    def trial(first):
        nonlocal bc
        bc = BeliefCore.from_dict(initial)
        bc.wake_at(0.)
        expose([first], .3)
        solo = pressure()
        expose([0, 1], TAU_S)
        short = pressure()
        expose([0, 1], 2*TAU_S)
        long = pressure()
        expose([0, 1], GRAIN_S, first)
        return [solo, short, long, pressure()]

    return trial(0), trial(1)


def experiment(count):
    signals = np.array([branches(seed) for seed in range(count)])
    signs = signals[:, 0] - signals[:, 1]
    result = {}
    for i, label in enumerate(("alone", "one_tau", "three_tau", "confirmed")):
        a, b = signals[:, 0, i], signals[:, 1, i]
        result[label] = dict(both_expected=int(((a > 0) & (b < 0)).sum()),
                             both_reversed=int(((a < 0) & (b > 0)).sum()),
                             median_separation=float(np.median(signs[:, i])))
    return dict(pairs=count, tau_s=TAU_S, snapshots=result, branches=signals.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=12)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("Expected at least one pair")
    print(json.dumps(experiment(args.pairs), allow_nan=False, indent=2))
