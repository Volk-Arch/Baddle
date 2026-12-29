"""Separate free propagation, contact loss and retention of the receptor image.

Run in a separate process. Only free recall on copies is perturbed. For example
python -m scripts.wave_decay scratchpad/decay.json --seeds 1
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from memory import core
from memory.core import GRAIN_S, TAU_S, Core
from memory.crystal import Resonator
from memory.field import BeliefCore
from scripts.expectation_action import Head, SIDES, calibrate, pair, probe, train


@contextmanager
def lifetime(*, field=TAU_S, residual=TAU_S, shared=False, travel=False, release=False, contact=False):
    """Scope the clock to the two loss terms. Leave input and learning alone."""
    propagate, dissipate, expect = Core._propagate, Core._dissipate, Core._expect
    initial = core._KEEP
    kh, kr = math.exp(-GRAIN_S/field), math.exp(-GRAIN_S/residual)
    carried = None

    def transport(b):
        # Include the ME reflection in the field loss it can reimburse.
        with patch.object(core, "_KEEP", kh):
            return propagate(b)

    def leak(b, pressure=0.):
        nonlocal carried
        if travel:
            # Propagate only the unconfirmed wave. A stays in the receptor
            # basis. A fully cancelled wave must remain silent.
            r = b._lat.step(b.expectation(), area=b.medium.area)
            b._pending = r if b._absorbed is None else r + b._absorbed
        if shared:
            carried = (kr-initial)*b.expectation()
        with patch.object(core, "_KEEP", kr):
            dissipate(b, pressure)
        if (release or contact) and b._absorbed is not None:
            # Reduce both sides equally. Releasing a past contact must
            # never create a new residual. Use only the last actual front.
            a = b._absorbed
            if contact:
                held = 0.*a if b._front is None else b._cancelled(b._front.observed, a)
            else:
                held = (initial/kr)*a
            b._pending = b._pending - (a - held)
            b._absorbed = held

    def inject(b, incoming):
        nonlocal carried
        if carried is not None:
            j = incoming * (1.+b._heat).rsqrt()
            # The same in-phase amplitude cannot be supplied twice.
            b._pending = b._pending - b._cancelled(carried, j)
            carried = None
        expect(b, incoming)

    with patch.object(Core, "_propagate", transport), patch.object(Core, "_dissipate", leak), \
            patch.object(Core, "_expect", inject):
        yield


CASES = {
    "stock": {},
    "field": dict(field=math.inf),
    "slow": dict(residual=10*TAU_S),
    "still": dict(residual=math.inf),
    "both": dict(residual=math.inf, field=math.inf),
    "single": dict(residual=math.inf, shared=True),
    "travel": dict(residual=math.inf, travel=True),
    "released": dict(residual=math.inf, shared=True, release=True),
    "moving": dict(residual=math.inf, shared=True, release=True, travel=True),
    "contact": dict(residual=math.inf, shared=True, contact=True),
}


def pulse(n, k, seed, checkpoints, *, dtype=torch.complex64):
    """Unit energy in the interior. No images, actuator, or target."""
    b = BeliefCore(n, seed=seed, k_bonds=k)
    lat = b._lat
    sites = b.medium.sites.flatten()
    phase = np.random.default_rng(seed).uniform(0., 2*np.pi, n)
    start = torch.as_tensor(np.exp(1j*phase), device=b.H.device, dtype=dtype)
    start[sites] = 0.
    start /= start.norm()
    closed, loaded = start, start
    plastic = Resonator(lat, b.medium.sites)
    plastic.field = b.medium.field = start
    escaped = start.real.new_zeros((), dtype=torch.float64)
    rows = []
    for tick in range(1, max(checkpoints)+1):
        closed = lat.step(closed)
        loaded = lat.step(loaded)
        # A perfectly absorbing termination at the three sensory contacts.
        # This control is deliberately different from quiet runtime ports.
        escaped += loaded[sites].abs().square().double().sum()
        loaded[sites] = 0.
        plastic.step()
        previous = b.H
        b.medium.field = b._propagate()
        b.medium.record(previous, b.H)
        if tick in checkpoints:
            rows.append(dict(t=tick*GRAIN_S, closed=float(closed.norm().square()),
                             overlap=float(torch.vdot(start, closed).abs().square()),
                             plastic=float(plastic.field.norm().square()),
                             stock=float(b.H.norm().square()), loaded=float(loaded.norm().square()),
                             escaped=float(escaped)))
    for _ in range(max(checkpoints)):
        closed = lat.step(closed, backward=True)
    return dict(n=n, k=k, seed=seed, precision=str(dtype), samples=rows,
                reversal_error=float((start-closed).norm()))


def run(args, head):
    practice, poses = calibrate(head, 4, .4)
    data = []
    for seed in range(args.first, args.first + args.seeds):
        base = train(seed, practice, 1)
        for mapping in (1, -1):
            trained = pair(base, poses, mapping)
            for side in SIDES:
                cases = {}
                for name in args.cases:
                    with lifetime(**CASES[name]):
                        cases[name] = probe(trained, head, side, 1, args.cut, args.steps, False)
                data.append(dict(seed=seed, mapping=mapping, cue=side, trials=cases))
        args.out.write_text(json.dumps(dict(cut=args.cut, runs=data), allow_nan=False), encoding="utf-8")
        print(seed, {name: round(float(np.mean([r["cue"]*r["mapping"]*
                     np.degrees(1.4*r["trials"][name][-1]["pan"]) for r in data])), 5)
                     for name in args.cases}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--first", type=int, default=28)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--cut", choices=("intact", "blocked", "open"), default="intact")
    parser.add_argument("--pulse", action="store_true", help="Isolated propagation only, no Godot")
    parser.add_argument("--full", action="store_true", help="Use 16384 sites and 96 bonds for --pulse")
    parser.add_argument("--double", action="store_true", help="Run --pulse with a complex128 wave")
    parser.add_argument("--long", action="store_true", help="Extend --pulse to 300 seconds")
    args = parser.parse_args()
    if args.seeds < 1 or args.first < 0 or args.steps < 3:
        parser.error("Expected a positive seed count, nonnegative first seed and at least three steps")
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.pulse:
        geometry = (16384, 96) if args.full else (512, 16)
        dtype = torch.complex128 if args.double else torch.complex64
        ticks = (1, 50, 100, 267, 1000) + ((2000, 4000, 10000) if args.long else ())
        result = [pulse(*geometry, seed, ticks, dtype=dtype)
                  for seed in range(args.first, args.first+args.seeds)]
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    else:
        if args.full or args.double or args.long:
            parser.error("--full, --double and --long require --pulse")
        with Head() as head:
            run(args, head)
