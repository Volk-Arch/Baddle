"""Does the next spatial contrast lead after the light disappears?

python -m scripts.occluded_motion scratchpad/motion.json --seeds 8

Unit luminance impulses on the head-centred eye grid. Only the examiner
knows the continuation. Each exposure lasts one grain. No camera or motor
copy. With --current the eye also measures the motion between lit cells.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from memory.core import GRAIN_S
from memory.crystal import contact_sites
from memory.field import BeliefCore
from vision.eye import default_eye
from vision.look import retinal_current


def show(b, frames, center, direction, steps):
    previous = None
    for i in steps:
        t = b.lived_to
        light, cells = frames[center + i * direction]
        if previous is not None:
            b.retina(retinal_current(previous, cells), t, t + GRAIN_S)
        b.retina(light, t, t + GRAIN_S, spatial=True)
        b.live_to(t + GRAIN_S)
        previous = cells


def score(probes, wave):
    """Signed projection per site. A win requires positive support and no tie."""
    values = ((probes.conj() @ wave).real / wave.numel()).tolist()
    peak = max(values)
    winner = ("tie" if values.count(peak) > 1 else "none" if peak <= 0
              else ("next", "stay", "back")[values.index(peak)])
    a, b, c = values
    return dict(next=a, stay=b, back=c, margin=a-max(b, c), winner=winner)


def probe(base, frames, center, direction):
    b = deepcopy(base)
    show(b, frames, center, direction, (-2, -1, 0))
    slope = b.free_current(b.H)  # Diagnostic tangent at the last lit grain.
    bare = slope - b._lat.induced(b.H, b.medium.area)
    b.live_to(b.lived_to + GRAIN_S)  # No fourth observation.
    probes = torch.stack([b._eye_contact(frames[center + i * direction][0], True)
                          for i in (1, 0, -1)])
    return dict(R=score(probes, b.expectation()), H=score(probes, b.H),
                slope=score(probes, slope), slope_without_strain=score(probes, bare))


def experiment(seed, frames, center, novel, sites):
    def read(b, phase, case, position, direction, trained=()):
        # Before the probe writes any of its own transitions.
        norms = dict(MA=float(b._MA_tot.norm()), ME=float(b._ME_tot.norm()), d=float(b.medium.area.norm()))
        return dict(seed=seed, phase=phase, case=case, center=position, direction=direction,
                    trained=trained, norms=norms, **probe(b, frames, position, direction))

    empty = BeliefCore(512, seed=seed, k_bonds=16, sites=sites)
    for d in (-1, 1):
        yield read(empty, "before", "original", center, d)
        yield read(empty, "before", "shifted", novel, d)

    # Alternate both sweeps in one crystal, balancing their order across seeds.
    both = (-1, 1) if seed % 2 == 0 else (1, -1)
    for trained in ((-1,), (1,), both):
        b = deepcopy(empty)
        for d in trained * 10:
            b.wake_at(0.)  # Isolate sweeps, avoiding an artificial end-to-start jump.
            show(b, frames, center, d, range(-2, 3))
        for phase, seconds in (("trained", 0.), ("slept", 7200.)):
            b.wake_at(seconds, slept=seconds)
            if len(trained) == 2:
                for d in (-1, 1):
                    yield read(b, phase, "both", center, d, trained)
            else:
                d = trained[0]
                yield read(b, phase, "same", center, d, trained)
                yield read(b, phase, "reverse", center, -d, trained)
                yield read(b, phase, "shifted", novel, d, trained)


def measure(seeds, *, current=False, spread=False):
    eye = default_eye()
    ring, center = eye.rings // 2, eye.spokes // 4
    novel = center + eye.spokes // 2
    light = np.zeros((eye.spokes, eye.rings, eye.spokes, 2), np.complex64)
    light[:, ring, :, 0] = np.eye(eye.spokes)
    frames = []
    for contrast in light:
        cells = None
        if current:
            # A unit response in one orientation. Direction is never passed
            # to the detector. It can only compare the two observed arrays.
            z = np.zeros((*contrast.shape[:2], len(eye.theta)), np.complex64)
            z[..., 0] = contrast[..., 0]
            cells = SimpleNamespace(z=z, seen=np.ones(z.shape[:2], bool))
        frames.append((contrast, cells))
    sites = contact_sites(512, 16, spread=spread)
    rows = [row for seed in range(seeds) for row in experiment(seed, frames, center, novel, sites)]
    summary = {}
    for key in dict.fromkeys((r["phase"], r["case"]) for r in rows):
        group = [r for r in rows if (r["phase"], r["case"]) == key]
        entry = summary["/".join(key)] = dict(count=len(group))
        for name in ("R", "H", "slope", "slope_without_strain"):
            winners = [r[name]["winner"] for r in group]
            margins = [r[name]["margin"] for r in group]
            entry[name] = dict(wins={k: winners.count(k) for k in ("next", "stay", "back", "tie", "none")},
                               min_margin=min(margins), mean_margin=float(np.mean(margins)))
    return dict(grid=[eye.rings, eye.spokes], ring=ring, grain_s=GRAIN_S, seeds=seeds, current=current, spread=spread,
                sweeps_per_direction=10, units=512, bonds=16, summary=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--current", action="store_true")
    parser.add_argument("--spread", action="store_true", help="Move all three contact patches to the periphery")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Expected a positive seed count")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    torch.set_num_threads(1)
    data = json.dumps(measure(args.seeds, current=args.current, spread=args.spread), indent=2, allow_nan=False)
    if args.out is None:
        print(data)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data, encoding="utf-8")
