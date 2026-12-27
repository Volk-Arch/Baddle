"""Change only the three physical contact patches on a fresh crystal.

Each trial receives the same light, acoustic phases, stretch and **imposed**
motor copy. We read the output of one isolated actuator every grain without
feeding it back into the next input. This measures direct sensitivity to
contact placement. A body moving in the world can also change its inputs.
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

import numpy as np

from memory.core import GRAIN_S
from memory.crystal import K_BONDS, N_UNITS, contact_sites
from memory.field import BeliefCore


GRAINS = 16
PORT = ["aa"]


def trial(n, k, seed, stimulus_seed, *, spread, coupled=True):
    sites = contact_sites(n, k, spread=True) if spread else None
    bc = BeliefCore(n, seed=seed, k_bonds=k, sites=sites, coupled=coupled)
    rng = np.random.default_rng(stimulus_seed)
    skin = rng.uniform(0, 2*np.pi, n)
    sound = rng.uniform(0, 2*np.pi, (GRAINS, n))
    light = rng.standard_normal((GRAINS, 8)) + 1j*rng.standard_normal((GRAINS, 8))
    outlet = []
    for i in range(GRAINS):
        start, end = i*GRAIN_S, (i+1)*GRAIN_S
        bc.retina(.2*light[i], start, end)
        bc.incident(bc._z(sound[i]), .2)
        bc.feel("bodyP", skin, start, end, 3. + np.sin(i))
        if i:
            motor, predicted = bc.motor_echo(PORT, [.5*np.cos(i)])
            bc.expect_motion(predicted)
        bc.live_to(end)
        if i:
            bc.settle_motion(motor, GRAIN_S)
        outlet.append(bc.motor_flow(PORT, GRAIN_S)[0])
    fields = dict(H=bc.H, area=bc.medium.area, MA=bc._MA_tot, ME=bc._ME_tot,
                  MM=bc._MM_tot, front=bc.sensory_front(), pending=bc._pending,
                  absorbed=bc._absorbed, expectation=bc.expectation())
    state = {name: x.cpu().numpy() for name, x in fields.items()}
    state["outlet"] = np.asarray(outlet)
    return bc.medium.sites.cpu().numpy(), state


def compare(reference, other):
    sites, baseline = reference
    layout, values = other
    readings = {}
    for key, x in baseline.items():
        y = values[key]
        norm = float(np.linalg.norm(x))
        delta = float(np.linalg.norm(y-x))
        readings[key] = dict(baseline=norm, measured=float(np.linalg.norm(y)), delta=delta,
                             relative=delta/norm if norm else None)
    return dict(changed_sites=int(np.count_nonzero(sites != layout)), norms=readings,
                outlet=values["outlet"].tolist())


def study(*, full=False, seed=42, stimulus_seed=274, coupled=True):
    n, k = (N_UNITS, K_BONDS) if full else (512, 16)
    args = n, k, seed, stimulus_seed
    reference = trial(*args, spread=False, coupled=coupled)
    repeat = compare(reference, trial(*args, spread=False, coupled=coupled))
    spread = compare(reference, trial(*args, spread=True, coupled=coupled))
    return dict(units=n, neighbors=k, seed=seed, stimulus_seed=stimulus_seed,
                grains=GRAINS, grain_s=GRAIN_S, feedback=False, coupled=coupled,
                outlet=reference[1]["outlet"].tolist(), repeat=repeat, spread=spread)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--legacy", action="store_true", help="Reproduce the old independent routing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stimulus-seed", type=int, default=274)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    result = study(full=options.full, seed=options.seed, stimulus_seed=options.stimulus_seed,
                   coupled=not options.legacy)
    print(f"{result['units']} nodes, {GRAINS} grains, fixed inputs, outlet disconnected")
    for case in ("repeat", "spread"):
        print(f"{case}   {result[case]['changed_sites']} changed sites")
        print("field          baseline     measured        delta     relative")
        for key, r in result[case]["norms"].items():
            relative = "-" if r["relative"] is None else f'{r["relative"]:.6g}'
            print(f'{key:12} {r["baseline"]:12.6g} {r["measured"]:12.6g} {r["delta"]:12.6g} {relative:>12}')
    if options.output:
        raw = json.dumps(result, allow_nan=False, indent=2)
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("x", encoding="utf8") as f:
            f.write(raw + "\n")
