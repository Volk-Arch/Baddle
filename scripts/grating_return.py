"""One-axis Godot 4.5 return-to-familiar-grating benchmark on Baddle-Zero.

python -m scripts.grating_return --paired
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import numpy as np

from memory.zero import ZeroCore
from scripts.pan_fixture import Head
from world.room_link import DT

PORTS = ["pan"]
SIDES = (-1, 1)
RAD_PER_PAN = 1.4
AZIMUTH = np.arange(8) * (2.0 * np.pi / 8.0)


def grating(pan: float) -> np.ndarray:
    return np.tile(np.cos(AZIMUTH + RAD_PER_PAN * pan), (4, 1)) / 4.0


def record(head: Head, effort: float):
    practice, poses = {}, {}
    for side in SIDES:
        head.reset()
        drive = [0.0] * 3 + [side * 0.4] * 8 + [0.0] * 4 + [-side * 0.4] * 8 + [0.0] * 4
        practice[side] = [(u, head.step(u)) for u in drive]
        head.reset()
        for _ in range(15):
            measured = head.step(side * effort)
        poses[side] = float(measured[-1])
    if not poses[-1] < 0 < poses[1]:
        raise ValueError("Godot did not reach opposing poses")
    return practice, poses


def probe(head: Head, trained: ZeroCore, ref: float, polarity: int, mode: str, steps: int):
    """Each fork starts at rest, after the same passive exposure and sleep."""
    b = deepcopy(trained)
    if mode == "no_adjoint":
        # Keep exploration, efference, plasticity and the real actuator connected.
        b.adjoint_read = lambda bonds, wave: wave.new_zeros(wave.shape)
    pole = b.motor_poles(PORTS)[0]
    head.reset()
    cmd = 0.0
    gains = []
    for i in range(steps):
        pos = float(head.step(polarity * cmd)[-1])
        if i == 0 and abs(pos) > 1e-6:
            raise ValueError("Head did not start at rest at zero")
        z = b.project(grating(pos))
        b.step(z, DT, motor_copy=pole * cmd if abs(cmd) > 1e-6 else None,
               explore=mode in ("explore", "no_adjoint"), windings=PORTS)
        cmd = b.act(PORTS, open_loop=(mode == "open"))[0]
        gains.append(np.degrees(RAD_PER_PAN * (abs(ref) - abs(ref - pos))))
    return gains


def stats(values):
    return {"n": len(values), "closer": int(np.count_nonzero(values > 0)), "mean_deg": round(float(values.mean()), 2)}


def run_benchmark(seeds: list[int], steps: int = 80, polarity: int | None = None, *, paired: bool = False) -> dict:
    if not seeds or steps < 1:
        raise ValueError("Specify at least one seed and one step")
    polarities = (1, -1) if paired else (1,)
    if polarity is not None:
        polarities = (polarity,)
    modes = ("intact", "explore", "no_adjoint") if paired else ("intact", "open")
    gains = {mode: [] for mode in modes}
    with Head() as head:
        practice, poses = record(head, 0.5)
        for seed, pol in product(seeds, polarities):
            base = ZeroCore(n=512, k=16, seed=seed)
            pole = base.motor_poles(PORTS)[0]
            for side in ((-1, 1) if seed % 2 else (1, -1)) * 2:
                base.sleep(0.0)
                for drive, positions in practice[side]:
                    cmd = pol * drive
                    z = base.project(grating(positions[-1]))
                    base.step(z, DT, motor_copy=pole * float(cmd) if abs(cmd) > 1e-6 else None)
            base.sleep(0.0)
            for side in SIDES:
                ref = poses[side]
                trained = deepcopy(base)
                z_ref = trained.project(grating(ref))
                for _ in range(60):
                    trained.step(z_ref, DT)
                trained.sleep(7200.0)
                for mode in modes:
                    gains[mode].append(probe(head, trained, ref, pol, mode, steps))
    series = {mode: np.asarray(rows) for mode, rows in gains.items()}
    result = {mode: stats(rows[:, -1]) for mode, rows in series.items()}
    if paired:
        result["setup"] = dict(seeds=seeds, polarities=polarities, sides=SIDES, end_s=steps * DT)
        result["at_seconds"] = {
            str(t): {mode: stats(rows[:, round(t / DT) - 1]) for mode, rows in series.items()}
            for t in (1.5, 4, 6, 8) if round(t / DT) <= steps
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--polarity", type=int, choices=(-1, 1), help="Default +1, both polarities with --paired")
    parser.add_argument("--paired", action="store_true", help="Compare spontaneous activity and loss of adjoint drive")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    summary = run_benchmark(list(range(args.first, args.first + args.seeds)), args.steps, args.polarity, paired=args.paired)
    print(json.dumps(summary, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
