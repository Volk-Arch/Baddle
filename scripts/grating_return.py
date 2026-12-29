"""One-axis Godot 4.5 return-to-familiar-grating benchmark on Baddle-Zero (`ZeroCore`)."""
from __future__ import annotations

import argparse
from copy import deepcopy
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


def run_benchmark(seeds: list[int], steps: int = 80, polarity: int = 1) -> dict:
    with Head() as head:
        practice, poses = record(head, 0.5)
        gains = {c: [] for c in ("intact", "open")}
        for seed in seeds:
            base = ZeroCore(n=512, k=16, seed=seed)
            pole = base.motor_poles(PORTS)[0]
            for side in ((-1, 1) if seed % 2 else (1, -1)) * 2:
                base.sleep(0.0)
                for drive, positions in practice[side]:
                    cmd = polarity * drive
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
                for cut in ("intact", "open"):
                    b = deepcopy(trained)
                    head.reset()
                    cmd = 0.0
                    for _ in range(steps):
                        pos = head.step(polarity * cmd)
                        z = b.project(grating(pos[-1]))
                        b.step(z, DT, motor_copy=pole * float(cmd) if abs(cmd) > 1e-6 else None)
                        cmd = b.act(PORTS, open_loop=(cut == "open"))[0]
                    gains[cut].append(float(np.degrees(RAD_PER_PAN * (abs(ref) - abs(ref - pos[-1])))))
    return {
        cut: {"n": len(v), "closer": sum(x > 0 for x in v), "mean_deg": round(float(np.mean(v)), 2)}
        for cut, v in gains.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--polarity", type=int, default=1, choices=(-1, 1))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    summary = run_benchmark(list(range(args.first, args.first + args.seeds)), args.steps, args.polarity)
    print(json.dumps(summary, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
