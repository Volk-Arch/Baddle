"""Record one open-loop Godot trial, with no learner or scene feedback.

Setpoints balance exactly in pairs. The archive contains only measured inputs,
including the controller output at each physics tick, never the setpoints.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from world.room_link import PORTS, SENSES, SHAPE, SITES, SUBSTEPS, Room


def excitation(steps, seed):
    """Independent, randomly held equilibria. Each has an equal opposite hold."""
    rng = np.random.default_rng(seed)
    sequence = np.zeros((steps, len(PORTS)))
    for column in sequence.T:
        pairs = steps // 2
        holds = []
        while pairs:
            width = min(pairs, int(rng.integers(2, 11)))
            level = rng.uniform(-1, 1)
            holds.extend([(width, level), (width, -level)])
            pairs -= width
        rng.shuffle(holds)
        start = 0
        for width, level in holds:
            column[start:start + width] = level
            start += width
    return sequence


def record(*, out, site, steps, seed, still=False):
    if steps < 1 or out.suffix != ".npz":
        raise ValueError("Expected positive steps and a .npz output")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    commands = ([None] * steps if still else
                [dict(zip(PORTS, row, strict=True)) for row in excitation(steps, seed)])
    drive = np.empty((steps, SUBSTEPS, len(PORTS)), np.float32)
    body = np.empty((steps, SUBSTEPS, len(SENSES)), np.float32)
    left = np.empty((steps, *SHAPE), np.uint8)
    right = np.empty_like(left)
    pcm = np.empty((steps, 2205), np.float32)
    # A held equilibrium has no new setpoint boundary in the entire window.
    previous_ticks = SUBSTEPS if still else 0
    with Room(site, continuous=False) as room:
        for i, command in enumerate(commands):
            frame = room.drive(command)  # None holds the initial equilibrium.
            history, obs = frame.history, frame.senses
            if history is None or history.ticks != SUBSTEPS or history.previous_ticks != previous_ticks:
                raise ValueError(f"Invalid lockstep history at window {i}")
            if obs.pcm.shape != pcm.shape[1:]:
                raise ValueError(f"Invalid PCM window {i}")
            drive[i], body[i] = history.drive, history.body
            left[i], right[i], pcm[i] = obs.left, obs.right, obs.pcm

    with out.open("xb") as stream:
        np.savez_compressed(stream, drive=drive, body=body, left=left, right=right, pcm=pcm)
    print(f"{out}: {steps} windows, peak drive {np.max(np.abs(drive), axis=(0, 1))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--still", action="store_true", help="Hold the initial equilibrium")
    parser.add_argument("--out", type=Path, required=True)
    record(**vars(parser.parse_args()))
