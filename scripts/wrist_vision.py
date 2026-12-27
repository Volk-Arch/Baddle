"""Does the copy of a wrist current predict which optical change follows?

In a stationary fixture both wrists are in view. The experimenter supplies
one current at a time. Compare actual measured stereo pairs across pulses
from the identical pose. Only the copied currents and the spatial optical
input of the eye reach the crystal. No object keys, poses or joint readings.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory.field import BeliefCore
from scripts.checks import pin
from scripts.vision_probe import expose
from vision.look import Vision
from world.room import emission
from world.room_link import DT, DUAL_PORTS, Room


def record(path, strength):
    with Room("tables", dual=True, effort=True) as sim:
        start = sim.drive().state
    # Mechanical fixture, outside the learner. Start above the camera's lower edge.
    hold = dict.fromkeys(DUAL_PORTS, 0.)
    for prefix, side in (("", 1), ("left_", -1)):
        hand = np.array([side * .22, 1.20, -.48])
        start[prefix + "target"] = hand.tolist()
        start[prefix + "hand"] = (np.array(start["pose"]) + hand).tolist()
        hold[prefix + "lift"] = (1.20 - .23) / (1.48 - .23)
        hold[prefix + "reach"] = (.48 - .32) / (.82 - .32)
    hold["tilt"] = start["head"][0] / 1.32
    samples = {}
    for axis in ("slide", "left_slide"):
        with Room(resume=start, dual=True, effort=True) as sim:
            for _ in range(3):
                pre = sim.drive(hold)
            post = sim.drive(dict(hold, **{axis: strength if axis == "slide" else -strength}))
            for name, frame in (("before", pre), ("after", post)):
                samples[axis + name] = np.stack([frame.senses.left, frame.senses.right])
            samples[axis + "copy"] = np.stack([pre.history.drive[-1], post.history.drive[0]])
    if not np.array_equal(samples["slidebefore"], samples["left_slidebefore"]):
        raise RuntimeError("Initial views differ")
    np.savez_compressed(path, **samples)


def pairs(path):
    with np.load(path, allow_pickle=False) as data:
        result = []
        for axis in ("slide", "left_slide"):
            eye = Vision()
            frames = []
            for t in ("before", "after"):
                left, right = data[axis + t]
                frames.append(expose(eye, left, right=right)["contrast"])
            result.append((data[axis + "copy"], frames))
        return result


def pulse(bc, copy, frames, *, train):
    bc.wake_at(0.)
    bc.retina(frames[0], 0., 3*DT, spatial=True)
    bc.live_to(3*DT)
    stroke, change = emission(bc, *copy)
    m, expected = bc.motor_echo(["room." + k for k in DUAL_PORTS], stroke, change=change)
    bc.expect_motion(expected)
    bc.retina(frames[1], 3*DT, 4*DT, spatial=True)
    bc.live_to(4*DT)
    result = bc.settle_motion(m if train else None, DT)
    return result


def trial(bc, samples, reverse=False, repeats=8, transfer=None):
    # Cross the two optical wires during learning, independently of the
    # current, to distinguish an acquired association from a prior bias.
    for i in range(repeats):
        for k in (i % 2, 1 - i % 2):
            pulse(bc, samples[k][0], samples[k ^ reverse][1], train=True)
    frozen = bc.MM.clone()
    rows = []
    for label, probes in (("recall", samples), ("transfer", transfer)):
        if probes is None:
            continue
        for k, (copy, _) in enumerate(probes):
            pair = [pulse(bc, copy, frames, train=False) for _, frames in probes]
            if not pair[0].expected.equal(pair[1].expected):
                raise RuntimeError("Different predictions from the same pulse")
            errors = [float(p.error.norm() / p.observed.norm()) for p in pair]
            rows.append(dict(seed=bc.seed, test=label, crossed=reverse, actuator=k,
                             learned=errors[k ^ reverse], other=errors[1 - (k ^ reverse)]))
    if not bc.MM.equal(frozen):
        raise RuntimeError("Measurement changed memory")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--transfer", action="store_true", help="Record new inputs for a weaker pulse")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    source = args.folder / "wrists.npz"
    weaker = args.folder / "weaker.npz"
    if args.record:
        if source.exists():
            parser.error("Choose a fresh folder for new measurements")
        record(source, .95)
    if args.transfer:
        if weaker.exists():
            parser.error("Choose a fresh folder for a new transfer pair")
        record(weaker, .70)
    samples = pairs(source)
    transfer = pairs(weaker) if weaker.exists() else None
    output = []
    for seed in range(3):
        for reverse in (False, True):
            pin(seed)
            result = trial(BeliefCore(seed=seed), samples, reverse, transfer=transfer)
            print(result, flush=True)
            output.extend(result)
    (args.folder / "wrists.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf8")
