"""Fixed fixation. Measure the spatial component of the unfinished wave.

Only the new optical band and actual joint encoders reach the lattice.
No motor pulse, foveal recognition, object key, target or result feedback.
The examiner projects the wave on the optical difference of two scenes.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from body.self_motion import Body
from body.vestibular import Vestibular
from memory.field import BeliefCore, GRAIN_S, TAU_S
from scripts.checks import pin
from scripts.vision_probe import expose
from vision.look import Vision
from world.room import RoomBody
from world.room_link import DT, SUBSTEPS


def record(path):
    from scripts.table_return import place
    from world.room_link import Room
    with Room("tables", dual=True, velocity=True) as room:
        state = room.drive().state
    samples = {}
    for side in ("a", "b", "empty"):
        pose = place(state, "a" if side == "empty" else side)
        if side == "empty":  # behind the cameras, outside their field
            pose["props"][pose["tables"]["ball"]][0] = [0., .085, 92.]
        with Room(resume=pose, dual=True, velocity=True) as room:
            for _ in range(3):
                sample = room.drive()
            samples[side] = np.stack((sample.senses.left, sample.senses.right))
            samples[side + "_body"] = sample.history.body
    np.savez_compressed(path, **samples)


def images(path):
    with np.load(path, allow_pickle=False) as data:
        readings = data["empty_body"]
        lights = {}
        for name in ("a", "b", "empty"):
            if not np.array_equal(readings, data[name + "_body"]):
                raise ValueError("The encoders changed across scenes")
            left, right = data[name]
            lights[name] = expose(Vision(), left, right=right)["contrast"]
    return lights, readings


def trial(bc, lights, readings, familiar, result, *, seconds=3.):
    # Calibrate the observer using the actual input projection. The two
    # reference images are never presented to the learner for calibration.
    def mode(x):
        from memory.crystal import EYE
        import torch
        v = torch.as_tensor(x.ravel(), dtype=bc.H.dtype, device=bc.H.device)
        p = torch.as_tensor(bc.prepare(v.numel(), spatial=True), device=v.device)
        return bc.medium.wire(bc._cue(p @ v), EYE) * v.norm()

    axis = mode(lights["a"]) - mode(lights["b"])
    power = float(axis.norm().square())
    if not power:
        raise ValueError("No optical difference between the scenes")
    rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _clock=0.,
                         body=Body(), vestibular=Vestibular(bc.seed, bc.n))
    body = RoomBody(rt, dual=True, effort=True)

    def present(side, duration):
        frames = round(duration / DT)
        for _ in range(frames):
            begin = rt._clock
            body._sense(readings, DT / SUBSTEPS)
            rt._clock += DT
            bc.retina(lights[side], begin, rt._clock, spatial=True)
            bc.live_to(rt._clock)

    def measure():
        rest = bc.expectation()
        return dict(contrast=float((axis.conj() @ rest).real) / power,
                    rms=float(rest.norm()) * bc.x_min)

    present(familiar, seconds)
    before = measure()
    present("empty", .3)
    gap = measure()
    present("empty", TAU_S - .3)
    prior = measure()
    present(result, DT)
    first = measure()
    present(result, .5)
    return dict(familiar=familiar, result=result, before=before, gap=gap,
                prior=prior, first=first, later=measure(), seed=bc.seed)


def run(path, seeds, *, full=False):
    lights, readings = images(path)
    rows = []
    for seed in range(seeds):
        for history in ("a", "b", "empty"):
            pair = []
            for seen in ("a", "b"):
                pin(seed)
                bc = BeliefCore(seed=seed) if full else BeliefCore(n_units=512, k_bonds=16, seed=seed)
                pair.append(trial(bc, lights, readings, history, seen))
                del bc
            if pair[0]["prior"] != pair[1]["prior"]:
                raise RuntimeError("Pre-reveal states diverged")
            rows.extend(pair)
            print(seed, history, *[round(pair[0][t]["contrast"], 5) for t in ("before", "gap", "prior")],
                  *[round(r["first"]["contrast"], 5) for r in pair], flush=True)
    return dict(full=full, duration_s=3., gap_s=TAU_S, grain_s=GRAIN_S,
                source_sha256=sha256(path.read_bytes()).hexdigest(), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    path = args.folder / "eyes.npz"
    if args.record:
        if path.exists():
            parser.error("Choose a fresh folder to record the stimuli")
        record(path)
    report = run(path, args.seeds, full=args.full)
    out = args.folder / ("full.json" if args.full else "small.json")
    out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
