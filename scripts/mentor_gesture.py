"""Paired visual perturbation. Two parked cameras hear the same greeting.
The only intervention is in the demonstrator. Compare motor signals in isolated
students, without applying them to the scene or saving test-time plasticity.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from world.room_link import DT, DriveHistory, Observation, Room, DUAL_SENSES
from world.room import RoomBody
from scripts.world_life import write

FRAMES = 40
HEADINGS = (0., -.18, .18)
ARMS = ("lift", "left_lift")


def capture(path):
    """Change one joint gesture, never substitute a synthesized retinal image."""
    with Room("show", dual=True) as room:
        initial = room.drive().state
    data = {}
    for i, yaw in enumerate(HEADINGS):
        state = deepcopy(initial)
        state["head"][1] = yaw
        state["servo"]["intent"][2] = -yaw/1.4
        for enabled in (False, True):
            state["mentor"]["wave_hand"] = enabled
            with Room(resume=state, dual=True) as room:
                samples = [room.drive() for _ in range(FRAMES)]
            frames = np.stack([[s.senses.left, s.senses.right] for s in samples])
            data[f"eye{i}_{int(enabled)}"] = frames
            physical = dict(pcm=[s.senses.pcm for s in samples],
                            body=[list(s.senses.body.values()) for s in samples],
                            encoders=[s.history.body for s in samples],
                            drive=[s.history.drive for s in samples],
                            boundary=[s.history.previous_ticks for s in samples])
            for key, rows in physical.items():
                name = f"{key}{i}"
                if enabled and not np.array_equal(data[name], rows):
                    raise ValueError(f"Unmatched nonvisual signal {name}")
                data[name] = np.asarray(rows)
        onset = validate_pair(data[f"eye{i}_0"], data[f"eye{i}_1"])
        print("Matched voice and body", i, "first visual change", onset, flush=True)
    np.savez_compressed(path, **data)


def validate_pair(a, b):
    if a.shape != b.shape or a.ndim != 5 or len(a) != FRAMES or a.shape[1] != 2:
        raise ValueError("Expected paired stereo frames")
    changes = np.flatnonzero((a != b).reshape(len(a), -1).any(1))
    if not len(changes) or not 5 <= changes[0] <= 10:
        raise ValueError("Expected an identical lead-in and a visible greeting")
    return int(changes[0])


def play(checkpoint, eyes, stream):
    from scripts.mentor_probe import learner
    rt, _ = learner(checkpoint)
    student = RoomBody(rt, dual=True)
    commands = []
    for i, (left, right) in enumerate(eyes):
        obs = Observation(left, right, dict(zip(DUAL_SENSES, stream["body"][i], strict=True)), stream["pcm"][i])
        history = DriveHistory(stream["drive"][i], stream["encoders"][i], int(stream["boundary"][i]))
        action, _ = student.respond(obs, history)
        commands.append([action[p] for p in ARMS])
    return np.asarray(commands)


def contrast(still, wave, onset):
    """Fixed 3 s window and the two signed motor differences, no best-arm selection."""
    stop = onset+round(3./DT)
    if onset < 1 or len(still) < stop or still.shape != wave.shape:
        raise ValueError("Incomplete comparison")
    d = wave-still
    return dict(onset=onset, before_rms=float(np.mean(d[:onset]**2)**.5),
                effect_rms=float(np.mean(d[onset:stop]**2)**.5),
                lift_delta=d[onset:stop].mean(axis=0).tolist(),
                still=still.tolist(), wave=wave.tolist())


def evaluate(folder, inputs, output):
    from scripts.mentor_retention import PHASES, digest
    if output.suffix != ".json":
        raise ValueError("Use a separate JSON output")
    record = dict(heading_rad=HEADINGS, ports=ARMS, stimulus=sha256(inputs.read_bytes()).hexdigest(),
                  frame_s=DT, complete=False, trials={})
    with np.load(inputs, allow_pickle=False) as data:
        for phase in PHASES:
            checkpoint = folder/f"{phase}.baddle"
            before = digest(checkpoint)
            pairs = []
            for i in range(len(HEADINGS)):
                eyes = [data[f"eye{i}_{j}"] for j in (0, 1)]
                onset = validate_pair(*eyes)
                stream = {k: data[f"{k}{i}"] for k in ("body", "pcm", "encoders", "boundary", "drive")}
                traces = []
                for frames in eyes:
                    gc.collect()
                    traces.append(play(checkpoint, frames, stream))
                pairs.append(contrast(*traces, onset))
                print(phase, i, pairs[-1]["lift_delta"], "prefix", pairs[-1]["before_rms"], flush=True)
            if digest(checkpoint) != before:
                raise ValueError("Checkpoint changed during testing")
            record["trials"][phase] = dict(checkpoint=before, pairs=pairs,
                mean_lift_delta=np.mean([p["lift_delta"] for p in pairs], axis=0).tolist())
            write(output, record)
    record["complete"] = True
    write(output, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.experiment:
        if args.inputs.suffix != ".npz" or args.output:
            parser.error("Use a .npz path to capture the stimulus pairs")
        capture(args.inputs)
    elif args.output:
        evaluate(args.experiment, args.inputs, args.output)
    else:
        parser.error("Evaluation requires --output FILE.json")
