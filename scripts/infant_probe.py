"""Passive rotations and a moving patch. Only the examiner sees world angles.

python -m scripts.infant_probe scratchpad/infant.json
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from house.runtime import Runtime
from scripts.checks import NOON_S, pin
from world.room import RoomBody
from world.room_link import DT, PORTS, SENSES, SHAPE, SUBSTEPS, DriveHistory, Observation


# Multiples of a common yaw excursion. Neck and chassis can reinforce or
# cancel each other. The target moves half as fast as the turning camera.
ROTATIONS = {"still": (0., 0.), "neck": (1., 0.), "body": (0., 1.),
             "together": (.5, .5), "opposed": (-1., 1.)}
TARGETS = {"negative": -.5, "fixed": 0., "positive": .5}


def sweep():
    """Rest, turn, hold, reverse, hold, return. Angles are radians."""
    return .04 * np.r_[np.zeros(6), 1:6, 5, 5, 5, 4:-6:-1, -5, -5, -5, -4:1]


def render(angle, texture):
    """Project a textured angular patch onto a 90° pinhole camera."""
    h, w = SHAPE[:2]
    y, x = np.indices((h, w))
    x, y = (x + .5 - w/2)/(w/2), (h/2 - y - .5)/(w/2)
    c, s = np.cos(angle), np.sin(angle)
    # Express camera rays in the patch's own frame before sampling.
    u, v = (w/2) * (x*c - s)/(c + x*s), (w/2) * y/(c + x*s)
    radius = len(texture)//2
    inside = u*u + v*v < radius**2
    frame = np.full(SHAPE, 120, dtype=np.uint8)
    frame[inside] = texture[np.floor(radius - v[inside]).astype(int),
                            np.floor(radius + u[inside]).astype(int)]
    return frame


def passive_turn(pan0, pan1, spin):
    """Six encoder readings. No outgoing command, label or reward."""
    enc = np.zeros((SUBSTEPS, len(SENSES)))
    enc[:, SENSES.index("pan")] = np.linspace(pan0, pan1, SUBSTEPS + 1)[1:] / 1.4
    enc[:, SENSES.index("spin")] = spin / 1.6
    return DriveHistory(np.zeros((SUBSTEPS, len(PORTS))), enc, 0)


def follow(frames, neck, chassis):
    """Identical initial conditions. The next eye position comes from Runtime."""
    rt = Runtime(auto_load=False)
    rt.night.entrain(NOON_S)
    body = RoomBody(rt)
    pcm = np.zeros(round(22050 * DT), np.float32)
    eye = []
    p0 = b0 = 0.
    for rgb, p, b in zip(frames, neck, chassis, strict=True):
        # Distant patch. The two cameras receive identical rays.
        body.respond(Observation(rgb, rgb, {}, pcm), passive_turn(p0, p, (b - b0) / DT))
        eye.append(rt.gaze.eye)
        p0, b0 = p, b
    if rt.substrate.belief_core.MM is not None:
        raise RuntimeError("Passive rotation wrote a motor association")
    return np.asarray(eye)


def rms_deg(x):
    return float(np.degrees(np.sqrt(np.mean(np.square(x)))))


def score(path, camera, eyes):
    """Evaluate actual gaze in world coordinates, without fitting a delay."""
    start = int(np.flatnonzero(path)[0])
    world = {name: camera + eye[:, 0] for name, eye in eyes.items()}
    target = path / 2
    # Include reversals and holds. Exclude the common initial fixation only.
    span = slice(start, None)
    contrast = (world["positive"] - world["negative"])[span] / 2
    goal = target[span]
    extrema = [np.flatnonzero(path == peak)[-1] for peak in (path.max(), path.min())]
    return dict(
        first_eye_difference_deg=float(np.degrees(np.linalg.norm(
            eyes["positive"][start] - eyes["negative"][start]))),
        fixed_error_deg=rms_deg(world["fixed"][span]),
        moving_error_deg={k: rms_deg((world[k] - path * direction)[span])
                          for k, direction in TARGETS.items() if direction},
        contrast_error_deg=rms_deg(contrast - goal),
        no_tracking_error_deg=rms_deg(goal),
        contrast_gain=float(contrast @ goal / (goal @ goal)),
        ordered_at_holds=[bool(world["negative"][i] * path[i] < world["fixed"][i] * path[i]
                               < world["positive"][i] * path[i]) for i in extrema])


def pattern(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 100, (48, 48, 1), dtype=np.uint8) + np.array([155, 12, 5], np.uint8)


def experiment(seed):
    path = sweep()
    texture = pattern(seed)
    # A shared movie for every condition with the same relative trajectory.
    movies = {}
    eyes, scores = {}, {}
    for name, (neck, chassis) in ROTATIONS.items():
        camera = neck + chassis
        eyes[name] = {}
        for key, direction in TARGETS.items():
            relative = direction - camera
            if relative not in movies:
                movies[relative] = [render(relative * t, texture) for t in path]
            pin(seed)
            eyes[name][key] = follow(movies[relative], neck * path, chassis * path)
            gc.collect()
        scores[name] = score(path, camera * path, eyes[name])
        print(name, scores[name], flush=True)
    # A moving patch in a motionless camera produces the very same pixels
    # as the fixed patch under a passive turn. Remove the encoder signal.
    zero = np.zeros_like(path)
    pin(seed)
    replay = follow(movies[-1.], zero, zero)
    first = int(np.flatnonzero(path)[0])
    compensation = {name: float((replay[first, 0] - eyes[name]["fixed"][first, 0]) / path[first])
                    for name in ("neck", "body", "together")}
    print("first turn, fraction compensated", compensation, flush=True)
    return dict(seed=seed, dt=DT, radians=path.tolist(), rotations=ROTATIONS, targets=TARGETS,
                scores=scores, compensation=compensation, replay_eye=replay.tolist(),
                eyes={k: {d: a.tolist() for d, a in rows.items()} for k, rows in eyes.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = experiment(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
