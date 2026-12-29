"""Return to a familiar grating with a single optical band and Godot pan.

python -m scripts.grating_return OUTPUT.json [--polarity -1]

The fixture converts six measured pan samples per interval into exposures.
Only the examiner knows the saved pose and computes the signed displacement.
The actuator receives the learner's previous output throughout each probe.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from memory import core, field, timewaves
from memory.field import BeliefCore
from scripts.pan_fixture import Head
from world.room import couple_drive, emission
from world.room_link import DT, SUBSTEPS


PORTS = ["room.pan"]
SIDES = (-1, 1)
CUTS = ("intact", "open", "no_imprint")
RAD_PER_PAN = 1.4
AZIMUTH = np.arange(8) * (2*np.pi/8)
STILL_S, SLEEP_S = 6., 7200.


def grating(pan):
    """One azimuthal period of signed contrast. Its norm is one at every pose."""
    return np.tile(np.cos(AZIMUTH + RAD_PER_PAN * pan), (4, 1)) / 4.


def record(head, effort):
    """Two mirrored, equally powered calibration excursions. Start each at rest."""
    practice, poses = {}, {}
    for side in SIDES:
        head.reset()
        drive = [0.]*3 + [side*.4]*8 + [0.]*4 + [-side*.4]*8 + [0.]*4
        practice[side] = [(u, head.step(u)) for u in drive]
        head.reset()
        for _ in range(15):
            measured = head.step(side * effort)
        poses[side] = float(measured[-1])
    if not poses[-1] < 0 < poses[1]:
        raise ValueError("Godot did not reach opposing poses")
    return practice, poses


def expose(b, index, positions, previous, command):
    """Use observed levels for both the retina and MM's two-frame difference."""
    start, end = index*DT, (index+1)*DT
    if index:
        hold, change = emission(b, [previous], [command])
        m = b.motor_source(PORTS, hold, change=change) if hold.any() or change.any() else None
        b.open_motion(m, start, end)
    for i, pan in enumerate(positions):
        b.retina(grating(pan), start + i*DT/SUBSTEPS, start + (i+1)*DT/SUBSTEPS)
    with b.motor_interval(start, end):
        b.live_to(end)
    if index:
        b.settle_motion(m, DT)
    return b.motor_flow(PORTS)[0]


def calibrate(seed, practice, repeats, polarity):
    b = BeliefCore(512, k_bonds=16, seed=seed)
    couple_drive(b, PORTS)
    for side in (SIDES if seed % 2 else SIDES[::-1]) * repeats:
        # Disconnected resets cannot teach an optical jump at a fixture boundary.
        b.wake_at(0.)
        previous = 0.
        for i, (drive, positions) in enumerate(practice[side]):
            command = polarity*drive
            expose(b, i, positions, previous, command)
            previous = command
    b.wake_at(0.)
    return b


def familiar(base, picture):
    """Passive exposure, with no actuator, efference, named view or position."""
    b = deepcopy(base)
    b.retina(picture, 0., STILL_S)
    b.live_to(STILL_S)
    b.wake_at(0., slept=SLEEP_S)
    assert b.expectation() is None and b._front is None and not b.H.any() and not b._motor_wave.any()
    return b


def branch(trained, cut):
    b = deepcopy(trained)
    if cut == "open":
        # Intervene only at the connection from residual to winding.
        incident = b._motor_incident
        b._motor_incident = lambda rest, elastic: incident(None, elastic)
    elif cut == "no_imprint":
        # Erase only the saved optical trace. The material can deform again.
        b._imprint = None
    elif cut != "intact":
        raise ValueError(cut)
    return b


def probe(trained, head, polarity, cut, steps):
    b = branch(trained, cut)
    head.reset()
    previous = command = 0.
    winding = b._motor_coupling.winding[0]
    rows = []
    for i in range(steps):
        positions = head.step(polarity*command)
        if i == 0 and np.any(positions):
            raise ValueError("Head must start at rest at zero")
        new = expose(b, i, positions, previous, command)
        rest = b.expectation()
        # Non-advancing probes. The first reads the reciprocal MM before load.
        # The second measures the incremental current at this same frozen front.
        recall = b._motor_recall(rest)
        delta = b.motor_current(rest) - b.motor_current(None)
        rows.append(dict(t=(i+1)*DT, pan=float(positions[-1]), command=command, next=new,
                         force=float(head.force.mean()), R=float(rest.norm()*b.x_min),
                         diffracted=float(b._front.diffracted.norm()*b.x_min),
                         mm_projection=float(torch.vdot(winding, recall).real),
                         current_projection=float(torch.vdot(winding, delta).real)))
        previous, command = command, new
    return rows


def summarize(trials):
    ref = np.array([r["reference"] for r in trials])
    direction = np.sign(ref) * [r["polarity"] for r in trials]
    summary = {}
    for cut in CUTS:
        rows = [r["measurements"][cut] for r in trials]
        pan = np.array([m[-1]["pan"] for m in rows])
        gain = abs(ref) - abs(ref - pan)
        initial = direction * [m[0]["next"] for m in rows]
        projection = direction * [m[0]["current_projection"] for m in rows]
        summary[cut] = dict(n=len(rows), closer=int(sum(gain > 0)),
                            gain_degrees=float(np.degrees(RAD_PER_PAN * gain.mean())),
                            mean_fraction=float((gain/abs(ref)).mean()),
                            first_toward=int(sum(initial > 0)), first_signed=float(initial.mean()),
                            projection_toward=int(sum(projection > 0)),
                            first_projection=float(projection.mean()))
    return summary


def run(args, head):
    practice, poses = record(head, args.pose_effort)
    hashes = {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
              for m in (core, field, timewaves)}
    result = dict(source_sha256=hashes, units=512, bonds=16, dt=DT, rad_per_pan=RAD_PER_PAN,
                  still_s=STILL_S, sleep_s=SLEEP_S, pose_effort=args.pose_effort, poses=poses,
                  practice_frames=sum(map(len, practice.values())) * args.repeats,
                  repeats=args.repeats, steps=args.steps, trials=[])
    for seed in range(args.first, args.first + args.seeds):
        base = calibrate(seed, practice, args.repeats, args.polarity)
        for side in SIDES:
            trained = familiar(base, grating(poses[side]))
            rows = {cut: probe(trained, head, args.polarity, cut, args.steps) for cut in CUTS}
            result["trials"].append(dict(seed=seed, polarity=args.polarity, reference=poses[side],
                                         measurements=rows))
        result["summary"] = summarize(result["trials"])
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
        print(seed, result["summary"], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--polarity", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--pose-effort", type=float, default=.4)
    args = parser.parse_args()
    if args.first < 0 or min(args.seeds, args.repeats) < 1 or args.steps < 2 or not 0 < args.pose_effort <= 1:
        parser.error("Use non-negative first seed, positive counts, >= 2 intervals and effort in (0, 1]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with Head() as head:
        run(args, head)
