"""A learned cue and a freely moving joint. The examiner owns the coordinate.

Run python -m scripts.expectation_action scratchpad/axis.json. One Godot pan
joint, one encoder pair, the two acoustic channels and an unchanging optical
input. No visual recognition, position error or controller in the learner.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from memory.core import GRAIN_S, grain_of, grain_weights
from memory.crystal import SKIN
from memory.field import BeliefCore
from scripts.ear_eye import sound, SoundStream
from world.room import RoomBody, couple_drive, emission
from world.room_link import DT, SUBSTEPS, SENSES
from scripts.pan_fixture import Head


PORTS = ["room.pan"]
SIDES = (-1, 1)
FIXED_LIGHT = np.array([.1, 0.])  # same optical current, regardless of sound or movement


def pose_sensor(b):
    # Connect only a single pair from the stock body with its stock power.
    shell = SimpleNamespace(senses=("pan",), phases=RoomBody.receptor_phases(b, dual=True),
                            strength=np.sqrt(b.n / len(SENSES)))
    return {s: next(RoomBody.feel(shell, {"pan": s})) for s in SIDES}


def acoustic(b, side):
    currents = []
    waves, _ = SoundStream(b).listen(sound(550, side), window=(0., .3), currents=currents)
    return [(x, a, j) for (x, a), j in zip(waves, currents, strict=True)]


def expose(b, t, positions, sensors, audio=None, stroke=None, *, light=True, connected=True):
    """One sensor interval. All six physical samples precede the next command."""
    if light:
        b.retina(FIXED_LIGHT, t, t+DT)
    for k, weights in grain_weights(t, t+DT, SUBSTEPS):
        for sign, (key, phase, strength) in sensors.items():
            level = weights @ np.maximum(0., sign*positions)
            if level > 0:
                b.feel(key, phase, k*GRAIN_S, (k+1)*GRAIN_S, strength*level)
    if stroke is not None:
        hold, change = emission(b, np.array(stroke[:1]), np.array(stroke[1:]))
        m = b.motor_source(PORTS, hold, change=change) if hold.any() or change.any() else None
        b.open_motion(m, t, t+DT)
    with b.motor_interval(t, t+DT) if connected else nullcontext():
        for k in range(grain_of(t), grain_of(t+DT)):
            if audio:
                z, a, j = audio.pop(0)
                b.incident(z, a, fresh=j)
            b.live_to((k+1)*GRAIN_S)
    if stroke is not None:
        b.settle_motion(m, DT)
    return b.motor_flow(PORTS)[0]


def calibrate(head, repeats, pose_effort):
    # This recording is shared by every crystal. It contains actual sensor
    # measurements, never the inverse law of the actuator.
    head.reset()
    cycle = [.4]*8 + [0.]*4 + [-.4]*8 + [0.]*4
    practice = [(u, head.step(u)) for u in [0.]*3 + cycle*repeats]
    positions = {}
    for sign in SIDES:
        head.reset()
        positions[sign] = [head.step(sign*pose_effort) for _ in range(15)][-3:]
    return practice, positions


def train(seed, practice, polarity):
    b = BeliefCore(512, k_bonds=16, seed=seed)
    couple_drive(b, PORTS)
    sensors = pose_sensor(b)
    previous = 0.
    for i, (drive, sample) in enumerate(practice):
        command = polarity*drive
        expose(b, i*DT, sample, sensors, stroke=(previous, command) if i else None)
        previous = command
    b.wake_at(0.)
    return b


def pair(base, poses, mapping):
    b = deepcopy(base)
    sensors = pose_sensor(b)
    for side in (SIDES if b.seed % 2 else SIDES[::-1])*10:
        # Passive observation from rest. No motor lesson, no identity.
        b.wake_at(0.)
        cue = acoustic(b, side)
        for i, q in enumerate(poses[side*mapping]):
            expose(b, i*DT, q, sensors, cue, light=False)
        assert not cue
    b.wake_at(0., slept=7200.)
    assert b.expectation() is None and not b.H.any() and not b._motor_wave.any()
    return b


def probe(trained, head, side, polarity, cut, steps, detached):
    b = deepcopy(trained)
    head.reset()
    sensors = pose_sensor(b)
    probes = torch.stack([b.medium.wire(b._z(phase), SKIN) for _, phase, _ in sensors.values()])
    if cut == "open":
        # Branch *before* the cue, leaving MM, H, the confirmation load and
        # every sensory input connected. Only R cannot push the winding.
        incident = b._motor_incident
        b._motor_incident = lambda rest, elastic: incident(None, elastic)
    if cut == "untrained":
        b.MM = b._MM_tot = None  # free to relearn during the probe
    cue = acoustic(b, side)
    u = prev = 0.
    rows = []
    start = 0
    if detached:
        # No mechanical momentum or winding current from the 300 ms cue.
        # Both branches can still get a transient from H at reconnection.
        start = 6
        for i in range(start):
            expose(b, i*DT, head.step(0.), sensors, cue, connected=False)
        assert not cue and not b._motor_wave.any() and b._inward is None
    for i in range(steps):
        pos = head.step(polarity*u, transmission=0. if cut == "blocked" else 1.)
        new = expose(b, (start+i)*DT, pos, sensors, cue, (prev,u) if i else None)
        r = b.expectation()
        projections = (probes.conj() @ r).real / b.n
        rows.append(dict(t=(i+1)*DT, pan=float(pos[-1]), command=u, next=new,
                         field_power=float(b.H.norm().square()/b.n),
                         R=float(r.norm()*b.x_min), negative=float(projections[0]),
                         positive=float(projections[1]), force=float(head.force.mean())))
        prev, u = u, new
    assert not cue
    return rows


def run(args, head):
    practice, poses = calibrate(head, args.repeats, args.pose_effort)
    result = dict(units=512, bonds=16, sleep_s=7200., practice=len(practice), repeats=args.repeats,
                  pose_effort=args.pose_effort, disconnected_s=6*DT if args.detached else 0.,
                  posed={s: float(poses[s][-1][-1]) for s in SIDES}, trials=[])
    for seed in range(args.first, args.first+args.seeds):
        base = train(seed, practice, args.polarity)
        for mapping in (1,-1):
            trained = pair(base, poses, mapping)
            for side in SIDES:
                cuts = ("intact","open","blocked","untrained") if not args.short else ("intact","open")
                readings = {cut: probe(trained, head, side, args.polarity, cut, args.steps, args.detached)
                            for cut in cuts}
                result["trials"].append(dict(seed=seed, mapping=mapping, cue=side, polarity=args.polarity,
                    reference=result["posed"][side*mapping], measurements=readings))
        samples = result["trials"]
        summary = {}
        for cut in cuts:
            q = np.array([row["measurements"][cut][-1]["pan"] for row in samples])
            ref = np.array([row["reference"] for row in samples])
            delta = np.abs(ref) - np.abs(q-ref)
            summary[cut] = dict(n=len(samples), closer=int(sum(delta>0)), mean_gain=float(delta.mean()),
                                mean_abs_pan=float(abs(q).mean()), mean_fraction=float(np.mean(delta/abs(ref))))
        result["summary"] = summary
        args.out.write_text(json.dumps(result,indent=1,allow_nan=False),encoding="utf-8")
        print(seed, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--first", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--pose-effort", type=float, default=.4,
                        help="Excitation for recording the passive pose only. Practice is unchanged.")
    parser.add_argument("--polarity", type=int, choices=(-1,1), default=1)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--detached", action="store_true", help="Connect the winding 300 ms after cue offset")
    args = parser.parse_args()
    if args.seeds < 1 or args.repeats < 1 or args.steps < 3 or args.first < 0:
        parser.error("Use positive seed and practice counts, non-negative first seed and at least three intervals")
    if not 0. < args.pose_effort <= 1.:
        parser.error("Pose excitation must be in (0, 1]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with Head() as head:
        run(args, head)
