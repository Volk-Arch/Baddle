"""Paired physical interventions outside the living session.

The examiner can move an anonymous joint, exchange its wires and disconnect it.
The crystal sees only the two spindle readings and its own emitted wave.
Only the examiner knows the joint's polarity or the direction of a fixation.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory.field import BeliefCore
from vision.colliculus import Gaze
from vision.eye import EYE_REST_DEG
from world.room import RoomBody
from world.room_link import DT


REST = (0., -float(np.radians(EYE_REST_DEG)))
PORT = ["unassigned"]


def fixation(bc, angle):
    """One stationary distant ray. The real eye moves against head rotation."""
    eye = Gaze()
    eye.held = tuple(angle)
    eye.now((0., 0.), False)
    rt = SimpleNamespace(gaze=eye, _clock=0., substrate=SimpleNamespace(belief_core=bc))
    return RoomBody(rt)


def expose(body):
    rt = body.rt
    bc = rt.substrate.belief_core
    body._sense_eye()
    rt._clock += DT
    bc.live_to(rt._clock)


def move(eye, axis, rotation):
    turn = np.zeros(2)
    turn[axis] = rotation
    eye.now(turn, False, DT, pitch=turn[1])


def joint_trial(seed, axis, wiring, *, repeats=12, n=512):
    """Characterise the sensor change of one joint, then test unseen angles."""
    bc = BeliefCore(n_units=n, k_bonds=16 if n == 512 else 96, seed=seed)
    # The rig supplies both polarities equally. No motor or sensory association
    # is initialised in the crystal. Each observation precedes the bond update.
    for step in range(repeats):
        sign = (-1.)**step
        bc.wake_at(0.)
        angle = np.array(REST)
        angle[axis] += sign * .52
        body = fixation(bc, angle)
        expose(body)
        u = (-1.)**(step // 2)
        motor, prediction = bc.motor_echo(PORT, [u])
        bc.expect_motion(prediction)
        move(body.rt.gaze, axis, wiring * .16 * u)
        expose(body)
        bc.settle_motion(motor, DT)

    rows = []
    for angle in (-.43, -.28, .28, .43):
        bc.wake_at(0.)
        at = np.array(REST)
        at[axis] += angle
        body = fixation(bc, at)
        expose(body)
        eye = body.rt.gaze
        # Read the same inertia, field, synapses and expectation both times.
        # Neither branch writes a new bond. The first difference is the
        # contribution of elastic feedback after the real actuator nonlinearity.
        def command(elastic):
            current = bc.motor_current(bc.expectation(), elastic=elastic)
            w = bc.motor_response(bc._motor_wave, current, DT)
            return float((bc._poles(PORT).conj() @ w).real.tanh().item())

        actual, open_loop = command(True), command(False)

        def energy(u):
            clone = copy(eye)
            clone.velocity = eye.velocity.copy()
            move(clone, axis, wiring * .16 * u)
            return float(np.sum(np.square(np.subtract(clone.eye, REST))))

        rows.append(dict(seed=seed, axis=axis, wiring=wiring, angle=angle,
                         drive=actual, without_recoil=open_loop, blocked=energy(0.),
                         active=energy(actual), control=energy(open_loop),
                         isolated=energy(actual-open_loop), inverted=energy(open_loop-actual)))
    return rows


def summarize(rows):
    return dict(trials=len(rows), active_better_than_blocked=sum(r["active"] < r["blocked"] for r in rows),
                active_better_than_control=sum(r["active"] < r["control"] for r in rows),
                isolated_better_than_blocked=sum(r["isolated"] < r["blocked"] for r in rows),
                inverted_better_than_blocked=sum(r["inverted"] < r["blocked"] for r in rows),
                median_abs_drive_change=float(np.median([abs(r["drive"]-r["without_recoil"]) for r in rows])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    data = [row for seed in range(args.seeds) for axis in (0, 1) for wiring in (-1, 1)
            for row in joint_trial(seed, axis, wiring, n=16384 if args.full else 512)]
    result = dict(summary=summarize(data), rows=data)
    print(result["summary"])
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
