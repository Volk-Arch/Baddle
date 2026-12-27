"""One learned expectation, two physical readouts. No student checkpoint.

The fixture pairs an arbitrary contact with the foveated texture that a
stroke reveals. At test time both textures are visible. Exchange their
positions and, separately, reverse which stroke caused which observation.
Only the examiner knows the permutation. Each comparison starts at rest.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
import sys
from threading import RLock
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory.field import BeliefCore, GRAIN_S, THING
from memory.things import ThingFloor
from scripts.vision_probe import expose
from vision.colliculus import Gaze
from vision.look import Vision
from world.room_link import DT, SHAPE


def stimulus(*patches):
    frame = np.full(SHAPE, 128, np.uint8)
    y, x = np.indices((48, 48))
    for offset, orientation in patches:
        i, j = SHAPE[0]//2, SHAPE[1]//2 + offset
        grid = (x, y)[orientation]
        frame[i-24:i+24, j-24:j+24] = np.where(grid % 8 < 4, 224, 32)[..., None]
    # The first frame after a camera change has no accumulated texture.
    vision = Vision()
    for _ in range(4):
        m = expose(vision, frame)
    return m


def scenes():
    fovea = [stimulus((0, i))["view"] for i in (0, 1)]
    if not all(np.ptp(v) for v in fovea) or np.allclose(*fovea):
        raise ValueError("The two foveated textures must be visible and distinct")
    pairs = [stimulus((-48, i), (48, 1-i)) for i in (0, 1)]
    return fovea, pairs


def gaze(floor, m):
    eye = Gaze()
    eye.eye = (0., 0.)
    own = dict(turn=(0., 0.), ahead=0., neck=None, step_s=DT)
    eye.next(m, None, floor.template if floor.minded() else None, None, None, None, None, own, DT)
    return float(np.degrees(eye.now(own["turn"], False, DT)[0][0]))


def trial(seed, polarity, fovea, pairs, *, full=False):
    bc = BeliefCore(seed=seed) if full else BeliefCore(n_units=512, k_bonds=16, seed=seed)
    floor = ThingFloor(SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _core=RLock()))
    port = ["room.slide"]
    contacts = np.random.default_rng(seed).uniform(0, 2*np.pi, (2, bc.n))
    phases = bc.project_rows(floor.cortex.codes(fovea)).cpu().numpy()
    outcomes = []
    for i in range(2):
        bc.wake_at(0.)
        bc.input(THING, phases[i], 0., GRAIN_S)
        bc.live_to(GRAIN_S)
        outcomes.append(bc.sensory_front().clone())

    def feel(i, span):
        t = bc.lived_to
        bc.feel(str(i), contacts[i], t, t+span, np.sqrt(bc.n))

    for i in (0, 1, 1, 0):
        bc.wake_at(0.)
        bc.input(THING, phases[i], 0., .6)
        feel(i, .6)
        bc.live_to(.6)
    for _ in range(32):
        for sign, observed in zip((polarity, -polarity), outcomes):
            m, prediction = bc.motor_echo(port, [sign])
            bc.motor_return(m, observed - prediction, DT)

    records = []
    for i in range(2):
        bc.wake_at(0.)
        feel(i, .3)
        bc.live_to(.3 + GRAIN_S)
        # Withdrawing the residual alone leaves the existing shunt on H
        # intact. Complete confirmation also shunts H in the new direction.
        quiet = copy(bc)
        quiet._pending = quiet._absorbed
        quiet._motor_wave = 0.
        without = quiet.motor_flow(port, DT)[0]
        absorbed = bc._absorbed
        for closed in (False, True):
            bc._absorbed = bc._pending if closed else absorbed
            bc._motor_wave = 0.
            drive = bc.motor_flow(port, DT)[0]
            for swap, pair in enumerate(pairs):
                records.append(dict(seed=seed, polarity=polarity, cue=i, swap=swap, closed=closed,
                                    eye_deg=gaze(floor, pair), drive=drive, without_rest=without))
        bc._absorbed = absorbed
    return records


def summarize(rows):
    def signed(closed, key="drive"):
        group = [r for r in rows if r["closed"] == closed]
        eye = np.array([r["eye_deg"] * (1 if r["cue"] != r["swap"] else -1) for r in group])
        arm = np.array([r[key] * (1 - 2*r["cue"]) * r["polarity"] for r in group])
        return eye, arm

    def scores(eye, arm):
        return dict(trials=len(eye), gaze=int((eye > 0).sum()), motor=int((arm > 0).sum()),
                    both=int(((eye > 0) & (arm > 0)).sum()), median_eye_deg=float(np.median(eye)),
                    median_drive=float(np.median(arm)))

    # The two readouts do not change each other's state in this exposure.
    # Pair them also with just one readout shunted. Keep zero movements.
    eye, arm = signed(False)
    plain_eye, plain_arm = signed(True)
    _, without = signed(False, "without_rest")
    return dict(intact=scores(eye, arm), cancelled=scores(plain_eye, plain_arm),
                residual_drive=float(np.median(arm - without)),
                shunt_drive=float(np.median(without - plain_arm)),
                gaze_only=scores(eye, plain_arm), motor_only=scores(plain_eye, arm),
                paired_change=scores(eye - plain_eye, arm - plain_arm))


def experiment(count, *, full=False):
    images = scenes()
    rows = [r for k in range(count) for p in (1, -1) for r in trial(k, p, *images, full=full)]
    return dict(summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--full", action="store_true", help="Use the room's full crystal geometry")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Expected at least one seed")
    result = experiment(args.seeds, full=args.full)
    print(json.dumps(result if args.details else result["summary"], allow_nan=False, indent=2))
