"""Can the same learned optical change be read away from fixation?

python -m scripts.infant_transfer scratchpad/transfer.json

Two actuator wires move a patch of light on an external display. The
animal's own joints stay still. The operator alone knows the wiring.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from house.runtime import Runtime
from scripts.checks import NOON_S, pin
from scripts.guided_motion import freeze
from scripts.vision_probe import image
from vision.eye import EYE_REST_DEG
from vision.look import Vision
from world.room import RoomBody
from world.room_link import DT, DUAL_PORTS, SHAPE, SUBSTEPS, DriveHistory, Observation


WIRES = (DUAL_PORTS.index("slide"), DUAL_PORTS.index("lift"))
TRIALS = [(axis, sign) for axis in (0, 1) for sign in (-1, 1)]
FOCAL = SHAPE[1] / 2
REST = -float(np.radians(EYE_REST_DEG))


def display(texture, x, dx=0, dy=0):
    return image((x + dx, round(FOCAL * np.tan(REST)) + dy), seed=texture)


def teach(body, wiring, seed, free):
    """Three balanced sweeps. Motor copies come only from actual DriveHistory."""
    rng = np.random.default_rng(seed)
    rest = display(seed, 0)
    pcm = np.zeros(round(22050 * DT), np.float32)
    gaze = []

    def frame(rgb, port=None, sign=0):
        drive = np.zeros((SUBSTEPS, len(body.ports)))
        if port is not None:
            drive[:, port] = .65 * sign
        history = DriveHistory(drive, np.zeros((SUBSTEPS, len(body.senses))), 0)
        body.respond(Observation(rgb, rgb, {}, pcm), history)
        gaze.append(list(body.rt.gaze.eye))

    # Only the optical fixation is held in the control. Both conditions use
    # the same exposed images, clocks, motor circuit and ordinary learning.
    with nullcontext() if free else patch.object(body.rt.gaze, "next", return_value=None):
        frame(rest)
        for _ in range(3):
            for j in rng.permutation(len(TRIALS)):
                axis, sign = TRIALS[j]
                step = [0, 0]
                step[axis] = sign * 6
                frame(rest)
                frame(display(seed, 0, *step), WIRES[wiring[axis]], sign)
                frame(rest)
    return gaze


def samples(eye, texture, x, gaze_x):
    """Four unseen shifts on exactly the same display at two fixations."""
    still = display(texture, x)
    own = dict(turn=(0., 0.), ahead=0., neck=None, step_s=DT)
    law = dict(fov_deg=90., toe=0., exposure_s=DT)
    for axis, sign in TRIALS:
        shift = [0, 0]
        shift[axis] = sign * 6
        eye.interrupt()
        for frame in (still, still, display(texture, x, *shift)):
            view = eye.see(frame, frame, (gaze_x, REST), (0., 0.), False, own, law)
        yield view["current_change"], view["contrast_change"]


def watch(body, seed, wiring, textures, wake):
    """Observe the same exposure at the eye, sensory front and motor terminals.

    The display ignores the setpoints. The first changed image reaches
    settle_motion at the END of the interval, so the response to that
    comparison is measured over the next two intervals (no lag search).
    """
    bc = body.rt.substrate.belief_core
    history = DriveHistory(np.zeros((SUBSTEPS, len(body.ports))),
                           np.zeros((SUBSTEPS, len(body.senses))), 0)
    pcm = np.zeros(round(22050 * DT), np.float32)

    def show(rgb):
        action, _ = body.respond(Observation(rgb, rgb, {}, pcm), history)
        return [action[key] for key in body.ports]

    def read(wave):
        return ((wake.conj() @ wave.cpu().numpy()).real / wave.numel()).tolist()

    def incident():
        # Matched, instantaneous intervention. Same field, MM, previous
        # reflections and expectation. Neither read advances the winding.
        rest = bc.expectation()
        measured = bc.motor_current(rest)
        quiet = copy(bc)
        quiet._motion_current = None
        difference = measured - quiet.motor_current(rest)
        return (bc.motor_output(body.channels, difference).tolist(),
                bc.motor_output(body.channels, measured).tolist())

    rng = np.random.default_rng(seed + 1)
    rows = []
    for texture in range(seed + 1, seed + 1 + textures):
        rest = display(texture, 0)
        for j in rng.permutation(len(TRIALS)):
            axis, sign = TRIALS[j]
            step = [0, 0]
            step[axis] = sign * 6
            moved = display(texture, 0, *step)
            before = [show(rest) for _ in range(3)]
            onset = show(moved)
            sample = body.motion_sample
            if sample is None or sample.optical is None:
                raise RuntimeError("Missing comparison at the onset of a visual shift")
            gaze = list(body.rt.gaze.eye)
            light, senses = read(sample.optical), read(sample.observed)
            contribution, incoming = incident()
            response = [show(moved) for _ in range(2)]
            avg = np.mean(response, axis=0)
            rows.append(dict(texture=texture, axis=axis, sign=sign, wire=WIRES[wiring[axis]],
                             before=before, onset=onset, gaze=gaze, response=response, group="centre",
                             currents=dict(light=light, senses=senses, contribution=contribution,
                                           incoming=incoming, first=response[0],
                                           rise=np.subtract(response[0], onset).tolist(),
                                           fall=np.subtract(response[1], response[0]).tolist(),
                                           raw=avg.tolist(),
                                           delta=(avg - onset).tolist())))
    return dict(rows=rows, scores=summarize(rows, stages=rows[0]["currents"])["centre"])


def transfer(seed, *, free, wiring=(0, 1), textures=3, commands=False):
    rt = Runtime(auto_load=False)
    rt.night.entrain(NOON_S)
    body = RoomBody(rt, dual=True)
    bc = rt.substrate.belief_core
    cold = freeze(bc, body.channels)
    teaching_gaze = teach(body, wiring, seed, free)
    trained = freeze(bc, body.channels)
    rt.sleep(7200.)
    wake = freeze(bc, body.channels)
    # Query three frozen snapshots with the same new exposures. The display
    # never sends the shift, its sign or a reference motor command at test.
    snapshots = dict(cold=cold, trained=trained, wake=wake)
    rows = []
    eye = Vision()
    for x in (0, -72, 72):
        for gaze in ([0.] if not x else [0., float(np.arctan(x / FOCAL))]):
            group = "centre" if x == 0 else "fixated" if gaze else "periphery"
            for texture in range(seed + 1, seed + 1 + textures):
                for (axis, sign), pair in zip(TRIALS, samples(eye, texture, x, gaze), strict=True):
                    wave = sum(bc.optical_changes(*pair), bc.H.new_zeros(bc.n)).cpu().numpy()
                    currents = {key: ((basis.conj() @ wave).real / bc.n).tolist()
                                for key, basis in snapshots.items()}
                    rows.append(dict(group=group, x=x, gaze=gaze, texture=texture,
                                     axis=axis, wire=WIRES[wiring[axis]], sign=sign, currents=currents))
    report = dict(seed=seed, free=free, ports=body.ports, wiring=wiring, teaching_gaze=teaching_gaze,
                  rows=rows, scores=summarize(rows), paired=summarize(rows, WIRES))
    if commands:
        # A delayed efferent wave could still teach even with a zero opening.
        with patch.object(bc, "motor_return", side_effect=AssertionError("Motor write in passive test")):
            report["commands"] = watch(body, seed, wiring, textures, wake)
    return report


def summarize(rows, ports=range(len(DUAL_PORTS)), *, stages=("cold", "trained", "wake")):
    """A tie or silence cannot identify a wire. By default every port competes."""
    def correct(row, stage):
        signal = row["currents"][stage]
        wire = row["wire"]
        return int(row["sign"] * signal[wire] > max(abs(signal[i]) for i in ports if i != wire))

    result = {}
    for name in dict.fromkeys(row["group"] for row in rows):
        subset = [r for r in rows if r["group"] == name]
        result[name] = dict(tested=len(subset), **{
            stage: sum(correct(row, stage) for row in subset) for stage in stages})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--free", action="store_true", help="Allow eye movements during teaching")
    parser.add_argument("--swap", action="store_true", help="Exchange the wires before training")
    parser.add_argument("--commands", action="store_true", help="Also measure passive motor output after sleep")
    args = parser.parse_args()
    pin(args.seed)
    report = transfer(args.seed, free=args.free, wiring=(1, 0) if args.swap else (0, 1),
                      commands=args.commands)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report["scores"])
    if args.commands:
        print("motor output", report["commands"]["scores"])
