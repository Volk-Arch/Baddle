"""Matched readings of the live crystal. This observer is never imported by Baddle.

Capture once to hold eye movements, sound and skin identical across all tests.
Each column of the complex front is a site of the real crystal. The split into
organs is available only for measurement, never for learning on the joint wave.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from body.vestibular import PLANAR_AXES, Vestibular
from house.runtime import Runtime
from memory.field import BeliefCore
from memory.core import AGE_GRAINS, GRAIN_S, grain_of
from world.room import RoomBody, emission
from world.room_link import DT, PORTS, SENSES, SUBSTEPS, DriveHistory, Observation

CHANNELS = ["room." + key for key in PORTS]
TICK = DT / SUBSTEPS


def capture(record, output):
    if output.exists():
        raise FileExistsError(output)
    with np.load(record, allow_pickle=False) as data:
        drive, body, left, right, pcm = (data[k] for k in ("drive", "body", "left", "right", "pcm"))
    if drive.shape[1:] != (SUBSTEPS, len(PORTS)) or body.shape[1:] != (SUBSTEPS, len(SENSES)):
        raise ValueError("Only fixed-step trials can be replayed here")
    rt = Runtime(auto_load=False)
    animal = RoomBody(rt)
    bc = rt.substrate.belief_core
    # Measure only the last actual grain of each exposure, as in sensory_front().
    original = bc._turn
    meet = bc._together

    def count_contacts(on, body):
        nonlocal n_skin, n_light
        n_skin = sum(a > 1. for a in body.values())
        n_light = sum(k == bc._k for _, k, _, _ in bc._light)
        return meet(on, body)

    def observe(waves, strength, *args):
        nonlocal receptors, sound_level
        original(waves, strength, *args)
        receptors = waves[len(bc._incident):]
        sound_level = sum(a for _, a in waves[:len(bc._incident)])

    receptors, n_skin, n_light = [], 0, 0
    series, motion = [], []
    # Intern repeated physical modes by exact complex samples. No receptor
    # labels or object identities are stored or reconstructed from the sum.
    modes, indices, offsets = {}, [], [0]
    # Decouple the acquisition gaze from the tested anticipation.
    with (patch.object(bc, "_turn", observe),
          patch.object(bc, "_together", count_contacts),
          patch.object(bc, "expect_motion", lambda prediction: None),
          patch.object(bc, "motor_return", lambda *args: None)):
        for i, (v, s, l, r, audio) in enumerate(zip(drive, body, left, right, pcm, strict=True)):
            history = DriveHistory(v, s, 0)
            senses = dict(zip(SENSES, s[-1]))
            for k in ("touch", "bump"):
                senses[k] = float(s[:, SENSES.index(k)].max())
            receptors = []
            sound_level = 0.
            animal.respond(Observation(l, r, senses, audio), history)
            total = bc.sensory_front()
            skin, view, current, sound = (torch.zeros_like(total) for _ in range(4))
            if bc._front is None:
                receptors, sound_level = [], 0.
            modes_now = bc._front[4] if bc._front is not None else []
            for mode in modes_now:
                indices.append(modes.setdefault(mode.cpu().numpy().tobytes(), len(modes)))
            offsets.append(len(indices))
            # Order at the contact is sound, light, body. Both eye and body
            # have variable amplitude, so level cannot identify an organ.
            if sound_level:
                sound = modes_now[0]
            # Read the actual modes. Subtraction of two loud signals can
            # easily dwarf the remaining signal during an acoustic pause.
            physical = modes_now[int(bool(sound_level)):]
            for j, (_, mode) in enumerate(zip(receptors, physical, strict=True)):
                target = skin if j >= len(receptors) - n_skin else view
                target.add_(mode)
                if j < n_light:
                    current.add_(mode)
            torch.testing.assert_close(total, skin + view + sound)
            motion.append(current.cpu().numpy())
            series.append(torch.stack((skin, view, sound)).cpu().numpy())
            if (i + 1) % 50 == 0:
                print("exposures", i + 1, file=sys.stderr, flush=True)
    with output.open("xb") as out:
        table = np.frombuffer(b"".join(modes), np.complex64).reshape(-1, bc.n)
        np.savez(out, drive=drive, waves=np.stack(series), seed=bc.seed, k=bc._lat.k,
                 weighted_modes=table, indices=indices, offsets=offsets, retinal=np.stack(motion))


def score(actual, forecast):
    """Positive skill means less squared error than persistence at the old front."""
    base = float(actual.norm().square())
    error = float((actual - forecast).norm().square())
    return dict(skill=1 - error / base if base else None, mse=error / actual.numel(),
                power=float(forecast.norm().square()) / actual.numel())


def body_meter(bc, skin, predictions):
    """External voltmeter on joint, skin and planar vestibular contacts.

    The axes are fixed at birth, independently of the trial. Use a real inner
    product because receptor levels are real. QR removes axis cross-talk.
    """
    axes = [bc._lat.hop(bc._z(ph)) for ph in RoomBody.receptor_phases(bc).values()]
    vestibular = Vestibular(bc.seed, bc.n)
    axes.extend(bc._lat.hop(bc._z(vestibular.phases[k])) for k in PLANAR_AXES)

    def components(field):
        return torch.cat((field.real, field.imag), dim=-1)

    q, _ = torch.linalg.qr(components(torch.stack(axes)).T)
    actual = components(skin) @ q
    return {key: score(actual, components(p) @ q) for key, p in predictions.items()}


def assay(waves, drive, seed, k, *, skin=None, frozen=None, contacts=None):
    """Hold out the final third. An external checkpoint sees no training data."""
    geometry = dict(n_units=waves.shape[-1], seed=seed, k_bonds=k)
    bc = BeliefCore(**geometry) if frozen is None else frozen
    if (bc.n, bc.seed, bc._lat.k) != (waves.shape[-1], seed, k):
        raise ValueError("Mismatched receptor geometry")
    front = torch.as_tensor(waves, device=bc.H.device)
    samples = len(drive) - 1
    if samples < 6 or len(front) != samples + 1 or drive.shape[1:] != (SUBSTEPS, len(PORTS)):
        raise ValueError("Expected at least seven aligned windows")
    held = len(front) // 3
    split, lag = samples - held, held // 2
    # The opening signal in row i+1 precedes the first mechanical effect.
    events = [emission(bc, drive[i, -1], drive[i+1, 0]) for i in range(samples)]
    observed = front.diff(dim=0)
    result = dict(train=split if frozen is None else 0, held=held, lag=lag)
    predictions = {}
    if frozen is None:
        # bf9707ae used the entire controller history, including later ticks.
        legacy = BeliefCore(**geometry)
        online, previous = [], []
        for i, (stroke, change) in enumerate(events):
            integral = legacy.motor_stroke(drive[i+1], TICK)
            old_m, old_prediction = legacy.motor_echo(CHANNELS, integral)
            if i >= split:
                previous.append(old_prediction)
                continue
            m, prediction = bc.motor_echo(CHANNELS, stroke, change=change)
            online.append(prediction)
            if grain_of((i+1)*DT) // AGE_GRAINS != grain_of((i+2)*DT) // AGE_GRAINS:
                bc._age(AGE_GRAINS * GRAIN_S)
                legacy._age(AGE_GRAINS * GRAIN_S)
            if stroke.any() or change.any():
                bc.motor_return(m, observed[i] - prediction, DT)
            if integral.any():
                legacy.motor_return(old_m, observed[i] - old_prediction, DT)
        result["online"] = score(observed[:split], torch.stack(online))
        predictions["legacy"] = torch.stack(previous)

    def read(i, sign=1, steady=False):
        x, edge = events[i]
        return bc.motor_echo(CHANNELS, sign*x, change=None if steady else sign*edge)[1]

    # No aging, corrections, active attention or motor selection during the test.
    test = range(split, samples)
    predictions["matched"] = torch.stack([read(i) for i in test])
    predictions["shifted"] = torch.stack([read(i - lag) for i in test])
    predictions["no_change_in_drive"] = torch.stack([read(i, steady=True) for i in test])
    predictions["reversed"] = torch.stack([read(i, -1) for i in test])
    # Action-free controls. The single passive retention coefficient is fitted
    # only on the prefix. Neither baseline ever goes back into the crystal.
    prior = front[:split]
    slope = (prior.conj() * observed[:split]).real.sum() / prior.norm().square().clamp_min(1e-20)
    predictions["passive"] = slope * front[split:-1]
    predictions["inertia"] = observed[split-1:-1]
    result["test"] = {key: score(observed[split:], p) for key, p in predictions.items()}
    if skin is not None:
        delta = torch.as_tensor(skin, device=bc.H.device).diff(dim=0)[split:]
        result["body_meter"] = body_meter(bc, delta, predictions)
        if contacts is not None:
            # This uses the incoming wave. Never count this as a forecast.
            table, indices, offsets = contacts
            table = torch.as_tensor(table, device=bc.H.device)

            def modes(i):
                return [table[j] for j in indices[offsets[i]:offsets[i+1]]]

            matched = {key: [] for key in ("matched", "shifted", "reversed")}
            for j, i in enumerate(test):
                receptors = modes(i+1) + [-v for v in modes(i)]
                for key, samples_out in matched.items():
                    samples_out.append(bc._resonance(predictions[key][j], receptors, observed[i]))
            cancelled = {key: torch.stack(rows) for key, rows in matched.items()}
            result["interference"] = {key: score(observed[split:], c) for key, c in cancelled.items()}
            result["interference_body"] = body_meter(bc, delta, cancelled)
    return result


def compare(record, checkpoint=None):
    with np.load(record, allow_pickle=False) as data:
        waves, drive = data["waves"], data["drive"]
        current = data["retinal"] if "retinal" in data else None
        seed, k = int(data["seed"]), int(data["k"])
        contacts = None
        if "weighted_modes" in data:
            contacts = data["weighted_modes"], data["indices"], data["offsets"]
        elif "modes" in data:
            warnings.warn("Old capture lacks contact amplitudes. Repeat --capture for interference scores.")
    if checkpoint is not None:
        rt = Runtime(auto_load=False)
        rt._load_from_file(checkpoint, activate=False)
        return dict(joint=assay(waves.sum(1), drive, seed, k, skin=waves[:, 0],
                                frozen=rt.substrate.belief_core, contacts=contacts))
    # Separate preparations. The organism only ever sees the joint wave.
    fronts = dict(joint=waves.sum(1), skin=waves[:, 0], vision=waves[:, 1], audio=waves[:, 2])
    if current is not None:
        fronts.update(retinal=current, foveal=waves[:, 1] - current)
    return {name: assay(w, drive, seed, k, skin=fronts["skin"] if name == "joint" else None, contacts=contacts)
            for name, w in fronts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--capture", type=Path, help="Freeze the measured fronts in a new npz")
    parser.add_argument("--report", type=Path, help="Save the comparison as a new JSON file")
    parser.add_argument("--checkpoint", type=Path, help="Read a trusted .baddle without further training")
    args = parser.parse_args()
    if args.capture:
        capture(args.record, args.capture)
    if args.report or args.checkpoint or not args.capture:
        result = compare(args.capture or args.record, args.checkpoint)
        if args.report:
            with args.report.open("x", encoding="utf8") as report:
                json.dump(result, report, indent=2, allow_nan=False)
        readings = {name: row["test"] for name, row in result.items()}
        readings["joint on body receptors"] = result["joint"]["body_meter"]
        if "interference" in result["joint"]:
            readings["after interference, full wave"] = result["joint"]["interference"]
            readings["after interference, body receptors"] = result["joint"]["interference_body"]
        for name, scores in readings.items():
            print(name, {key: round(x["skill"], 5) if x["skill"] is not None else None
                         for key, x in scores.items()})
