"""Measure four predictions before the same held-out sensor change.

python -m scripts.wave_probe OUT --train 12 --test 6 --hold 3 --pause 4
python -m scripts.wave_probe ANOTHER_OUT --replay OUT/frames.npz

Recording is an external motor rig. Only the captured sensor packets and
actual drive histories reach RoomBody. No scores or schedule enter the field.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from typing import NamedTuple
from unittest.mock import patch

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from scripts.world_recovery import familiarise
from world.room_link import DUAL_PORTS, DUAL_SENSES, SUBSTEPS, DriveHistory, Observation, Room


class Packet(NamedTuple):
    senses: Observation
    history: DriveHistory


def pulses(pairs, hold, pause, seed):
    """Separate each sign by a release edge and at least one truly idle frame."""
    if pairs < 1 or hold < 1 or pause < 2:
        raise ValueError("Need positive pair and hold counts and pause >= 2")
    x = np.random.default_rng(seed).uniform(-.65, .65, (pairs, len(DUAL_PORTS)))
    out = np.zeros((pairs, 2, hold + pause, len(DUAL_PORTS)))
    out[:, 0, :hold] = x[:, None]
    out[:, 1, :hold] = -x[:, None]
    return out.reshape(-1, len(DUAL_PORTS))


def capture(path, train, test, hold, pause, seed):
    # One common neutral reference. Training and test directions are independent.
    prefix = pulses(train, hold, pause, seed)
    suffix = pulses(test, hold, pause, seed+1)
    frames = []
    with Room("park", dual=True, effort=True, muscles=True, continuous=False) as room:
        for row in [np.zeros(len(DUAL_PORTS)), *prefix, *suffix]:
            f = room.drive(dict(zip(DUAL_PORTS, row.tolist(), strict=True)))
            h = f.history
            if (h.previous_ticks or h.ticks != SUBSTEPS or h.force is None
                    or not np.allclose(h.drive, row, atol=1.e-7, rtol=0)):
                raise RuntimeError("Incomplete or mistimed drive")
            frames.append(Packet(f.senses, h))
    save(path, frames, dict(train=train, test=test, hold=hold, pause=pause, seed=seed,
                            split=len(prefix)+1))


def save(path, frames, meta):
    arrays = {key: np.stack([getattr(f.senses, key) for f in frames]) for key in ("left", "right", "pcm")}
    arrays["encoders"] = np.array([[f.senses.body[k] for k in DUAL_SENSES] for f in frames])
    for key in ("drive", "body", "loads", "force", "power"):
        arrays[key] = np.stack([getattr(f.history, key) for f in frames])
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = [data[key] for key in ("left", "right", "encoders", "pcm", "drive", "body",
                                        "loads", "force", "power")]
    frames = []
    for left, right, encoders, pcm, drive, body, loads, force, power in zip(*arrays, strict=True):
        obs = Observation(left, right, dict(zip(DUAL_SENSES, encoders.tolist(), strict=True)), pcm)
        frames.append(Packet(obs, DriveHistory(drive, body, 0, loads, force, power)))
    return meta, frames


def energies(observed, prediction):
    """Real inner product of complex waves, retaining both quadratures."""
    x = np.asarray(observed, dtype=np.complex128)
    y = np.asarray(prediction, dtype=np.complex128)
    return [float(np.vdot(a, b).real) for a, b in ((x, x), (y, y), (x, y), (x-y, x-y))]


def summary(samples):
    x2, y2, xy, err = np.asarray(samples, dtype=float).T
    x, y, dot = float(x2.sum()), float(y2.sum()), float(xy.sum())
    valid = (x2 > 0) & (y2 > 0)
    return dict(n=len(samples), observed_energy=x, prediction_energy=y, error_energy=float(err.sum()),
                skill=1.-float(err.sum())/x if x else None,
                projection=dot/x if x else None, cosine=dot/(x*y)**.5 if x and y else None,
                positive=int((xy > 0).sum()), negative=int((xy < 0).sum()),
                nonzero=int(valid.sum()), positive_fraction=float((xy[valid] > 0).mean()) if valid.any() else None)


def measure(body, frames):
    """Use the live forecast once. Only the two counterfactuals read extra waves."""
    bc = body.rt.substrate.belief_core
    if bc.MM is None or body.last_drive is None or body.last_drive.any():
        raise ValueError("Expected a trained MM and a neutral last practice frame")
    frozen = bc._MM_tot.clone()
    age, open_motion = bc._age, bc.open_motion
    pending = {}

    def age_other_layers(dt):
        # Passive ageing also changes MM. Keep its ladder out of that update.
        with patch.object(bc, "MM", None):
            age(dt)

    def observe(motor, start, end, *, previous_light=None):
        if pending:
            raise RuntimeError("More than one prediction in an exposure")
        with patch.object(bc, "_outward", None):
            pending["no_history"] = bc.motion_forecast(motor, start, end, previous_light=previous_light)[0]
        pending["bare"] = bc._bond_read_back(frozen, motor) if motor is not None else bc.H.new_zeros(bc.n)
        pending["zero"] = bc.H.new_zeros(bc.n)
        pending["silent"] = motor is None
        open_motion(motor, start, end, previous_light=previous_light)

    rows = []
    off = 0
    # No wave still travelling from the training sequence enters the test.
    bc.release_motion()
    with patch.object(bc, "motor_return", lambda *args: None), patch.object(bc, "_age", age_other_layers), \
            patch.object(bc, "open_motion", observe):
        for i, frame in enumerate(frames):
            h = frame.history
            if h.ticks != SUBSTEPS or h.previous_ticks or not np.all(h.drive == h.drive[0]):
                raise ValueError("Each exposure must contain a single confirmed command")
            previous = body.last_drive
            command = h.drive[0]
            if command.any():
                phase = "hold" if np.array_equal(command, previous) else "onset"
                off = 0
            else:
                phase = "release" if previous.any() else "idle"
                off += 1
            body.respond(frame.senses, h)
            sample = body.motion_sample
            if sample is None or pending.pop("silent") != (phase == "idle"):
                raise RuntimeError("Motion edge did not match the command interval")
            pending["full"] = sample.expected
            observed = sample.observed.cpu().numpy()
            scores = {key: energies(observed, value.cpu().numpy()) for key, value in pending.items()}
            rows.append(dict(frame=i, phase=phase, off_frame=off, scores=scores))
            pending.clear()
    if not frozen.equal(bc._MM_tot):
        raise RuntimeError("MM changed during held-out replay")
    if not rows:
        raise ValueError("No held-out measurements")
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["phase"], []).append(row)
        if row["phase"] == "idle":
            groups.setdefault(f"idle_{row['off_frame']-1}", []).append(row)
    scores = {phase: {name: summary([r["scores"][name] for r in group])
                      for name in ("full", "no_history", "bare", "zero")} for phase, group in groups.items()}
    return dict(mm_frozen=True, metrics=scores, columns=["observed", "predicted", "dot", "squared_error"], rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--train", type=int, default=12, help="Number of signed pairs")
    parser.add_argument("--test", type=int, default=6, help="Held-out signed pairs")
    parser.add_argument("--hold", type=int, default=3)
    parser.add_argument("--pause", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    path = a.replay or a.out / "frames.npz"
    if not a.replay:
        capture(path, a.train, a.test, a.hold, a.pause, a.seed)
    meta, frames = load(path)
    print("Recorded frames", len(frames), "practice", meta["split"], flush=True)
    body, prefix, _ = familiarise(frames[:meta["split"]], meta["seed"])
    report = measure(body, frames[meta["split"]:])
    report.update(options=meta, practice_digest=prefix, recording_sha256=sha256(path.read_bytes()).hexdigest())
    (a.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for phase, group in report["metrics"].items():
        print(phase, group["full"]["n"], {key: score["skill"] for key, score in group.items()})


if __name__ == "__main__":
    main()
