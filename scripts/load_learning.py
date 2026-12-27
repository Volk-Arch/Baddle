"""Offline comparison of MM predictions from two recorded first pulses.

python scripts/load_learning.py data/sync-review/load-after/second --output data/sync-review/load-learn

Each trial starts at rest. Only the measured copy and the 30 measured reaction
channels are replayed. Other afferents remain silent. Training repeats the same
six ticks, so the same-amplitude check measures recall. An optional second pair
of recordings tests a new amplitude with the original MM left untouched.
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
    if "--full" not in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["BADDLE_AUTO_LOAD"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from body.self_motion import Body
from body.vestibular import Vestibular
from memory.field import BeliefCore, GRAIN_S, K_BONDS, N_UNITS, grain_of
from world.room import RoomBody, emission, sampled_emission
from world.room_link import DT, DUAL_PORTS, DUAL_SENSES, LOAD_SENSES, SUBSTEPS, DriveHistory


CASES = ("single", "free")
SEEDS = (41, 42, 43)


def recordings(folder):
    """Read measurements only. The fixture name and absolute pose never enter the field."""
    histories, files = {}, {}
    for case in CASES:
        path = folder / (case + ".json")
        raw = path.read_bytes()
        trace = json.loads(raw)
        files[case] = dict(path=str(path), sha256=sha256(raw).hexdigest())
        copy = np.array([trace["copy"][p][:SUBSTEPS] for p in DUAL_PORTS]).T
        reactions = np.array([trace["loads"][s][:SUBSTEPS] for s in LOAD_SENSES]).T
        histories[case] = DriveHistory(copy, np.zeros((SUBSTEPS, len(DUAL_SENSES))), 0, reactions)
    a, b = histories.values()
    if not np.array_equal(a.drive, b.drive):
        raise ValueError("The two recordings must contain the same measured initial current")
    return histories, dict(files=files, copy=dict(zip(DUAL_PORTS, a.drive[0].tolist(), strict=True)),
                           difference_by_tick=np.linalg.norm(a.loads - b.loads, axis=1).tolist())


def pulse(bc, history, *, learn):
    # A new presentation begins at zero background. Wake clears transient
    # fronts and preserves the synapses. No reverse command is invented.
    bc.wake_at(0.)
    rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _clock=0.,
                         body=Body(), vestibular=Vestibular(bc.seed, bc.n))
    body = RoomBody(rt, dual=True, effort=True)
    _, opening, _ = sampled_emission(history, rt._clock)
    stroke, change = emission(bc, np.zeros_like(opening), opening)
    motor, prediction = bc.motor_echo(body.channels, stroke, change=change)
    bc.expect_motion(prediction)
    body._sense(history.body, DT / SUBSTEPS, loads=history.loads)
    bc.live_to(DT)
    # settle_motion reads the physical front in the same basis as MM.
    # With no motor argument the readout cannot write an MM bond.
    return bc.settle_motion(motor if learn else None, DT)


def score(sample):
    obs, prior = sample.observed, sample.expected
    a, p, e = (float(x.norm()) for x in (obs, prior, sample.error))
    return dict(observed=a, expected=p, error=e, relative_error=e / a if a else None,
                cosine=float((prior.conj() @ obs).real) / (p * a) if p and a else None)


def compare(training, datasets, repeats, seed, *, units, bonds):
    runs = {}
    for case, history in training.items():
        bc = BeliefCore(n_units=units, seed=seed, k_bonds=bonds)
        curve = [score(pulse(bc, history, learn=True)) for _ in range(repeats)]
        weights = bc.MM.clone()
        tests = {}
        for label, pair in datasets.items():
            readings = {name: pulse(bc, probe, learn=False) for name, probe in pair.items()}
            a, b = readings.values()
            if not a.expected.equal(b.expected):
                raise RuntimeError("Predictions differed before receiving the two loads")
            tests[label] = {name: score(sample) for name, sample in readings.items()}
        if not bc.MM.equal(weights):
            raise RuntimeError("Evaluation changed MM")
        runs[case] = dict(pre_write=curve, evaluation=tests)
    return runs


def run(folder, transfer=None, repeats=8, *, full=False):
    if repeats < 1:
        raise ValueError("At least one presentation is required")
    training, source = recordings(folder)
    pairs, sources = {"recall": training}, {"recall": source}
    if transfer is not None:
        pairs["transfer"], sources["transfer"] = recordings(transfer)
    units, bonds = (N_UNITS, K_BONDS) if full else (512, 16)
    runs = [compare(training, pairs, repeats, seed, units=units, bonds=bonds) for seed in SEEDS]
    summary = {}
    for label in pairs:
        summary[label] = {}
        for train in CASES:
            cells = {}
            for test in CASES:
                samples = [r[train]["evaluation"][label][test] for r in runs]
                cells[test] = {k: float(np.mean([s[k] for s in samples])) if all(s[k] is not None for s in samples)
                               else None for k in samples[0]}
            summary[label][train] = cells
    return dict(units=units, bonds=bonds, seeds=SEEDS, repeats=repeats, channels=LOAD_SENSES,
                ticks=SUBSTEPS, window_s=DT, last_complete_grain_end_s=grain_of(DT)*GRAIN_S,
                sources=sources, mean_by_train_then_test=summary, runs=runs)


if __name__ == "__main__":
    from scripts.checks import pin

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--full", action="store_true", help="Use the standard lattice and device")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pin(12345)
    result = run(args.folder, args.transfer, args.repeats, full=args.full)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf8")
    print(json.dumps(result["mean_by_train_then_test"], indent=2, allow_nan=False))
