"""Can one sound recall either of two views, depending only on experience?

python -m scripts.ear_eye scratchpad/association.json
python -m scripts.ear_eye scratchpad/continuous.json --continuous

Only the observer here knows the two possible images. It never sends the
test pictures, the answer, a frequency or an angle to the crystal.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from hearing.stream import SoundStream, SR
from memory.core import GRAIN_S
from memory.crystal import contact_sites
from memory.field import BeliefCore
from scripts.vision_probe import expose, image, Vision


SIDES = (-1, 1)
TONES = (550, 880)
LAG = 7
TRIAL = 10 * GRAIN_S


def eyes():
    pictures = {}
    for side in SIDES:
        rgb = image((side*96, 0))
        pictures[side] = expose(Vision(), rgb, right=rgb)["contrast"]
    return pictures


def sound(hz, side, *, lag=LAG, noise_seed=None):
    """Same spectrum and energy at either ear, just a delay."""
    t = np.arange(round(SR*TRIAL) - lag)/SR
    x = .25 * np.sin(2*np.pi*hz*t) * np.hanning(len(t))
    if noise_seed is not None:
        noise = np.random.default_rng(noise_seed).normal(size=t.size) * np.hanning(len(t))
        x = noise * (np.linalg.norm(x)/np.linalg.norm(noise))
    near, far = np.pad(x, (0, lag)), np.pad(x, (lag, 0))
    pair = np.column_stack((near, far) if side < 0 else (far, near))
    return pair if side else pair.mean(1)


def present(b, ear, pcm, light=None):
    t = b.lived_to
    currents = []
    waves, _ = ear.listen(pcm, window=(t, t+TRIAL), currents=currents)
    assert len(waves) == len(currents) == round(TRIAL/GRAIN_S)
    if light is not None:
        b.retina(light, t, t+TRIAL, spatial=True)
    for i, ((wave, level), j) in enumerate(zip(waves, currents, strict=True)):
        b.incident(wave, level, fresh=j)
        b.live_to(t + (i+1)*GRAIN_S)


def measure(seed, pictures, *, continuous=False, spread=False, broadband=False, varied=False, repeats=10):
    blank = BeliefCore(512, seed=seed, k_bonds=16, sites=contact_sites(512, 16, spread=spread))
    probes = torch.stack([blank._eye_contact(pictures[s], True) for s in SIDES])
    order = SIDES if seed % 2 == 0 else SIDES[::-1]
    for mapping in (0, 1, -1):
        trained = deepcopy(blank)
        if mapping:
            for i, side in enumerate(order * repeats):
                if not continuous:
                    trained.wake_at(trained.lived_to)
                if not continuous or i == 0:
                    ear = SoundStream(trained)
                trial = i//2
                pcm = sound(TONES[0], side, lag=2*trial+1 if varied else LAG,
                            noise_seed=1000+trial if broadband else None)
                present(trained, ear, pcm, pictures[side*mapping])
        trained.wake_at(trained.lived_to+7200., slept=7200.)
        assert trained.expectation() is None and not trained.H.any()
        tests = [(hz, None, LAG) for hz in TONES]
        if broadband:
            tests.append(("seen", 1003, LAG))
            tests.extend(("new", 2000+seed, lag) for lag in (2, 4, 7, 10, 14, 18, 24, 27))
        for hz, noise_seed, lag in tests:
            for side in (*SIDES, 0) if hz == TONES[0] else SIDES:
                # Ablations on copies only. Cut all storage depths before recall.
                reference = (hz == "new" and lag == LAG) if broadband else hz == TONES[0]
                cuts = ("MA", "ME", "d", "MA+ME") if mapping == 1 and side and reference else ()
                for cut in ("", *cuts):
                    b = deepcopy(trained)
                    if "MA" in cut:
                        b.MA.zero_()
                    if "ME" in cut:
                        b.ME.zero_()
                    if cut == "d":
                        b.medium.area.zero_()
                    if cut:
                        b._refresh()
                    stimulus = sound(hz if noise_seed is None else TONES[0], side, lag=lag, noise_seed=noise_seed)
                    present(b, SoundStream(b), stimulus)
                    for grain in (0, 1):
                        if grain:
                            b.live_to(b.lived_to+GRAIN_S)
                        left, right = ((probes.conj() @ b.expectation()).real / b.n).tolist()
                        yield dict(seed=seed, mapping=mapping, stimulus=hz, lag=lag, side=side, cut=cut, grain=grain,
                                   left=left, right=right, margin=(right-left)*side*mapping)


def summary(rows):
    groups = {}
    for row in rows:
        key = (row["mapping"], row["stimulus"], row["grain"], row["cut"] or "intact",
               "pair" if row["side"] else "mono", row["lag"])
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        yield dict(mapping=key[0], stimulus=key[1], grain=key[2], cut=key[3], ears=key[4], lag=key[5], n=len(group),
                   wins=sum(r["margin"] > 0 and max(r["left"], r["right"]) > 0 for r in group),
                   margin=float(np.mean([r["margin"] for r in group])),
                   absolute=float(np.mean([abs(r["left"]-r["right"]) for r in group])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--continuous", action="store_true", help="Keep the field and both cochlear tails between trials")
    parser.add_argument("--spread", action="store_true", help="Move the three contact patches to the periphery")
    parser.add_argument("--broadband", action="store_true", help="Use ten noise bursts, test new sounds and delays")
    parser.add_argument("--varied", action="store_true", help="Train with odd delays from 1 to 19 samples")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Expected at least one seed")
    torch.set_num_threads(1)
    views = eyes()
    settings = dict(continuous=args.continuous, spread=args.spread, broadband=args.broadband, varied=args.varied)
    rows = [r for i in range(args.seeds) for r in measure(i, views, **settings)]
    data = dict(**settings, seeds=args.seeds, sr=SR, trial_s=TRIAL, sleep_s=7200, summary=list(summary(rows)), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    for s in data["summary"]:
        if s["grain"] == 0:
            print(s)
