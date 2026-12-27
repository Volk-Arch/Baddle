"""Measure the eye and the crystal with a still fixation. No actuators or world labels."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.moment import memory
from house.runtime import Runtime
from memory.field import GRAIN_S
from vision.eye import cell_dirs, default_eye
from vision.look import Vision
from world.room_link import DT, SHAPE


def image(*centres, seed=10):
    """Same grey texture in every aperture. Units are pixels, y points up."""
    scene = np.full(SHAPE[:2], 110, np.uint8)
    patch = np.random.default_rng(seed).integers(0, 256, (80, 80), np.uint8)
    for x, y in centres:
        col, row = scene.shape[1] // 2 + x, scene.shape[0] // 2 - y
        scene[row-40:row+40, col-40:col+40] = patch
    return np.repeat(scene[..., None], 3, axis=-1)


def expose(vision, frame, *, jump=False, right=None):
    own = dict(turn=(0., 0.), ahead=0., neck=None, step_s=DT)
    return vision.see(frame, right, (0., 0.), (0., 0.), jump, own, dict(fov_deg=90., toe=0.),
                      lambda *_: (None, None))


def cosine(x, y):
    return np.vdot(x, y).real / (np.linalg.norm(x) * np.linalg.norm(y))


def measure(rt, first, last, *, stereo=False):
    """Factor the two optical bands while keeping recognition and place intact."""
    bc, v = rt.substrate.belief_core, Vision()
    pair = [expose(v, f, right=f if stereo else None) for f in (first, last)]
    on = pair[-1]
    currents = on["current"]
    x, _ = cell_dirs(default_eye().ecc_of(), default_eye().alpha)
    power = abs(currents)**2
    row = dict(rms=float(np.linalg.norm(currents)),
               x=float((x * power).sum() / power.sum()) if power.any() else 0.,
               angle=float(np.angle(currents.sum(), deg=True)))
    for key in ("clamped", "open", "stationary", "both"):
        # Replay the identical eye output, without the heart or sound. The
        # instrument reads only the physical front, before any motor return.
        bc.wake_at(0.)
        rt._frame_dt = DT
        for i, m in enumerate(pair):
            rt._clock = i * DT
            sample = dict(m)
            if key in ("clamped", "stationary"):
                sample["current"] = None
            if key in ("clamped", "open"):
                sample["contrast"] = None
            memory(rt, sample)
            bc.live_to(rt._clock + DT)
        row[key] = bc.sensory_front().cpu().numpy().copy()
    return row


def geometry(bc):
    """Compare all off-diagonal real inner products of unit waveforms.

    Approach twelve retinal sites from each of four directions.
    With the same fixation the current uses only the last two raw images.
    """
    vision = Vision()
    rows = []
    for x in (-100, -84, -68, 68, 84, 100):
        for y in (-18, 18):
            for dx, dy in [(4, 0), (-4, 0), (0, 4), (0, -4)]:
                expose(vision, image((x-dx, y-dy)))
                field = expose(vision, image((x, y)))["current"]
                bc.wake_at(0.)
                bc.retina(field, 0., GRAIN_S)
                bc.live_to(GRAIN_S)
                rows.append([field.ravel(), bc._front[1].cpu().numpy(), bc.H[bc.medium.sites[0]].cpu().numpy(),
                             bc.sensory_front().cpu().numpy()])

    def similarities(series):
        a = np.stack(series)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        return (a @ a.conj().T).real[np.triu_indices(len(a), 1)]

    original, *stages = map(similarities, zip(*rows))
    print(len(rows), "patterns,", len(original), "pairs, correlation and RMS error of cosines")
    for name, stage in zip(("projected", "eye contact", "hop"), stages):
        print(name, round(np.corrcoef(original, stage)[0, 1], 5),
              round(np.mean((original - stage)**2)**.5, 5))


def sampling():
    """Same translation sampled over one or five intervals.

    Only the instrument sums directions over space and time. Each step
    uses real samples of the translating image, with no interpolated flow.
    """
    v = Vision()
    print("x, shift, intervals, trials with positive horizontal current / 8")
    for x in (0, 96):
        for shift, intervals in [(2, 1), (6, 1), (10, 1), (10, 5)]:
            positive = 0
            for seed in range(8):
                expose(v, image((x, 0), seed=seed))
                total = 0.
                for dx in range(shift // intervals, shift+1, shift // intervals):
                    m = expose(v, image((x+dx, 0), seed=seed))
                    total += m["current"].real.sum()
                positive += int(total > 0)
            print(x, shift, intervals, positive)


def main():
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    geometry(bc)
    sampling()
    print("x, dx, dy (px) | x (rad), angle (deg), eye RMS, clamped RMS, full RMS")
    samples = {}
    for x in (-96, 96):
        for dx, dy in [(0, 0), (6, 0), (-6, 0), (0, 6), (0, -6)]:
            a, b = image((x-dx, -dy)), image((x, 0))
            row = measure(rt, a, b)
            samples[x, dx, dy] = row["open"]
            amps = [np.linalg.norm(row[key]) * bc.x_min for key in ("clamped", "open")]
            print(f"{x:3} {dx:2} {dy:2} | {row['x']:7.3f} {row['angle']:7.2f} "
                  f"{row['rms']:.6f} {amps[0]:.6f} {amps[1]:.6f}")
    print("cosines at the crystal")
    for x in (-96, 96):
        u = samples[x, 6, 0]
        print(x, "opposite approach", round(cosine(u, samples[x, -6, 0]), 4),
              "other side", round(cosine(u, samples[-x, 6, 0]), 4))
    a, b = image((-96, 0), (96, 0)), image((-90, 0), (90, 0))
    for stereo in (False, True):
        ab = measure(rt, a, b, stereo=stereo)
        ba = measure(rt, b, a, stereo=stereo)
        print("stereo", stereo, "simultaneous opposite motions RMS",
              round(np.linalg.norm(ab["open"]) * bc.x_min, 6),
              "reversed frames", round(cosine(ab["open"], ba["open"]), 6))


if __name__ == "__main__":
    main()
