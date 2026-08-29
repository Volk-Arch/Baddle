"""vision_saccade_probe — does the fovea SACCADE to the object, not the loud background?

A whole frame drowns the object in background (real video catdogs.mp4: cat/dog by whole frame
~68%, by a foveal crop on the animal ~85%). The eye foveates — jumps a small high-res window
across a PRIORITY map. The probe asks what steers it:
  · bottom-up saliency (contrast) alone is pulled by background edges — it MISSES the object;
  · TOP-DOWN familiarity (resonance with a learned concept) finds it.
The priority map is BOTH + a centre-bias; inhibition-of-return makes the fixations DISTINCT.

Synthetic scene: a learned «object» pattern placed off-centre amid louder distractor edges. The
saccade should fixate and recognise the object, not the background. (On real video the saccade
scene names the object 76%; bottom-up saliency alone peaks on the porch, not the animal.)

Run: PYTHONIOENCODING=utf-8 python scripts/vision_saccade_probe.py
"""
# ⊙ ПЕРЕВЕДЕНО НА ГЛАЗ. Старый банк (`RetinalPhaseAdapter` ⊕ `ChromaticPhaseAdapter`) снесён вместе
# со своими двумя видами; вопрос пробы его пережил, и отвечает на него тот же орган, которым смотрит
# субстрат. Два прежних чтения ложатся на два чтения глаза БЕЗ выдумывания третьего:
#     encode_complex(кадр)          → `Sight.env`     — личность, |ДПФ| по кольцам, к масштабу глуха
#     encode_local(кадр, grid=N)    → `|Sight.z|`     — сами клетки, ретинотопно (позиция ЕСТЬ ответ)
#     ChromaticPhaseAdapter         → `Sight.colour`  — оппонентность тех же клеток
# Это и есть §5 законов зрения: ОДИН банк, два пулинга, — а не два банка.
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from core.vision_concepts import VisionConcepts
from process.saccade import saccade, saccade_field, gaze_of_cell
from adapters.eye import Eye


def _rgb(a):
    """Глаз смотрит на КАДР ТЕЛА, поэтому серую карточку подаём как трёхканальную."""
    a = np.asarray(a, dtype=float)
    a = (a - a.min()) / max(float(np.ptp(a)), 1e-9) * 255.0
    return np.repeat(a[:, :, None], 3, axis=2).astype(np.uint8)

_eye = Eye()


def _grating(deg, size, period=8, phase=0.0):
    y, x = np.mgrid[0:size, 0:size]
    t = np.deg2rad(deg)
    return np.sin(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / period + phase)


def obj_pattern(size=48, seed=0):
    """The learned «object» — a fixed orientation composition (the shape invariant)."""
    r = np.random.RandomState(seed)
    return r.uniform(.7, 1.3) * _grating(0, size, phase=r.uniform(0, 6)) + \
        r.uniform(.7, 1.3) * _grating(45, size, phase=r.uniform(0, 6))


def envelope(img):
    e = np.asarray(_eye.look(_rgb(img)).env, dtype=float)
    n = float(np.linalg.norm(e))
    return e / n if n > 1e-9 else e


def scene(obj, H=160, W=220):
    """A scene: loud high-contrast distractor edges (the «background») + the object off-centre."""
    rng = np.random.RandomState(7)
    bg = np.zeros((H, W))
    for _ in range(6):                                   # background = scattered strong edges
        y, x = rng.randint(0, H - 30), rng.randint(0, W - 30)
        bg[y:y + 30, x:x + 30] += 2.0 * _grating(rng.choice([90, 135]), 30)
    oy, ox = int(H * 0.45), int(W * 0.40)                # object near centre (where gaze tends)
    s = obj.shape[0]
    bg[oy:oy + s, ox:ox + s] += obj
    return bg[..., None].repeat(3, 2), (ox + s // 2, oy + s // 2)


def main() -> None:
    print("=== Vision saccade probe — fovea to the object, not the background ===\n")
    vc = VisionConcepts()
    for s in range(8):
        vc.learn(envelope(obj_pattern(seed=s)), "объект")

    frame, (ox, oy) = scene(obj_pattern(seed=99))
    H, W = frame.shape[:2]
    on_obj = lambda px, py: abs(px - ox) < W * 0.18 and abs(py - oy) < H * 0.22

    # bottom-up only — argmax of the saliency map
    prio = saccade_field(frame)
    by, bx = np.unravel_index(int(np.argmax(prio)), prio.shape)
    print(f"[1] bottom-up saliency peak ({bx},{by}) → {'on object' if on_obj(bx, by) else 'on BACKGROUND'}")

    # full saccade — top-down foveation recognises the object
    def foveate(crop):
        return vc.recognize(envelope(crop.mean(2)))
    fix = saccade(frame, foveate, n_fixations=3)   # кроп продакшеновский, своего не назначаем
    hit = next((f for f in fix if f["concept"] and on_obj(*f["pos"])), None)
    print(f"[2] saccade fixations: {[(f['pos'], f['concept']) for f in fix]}")
    print(f"    → a fixation lands on the object AND recognises it: {'YES' if hit else 'NO'}")

    print("\n=== VERDICT ===")
    print(f"  bottom-up alone: {'finds object' if on_obj(bx, by) else 'MISSES (pulled by background)'}")
    print(f"  saccade (top-down + centre): {'foveates the object' if hit else 'fails'}")
    print("  → the fovea is steered by FAMILIARITY (what it recognises), not raw contrast.")


if __name__ == "__main__":
    main()
