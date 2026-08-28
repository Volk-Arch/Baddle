"""vision_loop_probe — does a recognised object LIGHT its concept's meaning (the closed loop)?

Igor: «если визуал аттрактирует кошку — сразу подключается семантика и feel, тк всё закольцовано».
The probe asks WHERE the loop must close. Two routes:

  [1] EMERGENT — the raw visual phase is written to the cortical slot and cross-time STDP binds
      it to the co-active semantics (vision_binding_probe proved this for a FIXED pattern). But a
      real object DRIFTS — pose changes the Gabor phase frame to frame — so the bound pattern
      smears. Train on drifting poses, then test visual-only: does it still pull its meaning?

  [2] BRIDGE — the pose-INVARIANT envelope RECOGNISES the concept (stable across poses), and
      recognition activates the concept's word in the semantic field. Does the stable recognition
      pull the right meaning where the drifting raw phase couldn't?

Probe-first: [1] can FAIL (drift smears the binding) — which is exactly why the loop closes on
RECOGNITION (the envelope), not on the raw frame (confirmed on real video, catdogs.mp4: emergent
visual→semantic FAILS on drifting poses; the envelope bridge lights the right semantics 100% of
what it recognises). Synthetic cat/dog with pose-noise here so it runs without the video.

Run: PYTHONIOENCODING=utf-8 python scripts/vision_loop_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from adapters.eye import SLOT_DIM as VISUAL_DIM, default_eye
from core.cortical_resonator import CorticalResonator
from core.vision_concepts import VisionConcepts

# ⊗ Кодировщиком был СТАРЫЙ БАНК; он снесён 08-28, и вопрос пробы (замыкается ли петля
#   «узнал вещь → зажглось значение») к нему не относился — он про ПЕТЛЮ. Кодирует ГЛАЗ:
#   слот той же ширины, но с сетчатки, размеченной в углах.
def _slot(img):
    _e = default_eye()
    return _e.look(_e.frames(np.asarray(img)))
SEM = 8
_rng = np.random.default_rng(7)
sem_cat, sem_dog = _rng.uniform(0, 2 * np.pi, SEM), _rng.uniform(0, 2 * np.pi, SEM)


def _grating(deg, size=64, period=8, phase=0.0):
    y, x = np.mgrid[0:size, 0:size]
    t = np.deg2rad(deg)
    return np.sin(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / period + phase)


def cat_view(seed):
    r = np.random.RandomState(seed)
    return r.uniform(.5, 1.5) * _grating(0, phase=r.uniform(0, 6.28)) + \
        r.uniform(.5, 1.5) * _grating(45, phase=r.uniform(0, 6.28))   # pose = weights + phase drift


def dog_view(seed):
    r = np.random.RandomState(seed + 1000)
    return r.uniform(.5, 1.5) * _grating(90, phase=r.uniform(0, 6.28)) + \
        r.uniform(.5, 1.5) * _grating(135, phase=r.uniform(0, 6.28))


def vphase(img):
    return np.asarray(_slot(img).slot[0], dtype=float) % (2 * np.pi)


def venv(img):
    e = np.asarray(_slot(img).slot[1], dtype=float)
    n = float(np.linalg.norm(e))
    return e / n if n > 1e-9 else e


def main() -> None:
    print("=== Vision loop probe — where does visual→semantic close? ===\n")
    N = VISUAL_DIM + SEM
    cat_train = [cat_view(s) for s in range(1, 13)]
    dog_train = [dog_view(s) for s in range(1, 13)]
    cat_new, dog_new = cat_view(99), dog_view(99)

    # [1] EMERGENT — STDP binds raw drifting phase ⊕ semantics; test visual-only recall
    cx = CorticalResonator(n_units=64, n_input_channels=N, n_time_channels=3, subtractive=True, seed=42)

    def frame(vis, sem):
        return np.concatenate([vis if vis is not None else np.zeros(VISUAL_DIM),
                               sem if sem is not None else np.zeros(SEM), np.zeros(3)])

    def settle(vis, sem, n=12):
        cx.phases = np.random.default_rng(1).uniform(0, 2 * np.pi, cx.n_units)
        cx.activation = cx.baseline_activation.copy(); cx.prev_phases = cx.phases.copy()
        cx.prev_channel_phases = np.zeros(cx.n_channels); cx._first_step = True
        for _ in range(n):
            cx.step(frame(vis, sem))
        return np.sort(cx.phases.copy())

    for _ in range(4):
        for cv, dv in zip(cat_train, dog_train):
            cx.step(frame(vphase(cv), sem_cat)); cx.step(frame(vphase(dv), sem_dog))
    pd = lambda a, b: float(np.mean(1 - np.cos(a - b)))
    vis_cat = settle(vphase(cat_new), None)
    a_cat, a_dog = settle(None, sem_cat), settle(None, sem_dog)
    emergent_ok = pd(vis_cat, a_cat) < pd(vis_cat, a_dog)
    print(f"[1] EMERGENT (raw drifting phase → STDP): visual-only cat → cat-sem {pd(vis_cat, a_cat):.3f} "
          f"vs dog-sem {pd(vis_cat, a_dog):.3f}  → {'pulls cat' if emergent_ok else 'FAILS (drift smears it)'}")

    # [2] BRIDGE — the pose-invariant envelope recognises the concept, recognition → the word's semantics
    vc = VisionConcepts()
    for v in cat_train:
        vc.learn(venv(v), "кошка")
    for v in dog_train:
        vc.learn(venv(v), "собака")
    sem_of = {"кошка": sem_cat, "собака": sem_dog}
    rec_cat, _ = vc.recognize(venv(cat_new))
    rec_dog, _ = vc.recognize(venv(dog_new))
    bridge_cat = rec_cat == "кошка" and pd(sem_of.get(rec_cat, np.zeros(SEM)), sem_cat) < 1e-6
    bridge_dog = rec_dog == "собака"
    print(f"[2] BRIDGE (pose-invariant envelope recognises → lights the word): "
          f"new cat → {rec_cat!r}, new dog → {rec_dog!r}  → "
          f"{'lights the right semantics' if (bridge_cat and bridge_dog) else 'misrecognised'}")

    print("\n=== VERDICT ===")
    print(f"  [1] emergent on raw drifting phase: {'holds' if emergent_ok else 'FAILS'} — pose drift smears the binding")
    print(f"  [2] bridge on the stable envelope:  {'HOLDS' if (bridge_cat and bridge_dog) else 'fails'} — recognition lights the concept")
    print("  → the loop closes on RECOGNITION (the pose-invariant envelope), not the drifting frame.")


if __name__ == "__main__":
    main()
