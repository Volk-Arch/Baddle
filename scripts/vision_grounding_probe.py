"""vision_grounding_probe — does a cluster of VIEWS become ONE generative attractor that
recognises a NEW view (predictively), not a bag of memorised frames?

Igor's insight: the brain doesn't SEE a cat, it PREDICTS one. Recognition = a generative
attractor «cat» explaining the input (low prediction error), not matching stored Gabor
frames. So the abstraction «cat» should be an ATTRACTOR (superpose of a cluster of views),
and a NEW view of a cat should land on it — invariance falls out for free, the attractor
covers the pose manifold. This is what makes «learn without a VLM» work: a teacher says
«кошка» a few times, the substrate forms the attractor, then visual-only recognises.

The probe (reuse belief_core — the wave neocortex, no new code):
  [1] ABSTRACTION + PREDICTION — plant «cat»/«dog» as the SUPERPOSE of 3 views each; a 4th,
      UNSEEN view of a cat should recognise as «cat», a new dog as «dog».
  [2] ABSTRACTION beats MEMORISATION — the superpose-attractor generalises to the new view
      better than a single-view attractor (which memorised one frame).

Probe-first: it can say NO. If the new view lands on the wrong attractor, or single-view
ties the abstraction, the invariance claim fails BEFORE building grounding. Synthetic
cat/dog patterns (a composition of orientations = the «shape» invariant; per-view noise =
different «poses»), controlled like the other vision probes.

Run: PYTHONIOENCODING=utf-8 python scripts/vision_grounding_probe.py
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
from core.belief_core import BeliefCore

# ⊗ Кодировщиком был СТАРЫЙ БАНК; он снесён 08-28, и вопрос пробы (замыкается ли петля
#   «узнал вещь → зажглось значение») к нему не относился — он про ПЕТЛЮ. Кодирует ГЛАЗ:
#   слот той же ширины, но с сетчатки, размеченной в углах.
def _slot(img):
    _e = default_eye()
    return _e.look(_e.frames(np.asarray(img)))


def _grating(deg, size=64, period=8, phase=0.0):
    y, x = np.mgrid[0:size, 0:size]
    t = np.deg2rad(deg)
    return np.sin(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / period + phase)


def cat_view(seed: int) -> np.ndarray:
    """«Cat» = orientations {0°, 45°} ALWAYS present (the SHAPE invariant), but with
    view-dependent weights + phase shifts — different «poses» of the same animal. The
    invariant is WHICH orientations are there; the pose is their weights/positions (a strong
    Gabor-phase change, so NO single view is representative — only the cluster holds the
    invariant). The «hard» case that separates abstraction from frame-memorisation."""
    rng = np.random.RandomState(seed)
    w = rng.uniform(0.5, 1.5, 2)
    p = rng.uniform(0, 2 * np.pi, 2)
    return w[0] * _grating(0, phase=p[0]) + w[1] * _grating(45, phase=p[1])


def dog_view(seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed + 1000)
    w = rng.uniform(0.5, 1.5, 2)
    p = rng.uniform(0, 2 * np.pi, 2)
    return w[0] * _grating(90, phase=p[0]) + w[1] * _grating(135, phase=p[1])


def enc(img) -> np.ndarray:
    return np.asarray(_slot(img).slot[0], dtype=float)


def main() -> None:
    print("=== Vision grounding probe (cluster of views → one generative attractor) ===\n")

    # views: 3 to learn the attractor, a 4th held out as the NEW (unseen) view
    cat_train = [cat_view(s) for s in (1, 2, 3)]
    dog_train = [dog_view(s) for s in (1, 2, 3)]
    cat_new, dog_new = cat_view(99), dog_view(99)

    # [1] ABSTRACTION — plant each view, superpose into ONE «cat»/«dog» attractor, then test
    #     recognition of an UNSEEN view on a clean belief_core holding only the two abstractions
    bc = BeliefCore(n_units=VISUAL_DIM)
    for i, v in enumerate(cat_train):
        bc.plant_node(f"_c{i}", enc(v))
    for i, v in enumerate(dog_train):
        bc.plant_node(f"_d{i}", enc(v))
    cat_attr, _ = bc.superpose([f"_c{i}" for i in range(3)])   # the «cat» generative attractor
    dog_attr, _ = bc.superpose([f"_d{i}" for i in range(3)])

    abs_bc = BeliefCore(n_units=VISUAL_DIM)
    abs_bc.plant_node("cat", cat_attr)
    abs_bc.plant_node("dog", dog_attr)
    cat_key, cat_ov = abs_bc.recognize(enc(cat_new))
    dog_key, dog_ov = abs_bc.recognize(enc(dog_new))
    print("[1] ABSTRACTION + PREDICTION (superpose-attractor recognises an UNSEEN view):")
    print(f"    new cat view → {cat_key!r}  (overlap {cat_ov:.3f})   want 'cat'")
    print(f"    new dog view → {dog_key!r}  (overlap {dog_ov:.3f})   want 'dog'")
    abstraction_ok = (cat_key == "cat" and dog_key == "dog")
    print(f"    → invariant recognised across views: {'PASS' if abstraction_ok else 'FAIL'}\n")

    # [2] ABSTRACTION beats MEMORISATION — a single-view attractor vs the superpose one,
    #     scored by overlap of the new cat view with the cat-attractor (both belief_cores
    #     hold cat + dog; we read how strongly the new view lands on «cat»)
    def cat_overlap(planted_cat: np.ndarray, planted_dog: np.ndarray) -> tuple[float, float]:
        t = BeliefCore(n_units=VISUAL_DIM)
        t.plant_node("cat", planted_cat)
        t.plant_node("dog", planted_dog)
        settled = t._settle(enc(cat_new) % (2 * np.pi), 80)
        # overlap with each attractor directly (mean cos to the planted phases)
        oc = float(np.mean(np.cos(settled - t._nodes["cat"])))
        od = float(np.mean(np.cos(settled - t._nodes["dog"])))
        return oc, od

    abs_oc, abs_od = cat_overlap(cat_attr, dog_attr)                  # abstraction
    mem_oc, mem_od = cat_overlap(enc(cat_train[0]), enc(dog_train[0]))  # single view
    abs_margin = abs_oc - abs_od
    mem_margin = mem_oc - mem_od
    print("[2] ABSTRACTION vs MEMORISATION (new cat view's margin toward 'cat' over 'dog'):")
    print(f"    superpose-abstraction margin: {abs_margin:+.3f}  (cat {abs_oc:+.3f} − dog {abs_od:+.3f})")
    print(f"    single-view  memorisation   : {mem_margin:+.3f}  (cat {mem_oc:+.3f} − dog {mem_od:+.3f})")
    beats = abs_margin > mem_margin
    print(f"    → abstraction generalises better than one frame: {'PASS' if beats else 'FAIL'}\n")

    # [3] WHERE the invariant lives. The encode() PHASE drifts with pose, and superpose of
    #     different poses destructively cancels — so the phase-Hopfield can't hold the invariant.
    #     But the ENVELOPE (WHICH orientations fire, |encode_complex|) is pose-invariant. If the
    #     new view's envelope lands on its class, the invariant is REAL — just not in the raw
    #     phase the Hopfield settles on. This says where predictive grounding must look.
    def env(img):
        return np.asarray(_slot(img).slot[1], dtype=float)

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    cat_env = np.mean([env(v) for v in cat_train], axis=0)
    dog_env = np.mean([env(v) for v in dog_train], axis=0)
    e_cc, e_cd = cos(env(cat_new), cat_env), cos(env(cat_new), dog_env)
    e_dd, e_dc = cos(env(dog_new), dog_env), cos(env(dog_new), cat_env)
    env_ok = (e_cc > e_cd and e_dd > e_dc)
    print("[3] WHERE the invariant lives — ENVELOPE (which orientations fire, pose-invariant):")
    print(f"    new cat envelope → cat {e_cc:.3f} vs dog {e_cd:.3f}")
    print(f"    new dog envelope → dog {e_dd:.3f} vs cat {e_dc:.3f}")
    print(f"    → invariant IS in the envelope, not the raw phase: {'YES' if env_ok else 'NO'}\n")

    # [4] THE BUILD — VisionConcepts grounds «кошка»/«собака» on the ENVELOPE (the carrier the
    #     probe pointed at) and recognises a NEW, unseen-pose view by predictive resonance.
    from core.vision_concepts import VisionConcepts
    vc = VisionConcepts()
    for v in cat_train:
        vc.learn(env(v), "кошка")
    for v in dog_train:
        vc.learn(env(v), "собака")
    cat_rec, cat_s = vc.recognize(env(cat_new))
    dog_rec, dog_s = vc.recognize(env(dog_new))
    pe_cat = vc.prediction_error(env(cat_new), "кошка")
    build_ok = (cat_rec == "кошка" and dog_rec == "собака")
    print("[4] BUILD — VisionConcepts (envelope attractor) recognises a NEW (unseen-pose) view:")
    print(f"    new cat view → {cat_rec!r} ({cat_s:.3f}, PE {pe_cat:.3f})   want 'кошка'")
    print(f"    new dog view → {dog_rec!r} ({dog_s:.3f})                want 'собака'")
    print(f"    → envelope grounding recognises the invariant across poses: {'PASS' if build_ok else 'FAIL'}\n")

    print("=== VERDICT ===")
    print(f"  [diag] phase-Hopfield holds the invariant: {'YES' if abstraction_ok else 'NO (poses drift the phase)'}")
    print(f"  [diag] invariant lives in the ENVELOPE:    {'YES' if env_ok else 'NO'}")
    print(f"  [BUILD] VisionConcepts learns «кошка» on the envelope, no VLM: {'YES' if build_ok else 'NO'}")
    print(f"  → predictive grounding (attractor on the envelope):           "
          f"{'SUPPORTED' if build_ok else 'NEEDS WORK'}")


if __name__ == "__main__":
    main()
