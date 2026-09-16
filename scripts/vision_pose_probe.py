"""vision_pose_probe — is POSE an invertible, TRANSFERABLE phase transform the substrate
ALREADY has (FHRR bind/unbind), so «покрутить» = bind(shape, pose) falls out of the engine?

Igor's «покрутить»: a concept is a pose-INVARIANT shape (the envelope — WHICH orientations
fire); a particular VIEW = shape ⊛ pose. encode_complex already splits them: magnitude = shape,
phase = pose. FHRR binding IS phase addition (belief_core.bind: ξ_C = ξ_A + ξ_B). So the
HYPOTHESIS: pose is a phase OFFSET, and the SAME offset extracted from one object (unbind two
of its views) applied to ANOTHER object reproduces that object under the same pose — pose ⊥
shape, transferable, exactly invertible. If so, «нарисовать кошку в новой позе» = bind(cat-shape,
pose) and «покрутить» costs no new engine (litmus). If pose does NOT separate / transfer, the
diagnosis is wrong — exactly as the raw-phase belief_core couldn't hold the shape invariant
Probe-first: it can say NO, and save building the wrong thing.

Real geometric poses on the Gabor retina (not synthetic weights): TRANSLATION (np.roll — a clean
phase offset for periodic structure) and ROTATION (ndimage.rotate — permutes WHICH orientations
fire, NOT a pure offset). Prediction to falsify: translation transfers via phase-bind; rotation
does NOT (it lives in an envelope PERMUTATION, a different VSA op). The probe says which class of
pose the bind engine honestly carries — therefore what «покрутить» can actually mean.

Run: PYTHONIOENCODING=utf-8 python scripts/vision_pose_probe.py
"""
# ⊘⊘⊘⊘ ЖДЁТ ОРГАНА — ПРОБА НЕ ИСПОЛНЯЕТСЯ, И ЭТО СКАЗАНО ВСЛУХ.
# Старый банк (`RetinalPhaseAdapter` ⊕ `ChromaticPhaseAdapter`) снесён вместе со своими двумя видами.
# Вопрос этой пробы его ПЕРЕЖИЛ, но органа, который на него отвечает, в дереве пока нет: перевести её
# на глаз нельзя, потому что переводить не на что — не хватает не проводки, а самого механизма.
# ⚠ Поэтому она честно ОТКАЗЫВАЕТСЯ, а не падает: падение читается прибором как поломка КОДА, отказ —
# как «мира не хватает», и это разные вещи. Появится орган — снять отказ и вернуть тело `_awaits_organ`.
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
from scipy.ndimage import rotate as _ndrotate


TWO_PI = 2 * np.pi


def _grating(deg, size=64, period=8, phase=0.0):
    y, x = np.mgrid[0:size, 0:size]
    t = np.deg2rad(deg)
    return np.sin(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / period + phase)


def cat(size=64) -> np.ndarray:
    """A fixed «cat» SHAPE — orientations {0°, 45°} (no random pose; the pose is APPLIED below
    as a real geometric transform, so the shape is held constant and only the pose varies)."""
    return _grating(0, size) + _grating(45, size)


def dog(size=64) -> np.ndarray:
    return _grating(90, size) + _grating(135, size)


def shift(img, dx, dy) -> np.ndarray:
    """TRANSLATION pose — cyclic roll (a clean phase offset for periodic structure)."""
    return np.roll(np.roll(img, dy, axis=0), dx, axis=1)


def rot(img, deg) -> np.ndarray:
    """ROTATION pose — rotate the scene in-plane (permutes WHICH orientations fire)."""
    return _ndrotate(img, deg, reshape=False, mode="reflect")


def phase(img) -> np.ndarray:
    return np.asarray(_retina.encode(img), dtype=float) % TWO_PI


def env(img) -> np.ndarray:
    e = np.abs(np.asarray(_retina.encode_complex(img)))
    n = float(np.linalg.norm(e))
    return e / n if n > 1e-9 else e


def ov(a, b) -> float:
    """Phase overlap — mean cos of the per-channel phase difference ∈ [-1, 1]."""
    return float(np.cos(np.asarray(a) - np.asarray(b)).mean())


def cos(a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    print("ЖДЁТ ОРГАНА: поза как обратимое фазовое преобразование (bind/unbind) — чтения позы у глаза нет")
    return 0


def _awaits_organ():
    print("=== Vision pose probe — is «покрутить» = FHRR bind(shape, pose)? ===\n")

    cat0, dog0 = cat(), dog()

    for pose_name, op, amount in (("TRANSLATION (shift +3,+3 px)", shift, (3, 3)),
                                  ("ROTATION (+25°)", rot, (25,))):
        print(f"--- POSE = {pose_name} ---")
        cat_p = op(cat0, *amount)
        dog_p = op(dog0, *amount)

        # [1] SPLIT — does the pose live in the PHASE (shape preserved) or in the ENVELOPE
        #     (which orientations fire changes)? Pure phase-offset pose ⇒ envelope invariant.
        e_inv_cat = cos(env(cat0), env(cat_p))
        e_inv_dog = cos(env(dog0), env(dog_p))
        ph_moved = ov(phase(cat0), phase(cat_p))
        print(f"  [1] split: envelope invariance  cat {e_inv_cat:.3f}  dog {e_inv_dog:.3f}"
              f"   (1.0 = shape held)")
        print(f"      phase moved by pose:         {ph_moved:+.3f}   (<1.0 = pose lives in phase)")

        # [2] TRANSFER (the core) — extract the pose offset from the CAT (unbind two of its
        #     views), apply it to the DOG (bind), see if it reproduces the dog under the SAME
        #     pose. pose ⊥ shape ⇒ the same offset works on a different object. No magic floor:
        #     report the GAIN over baseline — a phase-offset pose flips an anti-correlated
        #     baseline to strongly positive; a non-phase pose barely moves it.
        T = (phase(cat_p) - phase(cat0)) % TWO_PI            # unbind: pose offset from the cat
        dog_pred = (phase(dog0) + T) % TWO_PI                # bind: apply that pose to the dog
        transfer = ov(dog_pred, phase(dog_p))               # vs the dog ACTUALLY in that pose
        baseline = ov(phase(dog0), phase(dog_p))            # dog_base vs dog_posed, no transform
        print(f"  [2] TRANSFER cat-pose → dog:     bind {transfer:+.3f}  vs baseline {baseline:+.3f}"
              f"   (gain {transfer - baseline:+.3f})")

        # [3] Is the RIGHT primitive for this pose a phase-bind or an ENVELOPE permutation?
        #     8 orientations span 180°, so a 22.5° rotation should = a 1-bin CYCLIC ROLL of the
        #     envelope along its orientation axis (per spatial-freq block). If rotate(22.5°)'s
        #     envelope ≈ roll(envelope, 1), «покрутить» is an envelope permutation, NOT bind.
        n_or = _retina.n_orientations
        bins = max(1, int(round(amount[0] / (180.0 / n_or)))) if pose_name.startswith("ROT") else 0
        e0 = np.abs(np.asarray(_retina.encode_complex(cat0)))
        e_posed = np.abs(np.asarray(_retina.encode_complex(cat_p)))
        rolled = e0.reshape(len(_retina.freqs), n_or)
        rolled = np.roll(rolled, bins, axis=1).ravel()
        perm_match = cos(e_posed / (np.linalg.norm(e_posed) + 1e-9), rolled / (np.linalg.norm(rolled) + 1e-9))
        print(f"  [3] pose-as-envelope-roll ({bins} bin): rotated-env vs rolled-env  {perm_match:+.3f}"
              f"   ({'permutation carries it' if perm_match > 0.85 else 'not a clean roll'})\n")

    # [4] THE ONE MECHANISM (biology, not a feature menu). The orientation envelope is a RING;
    #     rotation = rotating that ring. ONE Fourier transform along the ring splits it: |F| =
    #     the rotation-INVARIANT shape (relative orientation structure) ⊕ arg(F) = the pose
    #     (absolute orientation). No search over rotations, no «which features to add» — the
    #     carrier's own symmetry, read in the substrate's native language (phase). Forms must
    #     differ in RELATIVE structure (not just orientation), else rotation-invariance correctly
    #     merges them (a 90°-rotated «45° shape» IS the same shape, differently posed).
    print("--- [4] THE ONE MECHANISM — Fourier of the envelope ring (shape ⊕ pose, not a menu) ---")

    def _shape(weights, theta, size=64):
        """An oriented PROFILE — relative weights across successive orientations (the shape =
        the asymmetric structure across the ring), the whole rotated by `theta` (the pose). A
        SYMMETRIC profile (two equal gratings) is degenerate — rotations of it alias onto other
        shapes; a real shape is asymmetric, so its rotations stay distinct (the [5] test)."""
        return sum(w * _grating(theta + 45 * i, size) for i, w in enumerate(weights))

    A_W, B_W = (1.0, 0.6, 0.3), (0.3, 0.6, 1.0)   # mirror profiles = two distinct chiral shapes

    def ring(img):
        e = np.abs(np.asarray(_retina.encode_complex(img))).reshape(
            len(_retina.freqs), _retina.n_orientations)
        F = np.fft.fft(e, axis=1)                 # Fourier along the orientation ring
        return np.abs(F[:, 1:]).ravel(), F        # |F| sans DC = shape (DC = contrast, not shape)

    A1, A2 = _shape(A_W, 10), _shape(A_W, 70)     # SAME shape, poses differ by 60°
    B1 = _shape(B_W, 10)                           # DIFFERENT shape (mirror profile), pose like A1
    magA1, FA1 = ring(A1)
    magA2, FA2 = ring(A2)
    magB1, _ = ring(B1)
    shape_inv = cos(magA1, magA2)                 # same shape, rotated → invariant?
    shape_disc = cos(magA1, magB1)                # different shape → distinct?
    # pose = arg of the dominant non-DC harmonic, on the low-freq block (first n_or coeffs)
    k = 1 + int(np.argmax(np.abs(FA1[0, 1:])))    # dominant harmonic index
    pose_delta = np.degrees((np.angle(FA2[0, k]) - np.angle(FA1[0, k]) + np.pi) % (2 * np.pi) - np.pi) / k
    print(f"  shape invariant under rotation (A1 vs A2, same shape): {shape_inv:+.3f}  (→1 = held)")
    print(f"  shape discriminates structure (A1 vs B1, diff shape):  {shape_disc:+.3f}  (lower = distinct)")
    print(f"  pose extracted from arg (harmonic k={k}): {pose_delta:+.1f}°   (true Δpose = 60°)\n")

    # [5] So a PASSIVE rotation-invariant ([4]) barely discriminates — and biology agrees:
    #     Shepard mental rotation, recognising a rotated object COSTS time ∝ angle. The honest
    #     mechanism is ACTIVE & generative: rotate the prototype along the ring (roll) until
    #     resonance peaks — the angle rolled = the inferred pose (effort ∝ angle) — AND it must
    #     keep shape DISTINCT: a rotated «dog» must NOT settle onto «cat» at ANY angle.
    print("--- [5] MENTAL ROTATION — the active mechanism (rotate prototype until it settles) ---")

    def env_vec(img):
        e = np.abs(np.asarray(_retina.encode_complex(img)))
        n = float(np.linalg.norm(e))
        return e / n if n > 1e-9 else e

    def roll_env(e, k):
        return np.roll(e.reshape(len(_retina.freqs), _retina.n_orientations), k, axis=1).ravel()

    protoA = env_vec(_shape(A_W, 0))              # concept «A» learned at orientation 0
    theta = 45                                    # the input is A, rotated 45° (= 2 ring bins)
    qA = env_vec(_shape(A_W, theta))              # same shape, rotated
    qB = env_vec(_shape(B_W, theta))              # DIFFERENT shape (mirror), rotated the same

    direct = float(qA @ protoA)                                       # no rotation — should sag
    res_A = [float(qA @ roll_env(protoA, k)) for k in range(_retina.n_orientations)]
    res_B = [float(qB @ roll_env(protoA, k)) for k in range(_retina.n_orientations)]
    kA, peakA = int(np.argmax(res_A)), max(res_A)
    peakB = max(res_B)
    inferred = kA * (180 / _retina.n_orientations)
    print(f"  direct resonance (no rotation): {direct:+.3f}   (sags — a rotated view doesn't match)")
    print(f"  A rotated → settles on A at {inferred:.1f}° (k={kA}): peak {peakA:+.3f}   (true 45°)")
    print(f"  B rotated → best onto A at ANY angle: {peakB:+.3f}   (must stay BELOW A's peak)")
    shape_kept = peakA > peakB + 0.05
    print(f"  → mental rotation recognises pose AND keeps shape distinct: "
          f"{'PASS' if shape_kept else 'FAIL'}\n")

    print("=== VERDICT — ONE biologically honest mechanism, not a menu ===")
    print(f"  Carrier (probe): envelope = shape, ALREADY translation-invariant ([1] 0.999, complex")
    print(f"  cells); orientation ring = rotation ([3] roll 0.952). Passive rotation-invariance is")
    print(f"  NOT free ([4] |F| discriminates only {shape_disc:.2f}) — and biology agrees (Shepard).")
    print(f"  → "
          f"{'MENTAL ROTATION holds' if shape_kept else 'mental rotation FAILS'}: rotate the prototype")
    print(f"  along the ring until it settles (peak {peakA:.2f} at {inferred:.0f}°≈45°), shape stays")
    print(f"  distinct (dog peaks only {peakB:.2f}). One active process = recognise-rotated +")
    print(f"  «покрутить» (imagine). Effort ∝ angle. No menu, no new engine — roll on the carrier.")


if __name__ == "__main__":
    main()
