"""vision_resonance_probe — does a Gabor→phase visual signature resonate like audio/text?

Probe-first validation of the central vision hypothesis BEFORE any adapter/slot code:

  (1) PATTERN — a Gabor edge bank → per-orientation phase gives a MEANINGFUL visual
      signature: `circular_similarity` separates similar line-patterns from different
      ones. The visual analog of the cochlear «дом/дым близко, дом/электрон далеко» check.

  (2) MOVEMENT — motion = surprise through the EXISTING appraisal apparatus: a static
      frame vs a shifted one fed to `precision_weighted_surprise` gives ~0 on static,
      growing with motion. No new FramePredictor/MotionAsForce — the active-inference
      engine is already there.

If both hold, vision = adapter (Gabor retina) + reuse (everything else). If Gabor-phases
don't resonate meaningfully, the diagnosis lands BEFORE the big code (probe-first).
Synthetic oriented gratings only — controlled, like the cochlear probe. The retina here
is a throwaway prototype of adapters/phase_visual.py; the point is whether its OUTPUT
plays with the substrate's existing primitives.

Run: PYTHONIOENCODING=utf-8 python scripts/vision_resonance_probe.py
"""
# ⊗ Заглушка старого банка (`RetinalPhaseAdapter`) снята 08-28 вместе с ним: она создавалась и не читалась.
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows cp1251 console → utf-8
except Exception:
    pass

import numpy as np

from core.phase_memory import circular_similarity        # reuse — substrate's phase metric
from core.appraisal import precision_weighted_surprise   # reuse — active-inference surprise

_retina = RetinalPhaseAdapter()


def retinal_phase(img: np.ndarray) -> np.ndarray:
    """Image → visual phase signature, via the real adapter (Gabor→per-orientation phase)."""
    return _retina.encode(img)


# --- synthetic stimuli (controlled, no external files) ----------------------------
def grating(orientation_deg: float, size: int = 64, period: float = 8.0, phase: float = 0.0):
    """Oriented sine grating — a field of parallel lines at a given angle."""
    y, x = np.mgrid[0:size, 0:size]
    t = np.deg2rad(orientation_deg)
    proj = x * np.cos(t) + y * np.sin(t)
    return np.sin(2 * np.pi * proj / period + phase)


def _surprise(prev: np.ndarray, cur: np.ndarray, focus: float = 0.5) -> float:
    """Frame-to-frame surprise via the substrate's own active-inference function.
    prox = phase resonance between consecutive visual signatures; high prox → low surprise."""
    prox = circular_similarity(prev, cur)
    return precision_weighted_surprise(prox_global=prox, prox_context=prox, focus=focus)


def main() -> None:
    print("=== Vision resonance probe (Gabor→phase vs substrate primitives) ===\n")

    vert = grating(0)
    vert_shift1 = grating(0, phase=2 * np.pi * 1 / 8)     # same lines, 1px shift (motion)
    vert_shift_half = grating(0, phase=np.pi)             # same lines, half-period shift
    horiz = grating(90)
    diag = grating(45)

    p_vert = retinal_phase(vert)
    sigs = {
        "vert (identity)":   retinal_phase(vert),
        "vert shifted 1px":  retinal_phase(vert_shift1),
        "vert shifted ½":    retinal_phase(vert_shift_half),
        "horizontal (90°)":  retinal_phase(horiz),
        "diagonal (45°)":    retinal_phase(diag),
    }

    print("[1] PATTERN — circular_similarity(vert, X):")
    res = {}
    for name, sig in sigs.items():
        res[name] = circular_similarity(p_vert, sig)
        print(f"    vert ~ {name:<18} {res[name]:+.3f}")
    same = res["vert (identity)"]
    cross = max(res["horizontal (90°)"], res["diagonal (45°)"])
    pat_pass = (same - cross) > 0.3
    print(f"    → orientation separates (identity {same:+.3f} vs cross-orient {cross:+.3f}, "
          f"gap {same - cross:+.3f}): {'PASS' if pat_pass else 'FAIL'}\n")

    print("[2] MOVEMENT — precision_weighted_surprise(frame, next):")
    s_static = _surprise(p_vert, retinal_phase(vert))
    s_small = _surprise(p_vert, retinal_phase(vert_shift1))
    s_big = _surprise(p_vert, retinal_phase(vert_shift_half))
    s_orient = _surprise(p_vert, retinal_phase(horiz))
    print(f"    static  (frame → same frame):   surprise {s_static:.3f}   (want ~0)")
    print(f"    motion  (1px shift):            surprise {s_small:.3f}")
    print(f"    motion  (½-period shift):       surprise {s_big:.3f}")
    print(f"    scene-cut (→ orthogonal lines): surprise {s_orient:.3f}   (biggest jolt)")
    mov_pass = s_static < 0.05 and s_big > s_small >= s_static and s_orient >= s_big
    print(f"    → static≈0, motion grows, cut biggest: {'PASS' if mov_pass else 'FAIL'}\n")

    verdict = pat_pass and mov_pass
    print("=== VERDICT ===")
    print(f"  Gabor→phase resonates like audio/text:  {'YES' if pat_pass else 'NO'}")
    print(f"  Motion = surprise via existing engine:  {'YES' if mov_pass else 'NO'}")
    print(f"  → vision = adapter + reuse hypothesis:  {'SUPPORTED' if verdict else 'NEEDS WORK'}")


if __name__ == "__main__":
    main()
