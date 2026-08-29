"""vision_binding_probe — does the cortex BIND a visual channel to a semantic one?

The heart of the paradigm: vision must not be an isolated pattern-matcher. If a visual
pattern co-occurs with a meaning (показал огонь + сказал «огонь»), cross-time STDP in
`cortical_resonator` should LINK the visual channels to the semantic ones — so that LATER
the visual pattern ALONE pulls the meaning's cortical pattern (огонь-картинка → «огонь»).

Reuses core/cortical_resonator unchanged (new code = zero). Synthetic phase signatures per
modality — the Gabor retina carries identity on its own, established separately; this isolates
the CORTICAL binding mechanism (same machinery that already binds text⊕audio⊕body).

Probe-first: it can say NO. If visual-only recall lands no closer to its bound meaning than
to a foil, binding fails and we learn it BEFORE wiring a slot into the live runtime.

Run: python scripts/vision_binding_probe.py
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

from core.cortical_resonator import CorticalResonator

VIS, SEM, TIME = 8, 8, 3
N_INPUT = VIS + SEM

_rng = np.random.default_rng(7)


def sig(n: int) -> np.ndarray:
    """A fixed synthetic phase signature for one modality-pattern."""
    return _rng.uniform(0, 2 * np.pi, n)


visual_fire, visual_water = sig(VIS), sig(VIS)
sem_fire, sem_water = sig(SEM), sig(SEM)
time_ph = sig(TIME)
SILENT_V = np.zeros(VIS)   # silent modality (subtractive: zero channel = no inhibition)
SILENT_S = np.zeros(SEM)


def frame(vis: np.ndarray, sem: np.ndarray) -> np.ndarray:
    return np.concatenate([vis, sem, time_ph])


def phase_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Circular distance between two phase signatures ∈ [0,2]; 0 = identical."""
    return float(np.mean(1.0 - np.cos(a - b)))


def settle(cx: CorticalResonator, vis: np.ndarray, sem: np.ndarray, n: int = 10) -> np.ndarray:
    """Fresh settle in the learned landscape: re-init operating phases (W kept), run n ticks,
    return the attractor signature (sorted phases — rotation-invariant)."""
    cx.phases = np.random.default_rng(1).uniform(0, 2 * np.pi, cx.n_units)
    cx.activation = cx.baseline_activation.copy()
    cx.prev_phases = cx.phases.copy()
    cx.prev_channel_phases = np.zeros(cx.n_channels)
    cx._first_step = True
    for _ in range(n):
        cx.step(frame(vis, sem))
    return cx.attractor_signature()


def bound_closer(cx: CorticalResonator, vis: np.ndarray, sem_match: np.ndarray,
                 sem_foil: np.ndarray) -> tuple[float, float]:
    """visual-only recall vs the meaning's own pattern (match) and a foil meaning."""
    vis_only = settle(cx, vis, SILENT_S)
    meaning_match = settle(cx, SILENT_V, sem_match)
    meaning_foil = settle(cx, SILENT_V, sem_foil)
    return phase_dist(vis_only, meaning_match), phase_dist(vis_only, meaning_foil)


def main() -> None:
    print("=== Vision binding probe (cortex links visual ⊕ semantic) ===\n")
    cx = CorticalResonator(n_units=64, n_input_channels=N_INPUT, n_time_channels=TIME,
                           subtractive=True, seed=42)

    # baseline (before learning) — visual-only should be ~equidistant to both meanings
    d_fm0, d_ff0 = bound_closer(cx, visual_fire, sem_fire, sem_water)
    print(f"[before] visual_fire → fire-meaning {d_fm0:.3f}  vs  water-meaning {d_ff0:.3f}"
          f"   (gap {d_ff0 - d_fm0:+.3f}, expect ~0)")

    # train: the two cross-modal pairings co-occur, interleaved
    for _ in range(120):
        cx.step(frame(visual_fire, sem_fire))
        cx.step(frame(visual_water, sem_water))

    # test: does visual ALONE pull its bound meaning closer than the foil?
    d_fm, d_ff = bound_closer(cx, visual_fire, sem_fire, sem_water)
    d_wm, d_wf = bound_closer(cx, visual_water, sem_water, sem_fire)
    print(f"[after ] visual_fire  → fire-meaning  {d_fm:.3f}  vs  water-meaning {d_ff:.3f}"
          f"   (gap {d_ff - d_fm:+.3f}, want > 0)")
    print(f"[after ] visual_water → water-meaning {d_wm:.3f}  vs  fire-meaning  {d_wf:.3f}"
          f"   (gap {d_wf - d_wm:+.3f}, want > 0)")

    fire_bound = d_fm < d_ff
    water_bound = d_wm < d_wf
    print()
    print("=== VERDICT ===")
    print(f"  visual_fire  pulls fire-meaning closer:  {'YES' if fire_bound else 'NO'}")
    print(f"  visual_water pulls water-meaning closer: {'YES' if water_bound else 'NO'}")
    print(f"  → cross-modal binding via cortical STDP:  "
          f"{'SUPPORTED' if (fire_bound and water_bound) else 'NEEDS WORK'}")


if __name__ == "__main__":
    main()
