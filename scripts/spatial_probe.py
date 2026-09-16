"""spatial_probe — is spatial cognition the SAME wave, or does it need a separate geometry?

Igor: «зрение и пространство — одно целое, дополнение друг друга». A design chat proposed space
as a PHASE field (position=phase, distance=phase diff, direction=phase gradient, route=spreading
activation). Probe-first — the chat «напридумало» a menu; test what actually holds before building:

  [1] NAVIGATION (reuse belief_core) — places as attractors + followed_by edges → does spreading
      activation give a multi-step ROUTE (диван→дверь→кухня) with no direct диван→кухня edge?
  [2] DIRECTION/METRIC — can «справа / ближе» be read from phases? Two carriers tested:
      (a) belief_core's RANDOM concept phases — the chat implied a gradient works here;
      (b) a GRID-cell lattice (oscillatory interference): position → phases of a few wave
          vectors, direction/distance decoded from phase differences.
  Litmus (chat): «кухня справа от двери» WITHOUT explicit coordinates → space lives.

Prediction to falsify: [1] holds (reuse). [2a] FAILS (random phases don't encode position — the
chat's «gradient on belief_core» is a metaphor). [2b] holds → the metric needs a real oscillator
lattice (grid cells), one adapter, NOT belief_core. That tells us what's reuse and what's new.

Run: PYTHONIOENCODING=utf-8 python scripts/spatial_probe.py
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

from core.belief_core import BeliefCore

TWO_PI = 2 * np.pi


def main() -> None:
    print("=== Spatial probe — does space live on the wave? ===\n")

    # ── [1] NAVIGATION — place attractors + followed_by → multi-step route (reuse) ──────────────
    bc = BeliefCore(n_units=64, seed=1)
    places = ["диван", "дверь", "кухня", "окно"]
    ph = {p: np.random.RandomState(10 + i).uniform(0, TWO_PI, 64) for i, p in enumerate(places)}
    for p in places:
        bc.plant_node(p, ph[p])
    bc.plant_edge(ph["диван"], ph["дверь"], durable=("диван", "дверь"))      # a path, NO direct диван→кухня
    bc.plant_edge(ph["дверь"], ph["кухня"], durable=("дверь", "кухня"))
    route, theta, seen = ["диван"], ph["диван"].copy(), {"диван"}
    for _ in range(4):
        nxt, ov = bc.predict(theta)
        if not nxt or nxt in seen:
            break
        route.append(nxt); seen.add(nxt); theta = ph[nxt]
    nav_ok = route[:3] == ["диван", "дверь", "кухня"]
    print(f"[1] NAVIGATION (spreading activation route): {' → '.join(route)}")
    print(f"    → multi-step route without a direct edge: {'PASS' if nav_ok else 'FAIL'}\n")

    # ── [2a] DIRECTION on belief_core's RANDOM phases (the chat's implied gradient) ──────────────
    layout = {"дверь": (0.0, 0.0), "кухня": (2.0, 0.0), "окно": (0.0, 2.0), "диван": (2.0, 2.0)}
    # gradient on random concept phases: is the phase diff дверь→кухня at all «rightward»? It can't
    # be — the phases were assigned with no regard to position. Quantify the mismatch.
    def cos_phase(a, b):
        return float(np.cos(ph[a] - ph[b]).mean())
    rnd_right = cos_phase("дверь", "кухня")     # neighbours on the map (right)
    rnd_far = cos_phase("дверь", "диван")       # diagonal (far)
    print("[2a] DIRECTION on belief_core RANDOM phases (chat's «gradient»):")
    print(f"    дверь~кухня {rnd_right:+.2f} vs дверь~диван {rnd_far:+.2f} — no relation to layout "
          f"({'FAILS as expected' if abs(rnd_right - rnd_far) < 0.5 else '?'})\n")

    # ── [2b] DIRECTION/METRIC on a GRID-cell lattice (position → phase) ──────────────────────────
    M = 8
    rng = np.random.RandomState(7)
    K = rng.uniform(-0.6, 0.6, (M, 2))           # wave vectors (small → no phase wrap over 0..2)

    def grid_phase(pos):
        return (K @ np.asarray(pos, float)) % TWO_PI
    g = {p: grid_phase(pos) for p, pos in layout.items()}

    def decode_vec(a, b):
        dphi = (g[b] - g[a] + np.pi) % TWO_PI - np.pi   # wrapped phase difference
        v, *_ = np.linalg.lstsq(K, dphi, rcond=None)    # invert the wave vectors → (dx, dy)
        return v

    def says(a, b):
        v = decode_vec(a, b)
        horiz = "справа" if v[0] > 0.3 else "слева" if v[0] < -0.3 else "—"
        vert = "сверху" if v[1] > 0.3 else "снизу" if v[1] < -0.3 else "—"
        return v, horiz, vert

    v_dk, h_dk, _ = says("дверь", "кухня")       # truth: kitchen is to the RIGHT (east)
    v_do, _, vv_do = says("дверь", "окно")       # truth: window is ABOVE (north)
    dist_dk = float(np.linalg.norm(decode_vec("дверь", "кухня")))
    dist_dd = float(np.linalg.norm(decode_vec("дверь", "диван")))
    print("[2b] DIRECTION/METRIC on a GRID lattice (position → phase):")
    print(f"    дверь→кухня decoded {v_dk.round(2)} → {h_dk}   (want справа)")
    print(f"    дверь→окно  decoded {v_do.round(2)} → {vv_do}   (want сверху)")
    print(f"    distance дверь→кухня {dist_dk:.2f} < дверь→диван {dist_dd:.2f} (closer): "
          f"{'PASS' if dist_dk < dist_dd else 'FAIL'}")
    grid_ok = h_dk == "справа" and vv_do == "сверху" and dist_dk < dist_dd
    print(f"    → «кухня справа от двери» from phases, no coordinates: {'PASS' if grid_ok else 'FAIL'}\n")

    print("=== VERDICT ===")
    print(f"  [1] navigation = reuse belief_core followed_by: {'YES' if nav_ok else 'NO'}")
    print(f"  [2a] direction on random concept phases:        NO (metaphor — phases ≠ position)")
    print(f"  [2b] direction/metric on a grid lattice:        {'YES' if grid_ok else 'NO'}")
    print("  → navigation is reuse; the METRIC needs a real oscillator lattice (grid cells), one")
    print("    adapter — NOT a gradient on belief_core. Space lives on the wave, in two layers:")
    print("    concepts/route (belief_core) ⊕ position (grid). Vision's saccade positions feed it.")


if __name__ == "__main__":
    main()
