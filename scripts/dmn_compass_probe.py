"""dmn_compass_probe — does the idle DMN drift PREFER a dense/charged theme (an epistemic compass)?

The other-AI question (relayed by Igor 2026-06-23): does baddle start to favour one theme not because it
was asked, but because that theme's «well» pulls the drift harder? If yes, the geometry of the surface is
already working as an epistemic compass.

What carries the compass (proven by reading the code, this session):
  · NOT belief_core well-depth — `_load_belief_window` RESETS the wave in solitude (clean causal window).
  · NOT snapshot `weight` / valence-magnitude — `score_state_resonant` scores ONLY phase_proximity of the
    state-signatures; weight (merge frequency) is ignored, valence enters only AS the affect dims OF the
    signature.
  So the only thing that can pull the drift is FELT-RESONANCE density: a theme lived many times in a similar
  mood forms a DENSE cluster of state-stamped snapshots in affect-space, and associative momentum
  (daydream_probe: surfacing A pulls the state toward A's neighbourhood) then keeps the walk there longer.

This probe plants a DENSE region and a SPARSE region EQUIDISTANT from a neutral start (so neither is closer),
runs the resonance-walk, and measures dwell-time. A pull toward DENSE = the surface works as a compass.

Run: python scripts/dmn_compass_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from core.phase_memory import phase_proximity  # noqa: E402
from process.search_memory import felt_resonance_weights, score_state_resonant  # noqa: E402
from process.spontaneous import spontaneous_recall  # noqa: E402

TWO_PI = 2 * np.pi


def _plant(rt, center, n, spread, valence, tag):
    """Plant `n` distinct state-stamped snapshots around `center` (an affect-space region). merge=False so a
    dense cluster stays as MANY points (not folded into one weighted snapshot — weight isn't scored anyway)."""
    mem = rt.substrate.phase_memory
    rng = np.random.RandomState(abs(hash(tag)) % (2**31))
    for i in range(n):
        sig = (center + rng.normal(0, spread, size=center.shape)) % TWO_PI
        mem.add(np.asarray(sig, dtype=float), ts=rt.loop.ts + i,
                context={"text": f"{tag} memory {i}", "valence": valence,
                         "state_phases": [float(x) for x in sig], "source": "probe"},
                merge=False)


def _region(sig, dense_c, sparse_c, w):
    """Which region a signature is nearer (by the same felt metric the drift uses)."""
    d = float(phase_proximity(sig, dense_c, weights=w))
    s = float(phase_proximity(sig, sparse_c, weights=w))
    return "DENSE" if d >= s else "SPARSE"


def main() -> None:
    rt = Runtime(auto_load=False)
    try:
        rt.hrv_sim.enabled = False
    except Exception:
        pass
    rt.tick(3)

    q0 = np.asarray(rt._state_phase_signature(), dtype=float)
    w = felt_resonance_weights(int(q0.shape[0]))
    # Two regions, EQUIDISTANT from q0 in orthogonal-ish directions (so neither starts closer).
    d_dir = np.zeros_like(q0); d_dir[0] = 1.0; d_dir[2] = 1.0
    s_dir = np.zeros_like(q0); s_dir[1] = 1.0; s_dir[3] = 1.0
    OFFSET = 1.4
    dense_c = (q0 + OFFSET * d_dir) % TWO_PI
    sparse_c = (q0 + OFFSET * s_dir) % TWO_PI

    # DENSE = a theme lived MANY times in a charged mood; SPARSE = a theme barely lived.
    _plant(rt, dense_c, n=12, spread=0.18, valence=0.8, tag="dense")
    _plant(rt, sparse_c, n=3, spread=0.18, valence=0.2, tag="sparse")

    # Sanity: from the neutral start the two regions resonate ~equally (no head start).
    p_dense0 = float(phase_proximity(q0, dense_c, weights=w))
    p_sparse0 = float(phase_proximity(q0, sparse_c, weights=w))
    print(f"start resonance — DENSE {p_dense0:+.3f} · SPARSE {p_sparse0:+.3f} "
          f"(Δ {abs(p_dense0 - p_sparse0):.3f}, should be small = fair start)")

    # ── the resonance-walk: surface the most-resonant memory, drift toward it, repeat ──
    STEPS = 50
    dwell = {"DENSE": 0, "SPARSE": 0, "—": 0}
    fired = 0
    for _ in range(STEPS):
        cur = np.asarray(rt._state_phase_signature(), dtype=float)
        em = spontaneous_recall(rt)                      # the REAL DMN gate (z>2σ outlier), may be None
        if em is None:                                   # no sharp outlier this tick — take the top resonant
            scored = score_state_resonant(rt, cur, w, exclude_sources={"voice"})
            if scored:
                prox, snap = scored[0]
                ctx = snap.context or {}
                em = {"text": ctx.get("text", ""), "z": 2.0,
                      "valence": float(ctx.get("valence", 0.0)),
                      "state_phases": ctx.get("state_phases")}
        if em and em.get("state_phases"):
            fired += 1
            reg = _region(np.asarray(em["state_phases"], dtype=float), dense_c, sparse_c, w)
            dwell[reg] += 1
            try:
                rt._daydream_drift(em)                   # associative momentum → state moves toward it
            except Exception:
                pass
        else:
            dwell["—"] += 1
        rt.tick(1)

    print(f"\nwalk over {STEPS} steps ({fired} surfaced):")
    print(f"   dwell DENSE  : {dwell['DENSE']:>3}")
    print(f"   dwell SPARSE : {dwell['SPARSE']:>3}")
    print(f"   (idle/none)  : {dwell['—']:>3}")

    fair_start = abs(p_dense0 - p_sparse0) < 0.15
    pulls_dense = dwell["DENSE"] > 2 * max(1, dwell["SPARSE"])
    print(f"\n   fair start (Δ<0.15)            : {'OK' if fair_start else 'XX'}")
    print(f"   drift pulled to DENSE (>2×)    : {'OK' if pulls_dense else 'XX'}")
    print("\n   verdict:", "COMPASS — density pulls the drift, geometry works as epistemic compass"
          if (fair_start and pulls_dense) else "no clear pull — compass NOT carried by density alone")


if __name__ == "__main__":
    main()
