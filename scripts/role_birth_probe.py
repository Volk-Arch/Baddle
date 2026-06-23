"""role_birth_probe — can the role ЦЕНТР be born WAVE-only, no LLM? (associative hub via Hebbian co-occurrence)

Igor 2026-06-23. Instead of an externally-given atomic role (analogy_rolefiller_probe) or an LLM label —
can the role EMERGE as a Hopfield HUB that fillers STICK to through co-occurrence? Reading «ядро в ЦЕНТРЕ
атома», «солнце в ЦЕНТРЕ системы» makes filler+«центр» co-active → `W += zz†` binds them → repetition
deepens the basin. The role = the hub; the cross-domain centres (ядро/солнце/отец) get pulled in.

Built on belief_core's own Hopfield (`plant_node` = `W += zz†`, `_settle` = gradient descent). Co-occurrence
of X and «центр» is planted as the superposed pattern `superpose(X, центр)` (both active in one episode);
re-planting the same pattern is the REPEAT that deepens it.

Three reads:
  A. STICK (gradual) — does assoc(filler→центр) = circ(settle(filler), центр) GROW with repeats?
  B. GATHER — do the cross-domain centres (ядро/солнце/отец, emb-far ~0.26) end up in ONE basin
     (settle(ядро) close to settle(солнце))? — i.e. does the hub overcome semantic distance?
  C. ANALOGY — after birth, is ядро closer to солнце (both centres) than to электрон (its own periphery)?

Verdict: A+B → the role is born wave-only as an associative hub (no LLM, no space — just word + repeat).
"""
from __future__ import annotations

import os
import sys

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

TWO_PI = 2 * np.pi

CENTERS = {"atom": "атомное ядро", "solar": "солнце", "family": "глава семьи"}
PERIPH = {"atom": "электрон", "solar": "планета", "family": "ребёнок"}


def _superpose(a, b):
    return np.angle(np.exp(1j * a) + np.exp(1j * b)) % TWO_PI


def _circ(a, b):
    return float(np.cos(np.asarray(a) - np.asarray(b)).mean())


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    bc = rt.substrate.belief_core
    print(f"encoder: {type(enc).__name__}, dim {bc.n}\n", flush=True)

    def proj(w):
        return np.asarray(bc._project(np.asarray(enc.encode(w), dtype=float)), dtype=float)

    ph = {}
    for w in list(CENTERS.values()) + list(PERIPH.values()) + ["центр", "периферия"]:
        ph[w] = proj(w)

    def assoc_center(word):  # how far `word` settles toward «центр»
        return _circ(bc._settle(ph[word].copy() % TWO_PI, 60), ph["центр"])

    centers = list(CENTERS.values())
    # baseline: emb-distance between cross-domain centres + their pull toward «центр» (untrained)
    bc.reset()
    base_pull = np.mean([assoc_center(c) for c in centers])
    base_gather = np.mean([_circ(bc._settle(ph[centers[i]].copy(), 60),
                                 bc._settle(ph[centers[j]].copy(), 60))
                           for i in range(len(centers)) for j in range(i + 1, len(centers))])
    print(f"baseline (no training): centre→«центр» pull {base_pull:+.3f} · cross-centre gather {base_gather:+.3f}")

    # ── A. STICK: plant co-occurrence (X ⊕ центр) repeatedly, watch the pull grow ──
    print("\n── A. STICK — assoc(centre → «центр») grows with co-occurrence repeats ──")
    print(f"   {'repeats':>8}  " + "  ".join(f"{list(CENTERS)[i][:6]:>7}" for i in range(len(centers))) + "   mean")
    for reps in (0, 1, 2, 4, 8):
        bc.reset()
        for _ in range(reps):
            for dom, c in CENTERS.items():
                bc.plant_node(f"co_{dom}", _superpose(ph[c], ph["центр"]))     # «X в ЦЕНТРЕ»
                bc.plant_node(f"cp_{dom}", _superpose(ph[PERIPH[dom]], ph["периферия"]))  # «Y на ПЕРИФЕРИИ»
        pulls = [assoc_center(c) for c in centers]
        print(f"   {reps:>8}  " + "  ".join(f"{p:>7.3f}" for p in pulls) + f"   {np.mean(pulls):+.3f}")

    # ── B. GATHER: are the cross-domain centres now in ONE basin? ──
    settled = {c: bc._settle(ph[c].copy() % TWO_PI, 60) for c in centers}
    gather = np.mean([_circ(settled[centers[i]], settled[centers[j]])
                      for i in range(len(centers)) for j in range(i + 1, len(centers))])
    print(f"\n── B. GATHER — cross-domain centres in one basin? {gather:+.3f} (baseline {base_gather:+.3f})")

    # ── C. ANALOGY: ядро closer to солнце (both centres) than to its own электрон (periphery)? ──
    print("\n── C. ANALOGY — settled centre ↔ another centre vs ↔ its own periphery ──")
    okC = 0
    for dom in CENTERS:
        c, p = CENTERS[dom], PERIPH[dom]
        other_c = [CENTERS[d] for d in CENTERS if d != dom][0]
        to_center = _circ(settled[c], settle_o := bc._settle(ph[other_c].copy(), 60))
        to_periph = _circ(settled[c], bc._settle(ph[p].copy(), 60))
        ok = to_center > to_periph
        okC += ok
        print(f"   {dom:>6}: {c[:10]:<10} →other-centre {to_center:+.3f}  →own-periphery {to_periph:+.3f}  "
              f"{'OK' if ok else 'XX'}")

    print("\n── verdict ──")
    stick = np.mean([assoc_center(c) for c in centers]) - base_pull
    print(f"   A stick (pull grew): Δ{stick:+.3f}  {'OK' if stick > 0.10 else 'weak'}")
    print(f"   B gather (one basin): {gather:+.3f} vs base {base_gather:+.3f}  "
          f"{'OK' if gather > base_gather + 0.10 else 'weak'}")
    print(f"   C analogy (centre~centre > centre~periphery): {okC}/{len(CENTERS)}")
    born = stick > 0.10 and gather > base_gather + 0.10
    print("\n   verdict: " + ("ROLE BORN wave-only — fillers stick to the hub, cross-domain centres gather, "
                              "no LLM needed (word + repeat)." if born else
                              "hub too weak vs semantic distance — role-birth needs more than co-occurrence "
                              "(explicit atomic role, or spatial/visual input)."))


if __name__ == "__main__":
    main()
