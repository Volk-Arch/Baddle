"""chunk_hebb_probe — should forming a chunk pull its MEMBERS together (Hebbian clustering)?

Igor 07-23 #2: creating a chunk-of-chunks should, by Hebb, bring what's inside it CLOSER —
natural clustering. Many views of «А» stored in one chunk should sit near each other. Today they
DON'T: `_chunk_aged` keeps `member_phases = [ph.copy() …]` verbatim for unfold; only the
SUPERPOSITION (the chunk) is planted as an attractor, the members never migrate.

This is the ART / categorical-perception move (the perceptual magnet: category learning compresses
within-category variance). It is the COMPLEMENT to the dentate: the dentate SEPARATES categories
(between), Hebbian attraction TIGHTENS within. So the honest question, before wiring it anywhere,
is whether migrating members toward their prototype:
  · TIGHTENS within a cluster (the point),
  · SHARPENS the chunk — the superposition is less «муть» when members sit closer,
  · without COLLAPSING them (unfold must still return DISTINCT members),
  · and without harming BETWEEN-cluster separation (А must stay apart from Б).

⚠ Today's object-identity finding warns the order matters: on ALREADY-collapsed inputs Hebb makes
it worse. So this tests on DISCRIMINABLE clusters (the regime where the dentate has done its job),
which is where the tightening is supposed to help.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/chunk_hebb_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

TWO_PI = 2 * np.pi


def cdist(a, b):
    """Mean circular distance between two phase vectors ∈ [0, π]."""
    return float(np.abs(np.angle(np.exp(1j * (a - b)))).mean())


def prototype(members):
    """The chunk = circular mean (superposition angle) of its members."""
    return np.angle(np.sum([np.exp(1j * m) for m in members], axis=0)) % TWO_PI


def within_spread(members):
    p = prototype(members)
    return float(np.mean([cdist(m, p) for m in members]))


def recognises(members, query):
    """How strongly the chunk prototype resonates a query (cos-sim of the superposition)."""
    p = prototype(members)
    return float(np.cos(query - p).mean())


def hebb_migrate(members, lr):
    """Pull each member a step toward the prototype — Hebbian within-cluster attraction."""
    p = prototype(members)
    out = []
    for m in members:
        d = np.angle(np.exp(1j * (p - m)))          # shortest arc toward the prototype
        out.append((m + lr * d) % TWO_PI)
    return out


def main():
    rng = np.random.default_rng(7)
    n = 64
    JIT = 0.6                                        # within-cluster jitter (views of one letter vary)
    centres = [rng.uniform(0, TWO_PI, n) for _ in range(3)]     # three DISCRIMINABLE categories
    clusters = [[(c + rng.normal(0, JIT, n)) % TWO_PI for _ in range(6)] for c in centres]

    def snapshot(cls):
        w = float(np.mean([within_spread(m) for m in cls]))
        protos = [prototype(m) for m in cls]
        between = float(np.min([cdist(protos[i], protos[j])
                                for i in range(len(protos)) for j in range(i + 1, len(protos))]))
        # recognition margin: a held-out member of cluster 0 vs the WRONG chunk
        held = (centres[0] + rng.normal(0, JIT, n)) % TWO_PI
        own = recognises(cls[0], held)
        other = max(recognises(cls[k], held) for k in (1, 2))
        # unfold distinctness: members still tell apart (mean pairwise dist within cluster 0)
        m0 = cls[0]
        distinct = float(np.mean([cdist(m0[i], m0[j])
                                  for i in range(len(m0)) for j in range(i + 1, len(m0))]))
        return w, between, own - other, distinct

    w0, b0, marg0, dist0 = snapshot(clusters)
    print("=== BEFORE Hebb (members stored verbatim, as today) ===")
    print(f"   within-cluster spread : {w0:.3f}  (want ↓ — tighter)")
    print(f"   between-cluster sep   : {b0:.3f}  (want held — А apart from Б)")
    print(f"   recognition margin    : {marg0:+.3f}  (own − wrong chunk)")
    print(f"   member distinctness   : {dist0:.3f}  (want > 0 — unfold returns DISTINCT members)\n")

    # a few consolidation steps (this is the slow «ночью категории тянутся», not per-frame)
    migr = [list(c) for c in clusters]
    for _ in range(3):
        migr = [hebb_migrate(c, lr=0.3) for c in migr]
    w1, b1, marg1, dist1 = snapshot(migr)
    print("=== AFTER Hebb (members migrated toward their prototype, lr=0.3 ×3) ===")
    print(f"   within-cluster spread : {w1:.3f}  ({'↓ tighter' if w1 < w0 else '↑ worse'})")
    print(f"   between-cluster sep   : {b1:.3f}  ({'held' if b1 >= b0 - 0.05 else '↓ HARMED'})")
    print(f"   recognition margin    : {marg1:+.3f}  ({'↑' if marg1 >= marg0 else '↓'})")
    print(f"   member distinctness   : {dist1:.3f}  ({'preserved' if dist1 > 0.15 else '⚠ COLLAPSED'})\n")

    tighter = w1 < w0 - 0.02
    sep_held = b1 >= b0 - 0.05
    sharper = marg1 >= marg0 - 0.02
    not_collapsed = dist1 > 0.15
    print("=== verdict ===")
    print(f"   tighter within: {'✓' if tighter else '✗'} · separation held: {'✓' if sep_held else '✗'} · "
          f"sharper/equal recognition: {'✓' if sharper else '✗'} · unfold survives: {'✓' if not_collapsed else '✗'}")
    ok = tighter and sep_held and sharper and not_collapsed
    if ok:
        print("  ⊙ Hebbian member-migration TIGHTENS the category without collapsing it — worth wiring")
        print("    into consolidation (slow, REM-side), AFTER the dentate separates. It sharpens the")
        print("    chunk (less «усреднение → муть») and keeps unfold to distinct members.")
    else:
        print("  ⊗ The migration hurts something (collapse / lost separation / no gain) — not free.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
