"""analogy_transfer_probe — does the FHRR phase carry a RELATIONAL offset T? (probe-first for analogy)

Igor 2026-06-23. Relational analogy = transfer of an offset: unbind(A,B)=T (the relation), apply T elsewhere
(word2vec: king−man+woman≈queen). Question before building it on belief_core: does the offset TRANSFER in
OUR phase space? `belief_core._project` is (tanh(R@e)+1)·π — NONLINEAR, so additivity that holds in the
embedding (tanh(R·b)−tanh(R·a) ≠ tanh(R·(b−a))) may NOT survive into the phases.

So measure the SAME thing in two spaces and compare:
  · EMBEDDING (linear) — offset cos within a relation; expect HIGH (word2vec exists) = sanity that the
    relation is even there.
  · PHASE (belief_core, tanh) — offset circular-consistency within a relation; the real question.
Three reads: within-relation offset CONSISTENCY (same T?), cross-relation DISTINCTNESS (gender≠capital),
and TRANSFER (apply a held-out relation's mean offset to A_j → recover B_j?).

Verdict: phase carries T (within high, cross low, transfer works) → relational analogy buildable on FHRR.
Else tanh breaks the offset → the form-carrier is the embedding / a linear projection / the spectrum, not
the tanh phase.

Run (real embedder):  python scripts/analogy_transfer_probe.py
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

RELATIONS = {
    "gender":  [("король", "королева"), ("актёр", "актриса"),
                ("брат", "сестра"), ("мужчина", "женщина")],
    "capital": [("Франция", "Париж"), ("Япония", "Токио"),
                ("Германия", "Берлин"), ("Италия", "Рим")],
}


def _cos(u, v):
    d = (np.linalg.norm(u) * np.linalg.norm(v)) or 1.0
    return float(u @ v) / d


def _circ_cos(pa, pb):
    """Mean cos of phase difference — circular similarity of two phase vectors ∈ [-1,1]."""
    return float(np.cos(np.asarray(pa) - np.asarray(pb)).mean())


def _mean_pairwise(vecs, sim):
    s, n = 0.0, 0
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            s += sim(vecs[i], vecs[j]); n += 1
    return s / max(1, n)


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    bc = rt.substrate.belief_core
    print(f"encoder: {type(enc).__name__}\n", flush=True)

    # encode + project every word once
    emb, ph = {}, {}
    for rel in RELATIONS.values():
        for a, b in rel:
            for w in (a, b):
                if w not in emb:
                    e = np.asarray(enc.encode(w), dtype=float)
                    emb[w] = e
                    ph[w] = np.asarray(bc._project(e), dtype=float)

    # offsets per relation: T = b - a  (embedding: vector; phase: circular diff mod 2π)
    emb_off = {r: [emb[b] - emb[a] for a, b in pairs] for r, pairs in RELATIONS.items()}
    ph_off = {r: [(ph[b] - ph[a]) % TWO_PI for a, b in pairs] for r, pairs in RELATIONS.items()}

    print("── within-relation offset CONSISTENCY (is T the same across pairs?) ──")
    print(f"   {'relation':>10}  {'emb-cos':>8}  {'phase-circ':>10}")
    for r in RELATIONS:
        e_in = _mean_pairwise(emb_off[r], _cos)
        p_in = _mean_pairwise(ph_off[r], _circ_cos)
        print(f"   {r:>10}  {e_in:8.3f}  {p_in:10.3f}")

    print("\n── cross-relation DISTINCTNESS (gender vs capital offsets — should be LOW) ──")
    e_cross = np.mean([_cos(u, v) for u in emb_off["gender"] for v in emb_off["capital"]])
    p_cross = np.mean([_circ_cos(u, v) for u in ph_off["gender"] for v in ph_off["capital"]])
    print(f"   emb-cos {e_cross:.3f}  ·  phase-circ {p_cross:.3f}")

    print("\n── TRANSFER (apply held-out mean offset to A_j → recover B_j?) ──")
    print(f"   {'relation':>10}  {'emb→B':>7} {'rand':>6}  {'phase→B':>8} {'rand':>6}")
    for r, pairs in RELATIONS.items():
        e_hit = e_rnd = p_hit = p_rnd = 0.0
        words = list(emb.keys())
        for j, (a, b) in enumerate(pairs):
            others = [k for k in range(len(pairs)) if k != j]
            T_emb = np.mean([emb_off[r][k] for k in others], axis=0)
            T_ph = np.angle(np.mean([np.exp(1j * ph_off[r][k]) for k in others], axis=0)) % TWO_PI
            pred_e = emb[a] + T_emb
            pred_p = (ph[a] + T_ph) % TWO_PI
            e_hit += _cos(pred_e, emb[b])
            p_hit += _circ_cos(pred_p, ph[b])
            # random baseline: similarity of pred to a RANDOM other word
            rw = words[(j * 7 + 3) % len(words)]
            e_rnd += _cos(pred_e, emb[rw]); p_rnd += _circ_cos(pred_p, ph[rw])
        n = len(pairs)
        print(f"   {r:>10}  {e_hit/n:7.3f} {e_rnd/n:6.3f}  {p_hit/n:8.3f} {p_rnd/n:6.3f}")

    print("\n  read: emb columns should show the relation EXISTS (within-cos high, transfer→B > rand).")
    print("  the VERDICT is the phase columns: if phase-circ within is high, cross low, and phase→B > rand,")
    print("  the tanh projection PRESERVES the offset → relational analogy is buildable on FHRR phases.")
    print("  if phase collapses (within ≈ cross, transfer ≈ rand) → tanh breaks T; carrier ≠ phase offset.")


if __name__ == "__main__":
    main()
