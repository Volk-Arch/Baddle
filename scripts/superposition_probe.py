"""superposition_probe — the «last piece»: wave-algebra composition over phase concepts.

Igor 2026 (the wave-superposition chat): belief_core already plants concepts as phase attractors
(Hopfield-in-Kuramoto). This probes the COMPOSITION operations added on top — the shift from «resonate
with the lived» to «create the new»:

  A. SUPERPOSE — A and B both ACTIVE at once: decode(superpose(A,B)) names BOTH (interference pattern).
  B. BIND      — A⊛B is a NEW concept resembling NEITHER parent (circular convolution = metaphor).
  C. UNBIND    — recover A from C=A⊛B with B's inverse: decode names A again («развязал метафору»).
  D. ORTHOGONAL— bind ≠ superpose: fusing two concepts is a DIFFERENT operation from holding both.
  E. DISTINCT  — A⊛B ≠ A⊛C: different compositions are different new concepts (it carries the relation).

This is the mechanic + its proof. Weaving bind into the wave DRIFT (so metaphor EMERGES at rest, not
from an external composer / not from the graph-side REM) is the next step.

Run:  python scripts/superposition_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")   # offline — this is phase algebra, no LLM
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

CONCEPTS = ["огонь", "идея", "вода", "дом", "свобода", "одиночество"]


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    # Plant concepts as phase patterns directly — the composition ops are phase ALGEBRA, independent of
    # where the phases came from (no embedder needed). Distinct concepts = distinct random phase patterns,
    # exactly what _project produces from distinct embeddings.
    import numpy as _np
    rng = _np.random.default_rng(7)
    for w in CONCEPTS:
        bc.plant_node(w, rng.uniform(0.0, 2 * _np.pi, bc.n))

    def ov(phases, key):
        return float(np.cos(np.asarray(phases) - bc._nodes[key]).mean())

    fails = []

    # ── A. superposition — both concepts present ──
    print("=== A. superpose(огонь, идея) → both ACTIVE ===")
    sp, amp = bc.superpose(["огонь", "идея"])
    o_fire, o_idea = ov(sp, "огонь"), ov(sp, "идея")
    # both parents should out-rank an unrelated concept (substrate-relative, not a magic floor)
    o_other = max(ov(sp, "вода"), ov(sp, "дом"))
    both = o_fire > o_other and o_idea > o_other
    print(f"   overlap огонь={o_fire:.3f} идея={o_idea:.3f}  vs other={o_other:.3f}   {_ok(both)}")
    print(f"   amplitude range [{amp.min():.2f}, {amp.max():.2f}] (destructive↔constructive nodes)")
    if not both:
        fails.append("A: superposition didn't keep both concepts above the background")

    # ── B. bind — a NEW concept, resembling neither parent ──
    print("\n=== B. bind(огонь, идея) → a NEW concept (neither parent) ===")
    C = bc.bind("огонь", "идея")
    cA, cB = ov(C, "огонь"), ov(C, "идея")
    # the bound pattern should resemble the parents MUCH less than superposition does
    new = abs(cA) < o_fire * 0.6 and abs(cB) < o_idea * 0.6
    print(f"   overlap C↔огонь={cA:.3f}  C↔идея={cB:.3f}   (superpose had {o_fire:.3f}/{o_idea:.3f})   {_ok(new)}")
    if not new:
        fails.append("B: bound concept still resembles its parents (not a new thing)")

    # ── C. unbind — recover a parent from the composition ──
    print("\n=== C. unbind(C, идея) → recovers огонь ===")
    rec = bc.unbind(C, "идея")
    r_fire = ov(rec, "огонь")
    recovered = r_fire > cA + 0.1 and bc.decode(rec, bar=0.0).get("огонь") == round(r_fire, 3)
    top = max(bc.decode(rec, bar=-1.0).items(), key=lambda t: t[1]) if bc.decode(rec, bar=-1.0) else (None, 0)
    print(f"   overlap recovered↔огонь={r_fire:.3f}  (bound was {cA:.3f})  top decode={top}   {_ok(r_fire > cA + 0.1)}")
    if not (r_fire > cA + 0.1):
        fails.append(f"C: unbind didn't recover огонь (rec {r_fire:.3f} ≤ bound {cA:.3f})")

    # ── D. orthogonality — bind ≠ superpose ──
    print("\n=== D. bind ≠ superpose (fusion vs co-activation) ===")
    diff = float(np.cos(np.asarray(C) - np.asarray(sp)).mean())
    orthogonal = diff < 0.5
    print(f"   overlap bind↔superpose={diff:.3f}   {_ok(orthogonal)}  (a NEW thing, not the same field)")
    if not orthogonal:
        fails.append("D: bind and superpose produced the same pattern (not orthogonal ops)")

    # ── E. distinct compositions ──
    print("\n=== E. огонь⊛идея ≠ огонь⊛вода ===")
    C2 = bc.bind("огонь", "вода")
    sim = float(np.cos(np.asarray(C) - np.asarray(C2)).mean())
    distinct = sim < 0.5
    print(f"   overlap (огонь⊛идея)↔(огонь⊛вода)={sim:.3f}   {_ok(distinct)}  (carries the relation, not just огонь)")
    if not distinct:
        fails.append("E: different bindings collapsed to the same concept")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — wave-algebra composition is broken:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — superpose holds both concepts, bind fuses them into a NEW one, unbind recovers a")
    print("  parent, and the ops are orthogonal + distinct. The wave-algebra «last piece» works.")


if __name__ == "__main__":
    main()
