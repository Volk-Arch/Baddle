"""analogy_rolefiller_probe — does FHRR carry relational analogy through EXPLICIT roles? (VSA role-filler)

Igor 2026-06-23. The offset (king−man) died under tanh; the spectrum was a smear. But role-filler is a
DIFFERENT carrier and it stands on already-green `bind`: an ABSTRACT relation = a set of ROLES (ЦЕНТР,
ПЕРИФЕРИЯ) into which fillers are placed (ядро→центр, электрон→периферия). This is Kanerva's «What is the
Dollar of Mexico?» and Igor's «центр-периферия слот». Unlike offset, the role is an explicit atomic anchor,
and `bind`=phase-add / `unbind`=phase-sub are EXACT on FHRR — tanh never enters the role.

Three reads:
  A. EXTRACTION — `unbind(struct, ЦЕНТР)` + cleanup recovers the right center filler in EACH domain, over
     the superposition noise + the periphery distractor + cross-domain distractors.
  B. TRANSFER — the SAME atomic ЦЕНТР extracts the center across ALL domains (atom→ядро, solar→солнце,
     country→столица): the role is a stable, portable anchor (relational analogy = same role, other domain).
  C. SCHEMA (generalization) — the role recovered from each domain (`unbind(struct, filler)`) averages to a
     CLEAN role across domains (Gentner's labeled abstraction; «связывание после»).

Verdict: A+B work → wave relational analogy IS buildable via role-filler (role-birth = LLM label + repeat).
Phases are FHRR ops done directly here (bind=add, unbind=sub, superpose=angle Σe^{iθ}); fillers = _project.

Run (real embedder):  python scripts/analogy_rolefiller_probe.py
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

# Each domain: (center filler, periphery filler) — the SAME relation (centre↔periphery) across far domains.
DOMAINS = {
    "atom":    ("атомное ядро", "электрон"),
    "solar":   ("солнце", "планета"),
    "country": ("столица страны", "провинция"),
    "family":  ("глава семьи", "ребёнок"),
}


def _bind(a, b):     return (a + b) % TWO_PI
def _unbind(c, b):   return (c - b) % TWO_PI
def _superpose(*vs): return np.angle(np.sum([np.exp(1j * v) for v in vs], axis=0)) % TWO_PI
def _circ(a, b):     return float(np.cos(a - b).mean())          # circular similarity ∈ [-1,1]


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    bc = rt.substrate.belief_core
    n = bc.n
    print(f"encoder: {type(enc).__name__}, phase-dim {n}\n", flush=True)

    rng = np.random.default_rng(7)
    ROLE_C = rng.uniform(0, TWO_PI, n)          # atomic role «ЦЕНТР» (VSA random anchor)
    ROLE_P = rng.uniform(0, TWO_PI, n)          # atomic role «ПЕРИФЕРИЯ»

    fill = {}   # word -> projected phases
    for c, p in DOMAINS.values():
        for w in (c, p):
            fill[w] = np.asarray(bc._project(np.asarray(enc.encode(w), dtype=float)), dtype=float)
    all_fillers = list(fill.items())

    # build each domain's relational record: ЦЕНТР⊛center ⊕ ПЕРИФЕРИЯ⊛periphery
    struct = {d: _superpose(_bind(ROLE_C, fill[c]), _bind(ROLE_P, fill[p]))
              for d, (c, p) in DOMAINS.items()}

    def cleanup(vec):
        """nearest known filler to a (noisy) recovered phase vector — VSA clean-up memory."""
        return max(all_fillers, key=lambda kv: _circ(vec, kv[1]))[0]

    # ── A. extraction: unbind by ЦЕНТР recovers the domain's center (over noise + distractors) ──
    print("── A. EXTRACTION  unbind(struct, ЦЕНТР) → center?   (✓ = cleanup hits the true center) ──")
    hitA = 0
    for d, (c, p) in DOMAINS.items():
        rec = _unbind(struct[d], ROLE_C)
        got = cleanup(rec)
        ok = (got == c)
        hitA += ok
        print(f"   {d:>8}: want {c:<16} got {got:<16} {'OK' if ok else 'XX'}  "
              f"(circ→center {_circ(rec, fill[c]):+.2f} vs →periph {_circ(rec, fill[p]):+.2f})")

    # ── B. transfer: the SAME role extracts center across ALL domains (portable anchor) ──
    print("\n── B. TRANSFER  one atomic ЦЕНТР across domains (relational analogy = same role, other domain) ──")
    print(f"   already shown by A spanning all domains with ONE ROLE_C — extraction rate {hitA}/{len(DOMAINS)}")

    # ── C. schema: role recovered per domain averages to a CLEAN role (generalization) ──
    print("\n── C. SCHEMA  role = unbind(struct, center_filler); does it converge to ЦЕНТР across domains? ──")
    recovered = [_unbind(struct[d], fill[c]) for d, (c, p) in DOMAINS.items()]
    mean_role = np.angle(np.sum([np.exp(1j * r) for r in recovered], axis=0)) % TWO_PI
    per = [ _circ(r, ROLE_C) for r in recovered ]
    print(f"   per-domain recovered-role vs true ЦЕНТР: " + " ".join(f"{x:+.2f}" for x in per))
    print(f"   MEAN recovered-role vs true ЦЕНТР:        {_circ(mean_role, ROLE_C):+.2f}  "
          f"(schema sharpens with more pairs = Gentner abstraction)")

    # control: a RANDOM role should NOT extract anything coherent
    rand_role = rng.uniform(0, TWO_PI, n)
    ctrl = np.mean([max(_circ(_unbind(struct[d], rand_role), fill[c]), 0) for d, (c, p) in DOMAINS.items()])

    print("\n── verdict ──")
    okA = hitA >= len(DOMAINS) - 1
    schema_ok = _circ(mean_role, ROLE_C) > 0.5 and _circ(mean_role, ROLE_C) > 2 * ctrl
    print(f"   A/B extraction+transfer: {hitA}/{len(DOMAINS)}  {'OK' if okA else 'XX'}")
    print(f"   C schema convergence:    mean→ЦЕНТР {_circ(mean_role, ROLE_C):+.2f} (rand baseline {ctrl:+.2f})  "
          f"{'OK' if schema_ok else 'XX'}")
    print("\n   verdict: " + ("ROLE-FILLER CARRIES IT — wave relational analogy works through explicit roles "
                              "(offset/spectrum failed, this stands on exact bind). Role-birth = LLM label + repeat."
                              if (okA and schema_ok) else
                              "role-filler also breaks — relational analogy is not wave-native even via roles"))


if __name__ == "__main__":
    main()
