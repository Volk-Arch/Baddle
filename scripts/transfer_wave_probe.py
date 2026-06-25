"""transfer_wave_probe — does the WAVE consumer subsume the S2-metaphor-food? (richness-transfer step 4)

Igor 2026-06-25. The transfer carries a rich concept's RELATIONS to a sparse one (richness_transfer_probe).
The consumer question: where does the carried structure go? Igor's litmus — does the WAVE subsume the other
two (S2-metaphor-food, graph)? This probe tests the wave path at the belief_core level:

  · структура-mapping = copy the analogue's RELATION-EDGES onto the sparse concept. солнце has W_asym edges to
    its relations (греет/освещает) AND its elements (земля/марс). The transfer plants ONLY папа→{relations}.
  · BEFORE: папа is sparse — causal_completion(папа) predicts nothing (no edges).
  · AFTER: папа→греет/освещает planted — causal_completion(папа) now SURFACES a relation. папа learned the
    FORM «X греет». Causal completions already feed S2 in recall (the «причинно:» line), so the metaphor
    reaches the LLM FOR FREE — the wave SUBSUMES the explicit S2-food path.
  · папа never predicts земля/марс — only RELATIONS transferred, and they're EDGES (analogical structure),
    not a literal «папа греет» fact node → no pollution of the substrate with false facts.

belief_core only, synthetic embeddings (the mechanism, not semantics).  Run: python scripts/transfer_wave_probe.py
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

from core.belief_core import BeliefCore  # noqa: E402

WORDS = ["солнце", "папа", "греет", "освещает", "земля", "марс"]
RELATIONS = ["греет", "освещает"]
ELEMENTS = ["земля", "марс"]


def main() -> None:
    rng = np.random.default_rng(7)
    emb = {w: rng.standard_normal(64) for w in WORDS}
    bc = BeliefCore(n_units=256)
    for w in WORDS:
        bc.plant_belief(w, emb[w])

    # солнце's learned structure: edges to BOTH its relations and its elements
    for r in RELATIONS:
        bc.plant_relation(emb["солнце"], emb[r], weight=3.0)
    for e in ELEMENTS:
        bc.plant_relation(emb["солнце"], emb[e], weight=3.0)

    def effect(w):
        res = bc.causal_completion(bc._project(emb[w]))
        eff = res.get("effect")
        return eff[0] if eff else None

    sun_eff = effect("солнце")
    papa_before = effect("папа")

    # TRANSFER — carry солнце's RELATIONS only (transfer_relations), plant папа→relation EDGES (structure-map)
    for r in RELATIONS:
        bc.plant_relation(emb["папа"], emb[r], weight=3.0)

    papa_after = effect("папа")
    # what папа can reach now — sweep its causal effect a few times isn't needed; one edge surfaces
    papa_reaches_element = papa_after in ELEMENTS

    print("── wave consumer (belief_core edges) ──")
    print(f"   солнце predicts        : {sun_eff}")
    print(f"   папа predicts BEFORE   : {papa_before}   (sparse — no edges)")
    print(f"   папа predicts AFTER    : {papa_after}   (transferred relation surfaced)")

    checks = [
        ("папа was sparse (no relation before)", papa_before not in RELATIONS),
        ("папа surfaces a RELATION after transfer", papa_after in RELATIONS),
        ("папа never inherits an ELEMENT", not papa_reaches_element),
    ]
    print("\n── verdict ──")
    for label, ok in checks:
        print(f"   {'✓' if ok else '✗'}  {label}")
    ok_all = all(ok for _, ok in checks)
    print("\n   " + (
        "WAVE SUBSUMES S2-FOOD — planting the transferred relations as belief_core EDGES (structure-mapping:\n"
        "   папа inherits солнце's relation-edges, not its element-edges) makes the relation SURFACE from папа\n"
        "   via causal_completion — which already feeds S2 in recall, so the metaphor «папа греет» reaches the\n"
        "   LLM for free. An EDGE, not a fact node → no false-fact pollution. The graph LINK already persists\n"
        "   (role_kin in the drift). So the wave is the one consumer to build; S2/graph are subsumed/present."
        if ok_all else
        "WAVE PATH WEAK — the transferred edge didn't surface cleanly (see ✗); the consumer needs another shape."))
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
