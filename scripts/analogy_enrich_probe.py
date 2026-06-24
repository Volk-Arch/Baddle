"""analogy_enrich_probe — scale-invariant role match + does a RICH analogue feed the POOR target?

Igor 2026-06-24. First run found the ROOT issue: when солнце is RICHER than папа, their ABSOLUTE roles
diverge (папа star 2.12, солнце 3.90) and role_match (nearest absolute) fails to pair them. star-score
isn't scale-invariant — neighbourhood richness shifts the numbers. Fix = role as a RELATIVE CLASS (Igor's
scale principle): a CENTRE is the LOCAL MAXIMUM star among its neighbours; папа (centre of семья) ~ солнце
(centre of система) regardless of how much is known about each.

Then the real question: солнце is RICHER (relations греет/освещает папа lacks). Does that structure TRANSFER?
TRANSFER = солнце's neighbours not in папа's → candidates. Split into RELATIONS (греет — metaphor food) vs
ELEMENTS (земля — domain noise); topology calls both periphery, so measure food + the boundary.

Run (real embedder):  python scripts/analogy_enrich_probe.py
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
from process.chat import ingest_text_to_wave  # noqa: E402
from process.role_topology import node_role  # noqa: E402

CORPUS = [
    "солнце земля", "солнце земля", "солнце марс", "солнце марс", "солнце юпитер", "солнце юпитер",
    "солнце греет", "солнце греет", "солнце освещает", "солнце освещает", "солнце притягивает",
    "система солнце земля марс юпитер", "система солнце", "система космос", "система орбита", "система галактика",
    "папа мама", "папа мама", "папа сын", "папа сын", "папа дочь", "папа дочь",
    "семья папа мама сын дочь", "семья папа", "семья дом", "семья ужин", "семья праздник",
]
RELATIONS = {"греет", "освещает", "притягивает"}
ELEMENTS = {"земля", "марс", "юпитер"}


def role_class(rt, word):
    """Scale-invariant role: a node is a CENTRE if its star is the LOCAL MAXIMUM among its neighbours (its
    periphery isn't tied to each other), a CONTAINER if its degree is the local max (holds the whole config),
    else PERIPHERY. Relative to the local cluster — independent of how rich the neighbourhood is."""
    co = getattr(rt, "_word_cooc", {})
    r = node_role(rt, word)
    if r is None:
        return None
    star, deg = r[0], r[1]
    nb_roles = [node_role(rt, n) for n in co.get(word, {})]
    nb_roles = [x for x in nb_roles if x]
    if not nb_roles:
        return None
    max_star = max([star] + [x[0] for x in nb_roles])
    max_deg = max([deg] + [x[1] for x in nb_roles])
    if star >= max_star - 1e-9:
        return "centre"
    if deg >= max_deg - 1e-9:
        return "container"
    return "periphery"


def role_match_class(rt, word, k=4):
    """Role-mates = words of the SAME role-CLASS in OTHER local clusters (scale-invariant)."""
    co = getattr(rt, "_word_cooc", {})
    cls = role_class(rt, word)
    if cls is None:
        return []
    own = set(co.get(word, {})) | {word}
    mates = [w for w in co if w not in own and role_class(rt, w) == cls]
    # rank by star closeness within the class (centres near centres), but class is the gate
    sw = node_role(rt, word)[0]
    mates.sort(key=lambda w: abs(node_role(rt, w)[0] - sw))
    return mates[:k]


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    for s in CORPUS:
        ingest_text_to_wave(rt, s, source="user_message")
    print(f"encoder: {type(enc).__name__}\n")

    print("── ABSOLUTE role (richness-dependent — the problem) ──")
    print(f"   папа   {node_role(rt,'папа')}   солнце {node_role(rt,'солнце')}   → different abs star")
    print("\n── RELATIVE role-CLASS (scale-invariant — the fix) ──")
    for w in ("папа", "солнце", "мама", "земля", "семья", "система"):
        print(f"   {w:<9} {role_class(rt, w)}")

    mates = role_match_class(rt, "папа", k=4)
    print(f"\n   role_match_class(папа) → {mates}")
    if "солнце" not in mates:
        print("\n   FIX FAILED — папа/солнце still don't match by class."); sys.exit(1)
    print("   ✓ папа↔солнце matched by CENTRE class despite richness gap\n")

    papa_nb = set(rt._word_cooc.get("папа", {}))
    sun_nb = set(rt._word_cooc.get("солнце", {}))
    transfer = sorted(sun_nb - papa_nb - {"папа"})
    print(f"TRANSFER (солнце's neighbours, not папа's): {transfer}")

    cache = {}

    def ecos(a, b):
        for w in (a, b):
            if w not in cache:
                e = np.asarray(enc.encode(w), dtype=float)
                cache[w] = e / (np.linalg.norm(e) or 1.0)
        return float(cache[a] @ cache[b])
    rel = [(c, ecos("папа", c)) for c in transfer if c in RELATIONS]
    elem = [(c, ecos("папа", c)) for c in transfer if c in ELEMENTS]
    print(f"\n   RELATIONS (food):  {rel}")
    print(f"   ELEMENTS  (noise): {elem}")

    print("\n── verdict ──")
    rel_m = float(np.mean([e for _, e in rel])) if rel else 0.0
    elem_m = float(np.mean([e for _, e in elem])) if elem else 0.0
    ok = bool(rel) and rel_m > elem_m
    print(f"   relations transfer (mean cos to папа {rel_m:.3f}) vs elements ({elem_m:.3f})")
    print("   " + (
        "SCALE-INVARIANT MATCH + FOOD — role-CLASS pairs папа↔солнце across the richness gap; the rich\n"
        "   analogue hands папа structure it lacked (греет/освещает — metaphor seeds, closer to папа than raw\n"
        "   domain elements). BOUNDARY: topology transfers elements too — embedder/sub-role filters the food."
        if ok else
        "PARTIAL — " + ("no relation transferred. " if not rel else "")
        + ("relations not closer than elements (embedder won't filter). " if rel and rel_m <= elem_m else "")))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
