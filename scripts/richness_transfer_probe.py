"""richness_transfer_probe — structure-mapping transfer, end-to-end on the WIRED carrier.

Igor 2026-06-25. relation_signature proved relation/element is topological. This probe drives the wired
role_topology (is_relation / transfer_relations + the cleaned role-match):

  A. is_relation classifies — греет/освещает (bridges across domains, isolated-hub neighbours) are RELATIONS;
     солнце/папа/земля (a cohesive domain) are ENTITIES.
  B. the cleaning works — солнце reads CENTRE again (a relation used to out-star it → container; _rel_vector
     now drops relations from the scale), so role_match pairs папа→солнце across domains.
  C. the transfer carries солнце's RELATIONS (греет/освещает) to папа and drops its elements (земля/марс/
     юпитер) — папа inherits the FORM «X греет/освещает» it never had. Gentner structure-mapping, no S2.

Pure topology, no embedder.  Run:  python scripts/richness_transfer_probe.py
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

from api.runtime import Runtime  # noqa: E402
from process.role_topology import (  # noqa: E402
    accumulate_cooc, role_class, role_match, is_relation, transfer_relations,
    _neighbours,
)


def _star(centre, members, n=3):
    s = []
    for m in members:
        s += [f"{centre} {m}"] * n
    s.append(" ".join(members))
    return s


CORPUS = (
    ["солнце греет"] * 3 + ["солнце освещает"] * 3 + _star("солнце", ["земля", "марс", "юпитер"]) +
    ["печь греет"] * 3 + ["печь освещает"] * 3 + _star("печь", ["дрова", "котёл", "зола"]) +
    _star("папа", ["мама", "сын", "дочь"])
)
REL = {"греет", "освещает"}
ELEM = {"земля", "марс", "юпитер"}


def main() -> None:
    rt = Runtime(auto_load=False)
    accumulate_cooc(rt, CORPUS)
    co, inc = rt._word_cooc, getattr(rt, "_word_cooc_in", {})

    print("── A. is_relation classifies ──")
    for w in ["греет", "освещает", "солнце", "папа", "земля"]:
        print(f"   {w:<10} is_relation={is_relation(rt, w)}")

    fam_ctx = ["мама", "сын", "дочь"]
    sun_cls = role_class(rt, "солнце")
    mates = [w for w, _ in role_match(rt, "папа", k=4, context=fam_ctx)]
    print("\n── B. cleaning → role_class + role_match restored ──")
    print(f"   role_class(солнце) = {sun_cls}   (was 'container' before cleaning)")
    print(f"   role_match(папа)   = {mates}")

    carried = transfer_relations(rt, "солнце")
    papa_nb = set(_neighbours(co, inc, "папа"))
    print("\n── C. transfer ──")
    print(f"   transfer_relations(солнце) = {sorted(carried)}")
    print(f"   папа already had           = {sorted(papa_nb)}")

    checks = [
        ("греет/освещает are RELATIONS", all(is_relation(rt, w) for w in REL)),
        ("солнце/папа/земля are ENTITIES", not any(is_relation(rt, w) for w in ("солнце", "папа", "земля"))),
        ("cleaning: солнце reads centre", sun_cls == "centre"),
        ("role_match pairs папа→солнце", "солнце" in mates),
        ("no relation offered as a mate", not (set(mates) & REL)),
        ("transfer carries the relations", REL <= carried),
        ("transfer drops the elements", not (carried & ELEM)),
        ("genuine enrichment (папа lacked them)", not (carried & papa_nb)),
    ]
    print("\n── verdict ──")
    for label, ok in checks:
        print(f"   {'✓' if ok else '✗'}  {label}")
    ok_all = all(ok for _, ok in checks)
    print("\n   " + (
        "RICHNESS TRANSFER WIRED — is_relation cleans the role (солнце centre again, папа→солнце pairs) AND\n"
        "   filters the transfer: папа inherits солнце's FORM «греет/освещает», not its bodies. One detector, two\n"
        "   uses, topological. Next: a consumer — plant the carried relations in the wave (belief_core)."
        if ok_all else
        "INCOMPLETE — see ✗ above; the detector / cleaning / transfer needs work."))
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
