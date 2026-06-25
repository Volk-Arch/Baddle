"""richness_transfer_probe — does the analogy carry a rich concept's RELATIONS to a sparse one? (structure-map)

Igor 2026-06-25. relation_signature proved relation/element is topological (domains_spanned separates them).
This probe runs the transfer AND surfaces a second finding the build needs:

  A. TRANSFER FILTER — солнце is a RICH centre (relations греет/освещает + elements земля/марс/юпитер). The
     transfer carries the RELATIONS (domains_spanned ≥ 2 — they bridge solar+fire) and DROPS the elements
     (solar-only). папа inherits the FORM «X греет/освещает» it never had — Gentner structure-mapping.
  B. RELATIONS POLLUTE THE DOMAIN-ROLE — a relation is a META-centre (it out-stars the hubs it bridges), so
     including греет in солнце's neighbourhood DEMOTES солнце from centre to container, breaking the папа→
     солнце role-match. The SAME detector fixes it: exclude relations (domains_spanned ≥ 2) from the role
     computation → солнце reads centre again. One detector, two uses (filter the transfer + clean the role).

Pure topology, no embedder.  Run:  python scripts/richness_transfer_probe.py
"""
from __future__ import annotations

import os
import sys
import itertools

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
    accumulate_cooc, role_class, _neighbours, _sym, _AMONG_FLOOR,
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


def domains_spanned(rt, w):
    co, inc = rt._word_cooc, getattr(rt, "_word_cooc_in", {})
    nb = list(_neighbours(co, inc, w))
    parent = {x: x for x in nb}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for a, b in itertools.combinations(nb, 2):
        if _sym(co, a, b) > 0:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    return len({find(x) for x in nb})


def is_relation(rt, w):
    return domains_spanned(rt, w) >= 2


def star_over(rt, w, neighbours):
    """Star of w computed over a GIVEN neighbour set (so we can exclude relations)."""
    co = rt._word_cooc
    nb = list(neighbours)
    if len(nb) < 2:
        return 0.0
    to_v = sum(_sym(co, w, n) for n in nb) / len(nb)
    pairs = list(itertools.combinations(nb, 2))
    among = (sum(_sym(co, a, b) for a, b in pairs) / len(pairs)) if pairs else 0.0
    return to_v / (among + _AMONG_FLOOR)


def main() -> None:
    rt = Runtime(auto_load=False)
    accumulate_cooc(rt, CORPUS)
    co, inc = rt._word_cooc, getattr(rt, "_word_cooc_in", {})

    # ── A. TRANSFER FILTER ──
    sun_nb = sorted(_neighbours(co, inc, "солнце"))
    carried = {n for n in sun_nb if is_relation(rt, n)}
    print("── A. transfer filter (analogue = солнце) ──")
    print("   " + "  ".join(f"{n}:{domains_spanned(rt, n)}" for n in sun_nb) + "   (word:domains_spanned)")
    print(f"   carried (relations) → {sorted(carried)}")
    print(f"   dropped  (elements) → {sorted(set(sun_nb) - carried)}")

    # ── B. relations pollute the domain-role; the same detector cleans it ──
    all_nb = list(_neighbours(co, inc, "солнце"))
    domain_nb = [n for n in all_nb if not is_relation(rt, n)]    # земля/марс/юпитер
    star_all = star_over(rt, "солнце", all_nb)
    star_clean = star_over(rt, "солнце", domain_nb)
    greet_star = star_over(rt, "греет", list(_neighbours(co, inc, "греет")))
    elem_stars = [star_over(rt, e, list(_neighbours(co, inc, e))) for e in domain_nb]
    print("\n── B. relations pollute the domain-role ──")
    print(f"   role_class(солнце) WITH relations : {role_class(rt, 'солнце')}   (star {star_all:.2f})")
    print(f"   греет (a relation) star           : {greet_star:.2f}  → out-stars солнце, demotes it to container")
    print(f"   солнце star vs its domain-elements: {star_clean:.2f} vs max {max(elem_stars):.2f}  → centre once relations excluded")

    checks = [
        ("transfer carries the RELATIONS", REL <= carried),
        ("transfer drops the ELEMENTS", not (carried & ELEM)),
        ("папа lacked these (genuine enrichment)", not (carried & set(_neighbours(co, inc, "папа")))),
        ("relations pollute: солнце mis-reads container", role_class(rt, "солнце") == "container"),
        ("same detector cleans it: excl. relations → солнце dominates its domain", star_clean > max(elem_stars)),
    ]
    print("\n── verdict ──")
    for label, ok in checks:
        print(f"   {'✓' if ok else '✗'}  {label}")
    ok_all = all(ok for _, ok in checks)
    print("\n   " + (
        "RICHNESS TRANSFERS (+ pollution finding) — the domains_spanned detector carries солнце's RELATIONS to\n"
        "   папа and drops its elements (Gentner structure-mapping, topological). AND the same detector must clean\n"
        "   the role: a relation out-stars the domain-centre, so excluding relations restores солнце=centre (else\n"
        "   the папа→солнце match breaks). One detector, two uses — wire domains_spanned into role_topology next."
        if ok_all else
        "INCOMPLETE — see ✗ above; the filter or the pollution-fix needs work."))
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
