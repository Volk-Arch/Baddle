"""context_match_probe — does a CONTEXT steer a polysemous word to its active SENSE, so the role (and its
role-mates) follow the context, not an aggregate smear? (slice 1+2: context-sensitive role)

Igor 2026-06-25. container_polysemy_probe found the discriminator (a polysemous word splits into ≥2 disjoint
ego-components). This probe drives the WIRED carrier: node_role / role_class / role_match now take a `context`
(the co-present words) that restricts the role to the matching component — the active sense. The sharpest
proof is a word whose senses have DIFFERENT roles: «звезда» is a CENTRE of a celebrity cluster (звезда фанат
сцена) but a PERIPHERAL member of a galaxy (галактика звезда планета). Context must pick the role:

  1. node_role(звезда) aggregates BOTH senses (wide); a context restricts it to one sense (narrower degree).
  2. role_class(звезда, celeb-context) == 'centre'   — the celebrity sense.
  3. role_class(звезда, galaxy-context) == 'periphery' — the astronomy sense. Same word, role STEERED.
  4. role_match(звезда, celeb-context) finds another centre (солнце); the galaxy-context does NOT — the mate
     follows the sense, not the word.
  5. role_class(семья) and role_class(семья, context) are BOTH 'container' — a true container never collapses
     (the 82cb849 trap stays fixed: context only splits a genuine polysemy, never narrows a real breadth).

Context is a pure enhancement — context=None keeps the aggregate (the no-context drift / probes unchanged).
Pure topology, no embedder.  Run:  python scripts/context_match_probe.py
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
from process.role_topology import accumulate_cooc, node_role, role_class, role_match  # noqa: E402


def _star(centre, members, n=3):
    s = []
    for m in members:
        s += [f"{centre} {m}"] * n
    s.append(" ".join(members))
    return s


CORPUS = (
    # «звезда» sense A — CENTRE of a celebrity cluster (звезда dominates фанат/сцена/концерт)
    _star("звезда", ["фанат", "сцена", "концерт"]) +
    # «звезда» sense B — a PERIPHERAL member of a galaxy: галактика is the real hub (degree 5 ≫ звезда's 3),
    # звезда just one of its many bodies, so the galaxy sense reads звезда as periphery, not a centre.
    ["галактика звезда"] * 3 + ["галактика планета"] * 3 + ["галактика комета"] * 3 +
    ["галактика туманность"] * 3 + ["галактика астероид"] * 3 + ["звезда планета комета"] +
    # a clean CENTRE in another domain — the analogue the celeb-sense should match
    _star("солнце", ["ядро", "корона", "вспышка"]) +
    # a TRUE container — one coherent world + loose context
    ["семья мама папа сын дочь", "мама папа сын", "мама дочь сын", "папа сын дочь",
     "семья мама папа", "семья сын дочь", "мама папа", "сын дочь", "семья дом", "семья ужин"]
)

CELEB = ["фанат", "сцена"]
GALAXY = ["галактика", "планета"]
FAMILY = ["мама", "папа"]


def main() -> None:
    rt = Runtime(auto_load=False)
    accumulate_cooc(rt, CORPUS)

    r_agg = node_role(rt, "звезда")
    r_celeb = node_role(rt, "звезда", context=CELEB)
    r_gal = node_role(rt, "звезда", context=GALAXY)
    cls_celeb = role_class(rt, "звезда", context=CELEB)
    cls_gal = role_class(rt, "звезда", context=GALAXY)
    m_celeb = {w for w, _ in role_match(rt, "звезда", k=4, context=CELEB)}
    m_gal = {w for w, _ in role_match(rt, "звезда", k=4, context=GALAXY)}
    fam_agg = role_class(rt, "семья")
    fam_ctx = role_class(rt, "семья", context=FAMILY)

    print("── звезда: one word, two senses ──")
    print(f"   aggregate role        : star {r_agg[0]:.2f}  degree {r_agg[1]}")
    print(f"   in CELEB context      : star {r_celeb[0]:.2f}  degree {r_celeb[1]}   class {cls_celeb}")
    print(f"   in GALAXY context     : star {r_gal[0]:.2f}  degree {r_gal[1]}   class {cls_gal}")
    print(f"   role_match CELEB       : {sorted(m_celeb)}")
    print(f"   role_match GALAXY      : {sorted(m_gal)}")
    print("\n── семья: true container (must NOT collapse) ──")
    print(f"   aggregate {fam_agg} · in-context {fam_ctx}")

    checks = [
        ("1 context narrows the aggregate (sense resolved)", r_celeb[1] < r_agg[1] and r_gal[1] < r_agg[1]),
        ("2 CELEB context → звезда is a centre", cls_celeb == "centre"),
        ("3 GALAXY context → звезда is a periphery", cls_gal == "periphery"),
        ("4a CELEB sense matches another centre (солнце)", "солнце" in m_celeb),
        ("4b GALAXY sense does NOT (mate follows the sense)", "солнце" not in m_gal),
        ("5a семья is a container", fam_agg == "container"),
        ("5b семья stays a container in context (no collapse)", fam_ctx == "container"),
    ]
    print("\n── verdict ──")
    for label, ok in checks:
        print(f"   {'✓' if ok else '✗'}  {label}")
    ok_all = all(ok for _, ok in checks)
    print("\n   " + (
        "CONTEXT STEERS THE SENSE — the same word reads a CENTRE role in one context and a PERIPHERY in another,\n"
        "   and its role-mate follows the active sense, not the aggregate. A true container is never collapsed.\n"
        "   Polysemy is handled by reading the role token-IN-context; context=None keeps the aggregate. Slice 1+2 holds."
        if ok_all else
        "NOT STEERED — context didn't pick the sense cleanly (see ✗ above); the split or the gate needs work."))
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
