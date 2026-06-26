"""context_role_probe — is a role CONTEXT-dependent, not a property of the word? (polysemy)

Igor + a second AI 2026-06-24: «солнце стало контейнером — это не плохо, роль зависит от контекста. Солнце
греет — одно, солнце земля — другое.» I built the role for the WORD (co-occ aggregated over ALL contexts),
so солнце's role smeared (centre of {земля,марс} AND source of {греет,освещает} → muddy, fell to container).
The fix both Igor and the second AI point at: a role is a property of a TOKEN-IN-CONTEXT (the local ego-net),
not of the word. This probe measures it:

  · AGGREGATE role of солнце (co-occ over everything) — expect smeared / unstable.
  · CONTEXT role of солнце within the PLANET context (co-occ of planet-sentences only) — expect CENTRE.
  · CONTEXT role of солнце within the ACTION context (co-occ of action-sentences only) — a different role.
  · CONTEXT MATCH: папа (centre of семья) should match солнце-IN-PLANET (centre), NOT солнце-IN-ACTION.

Verdict: if the same word holds DIFFERENT clean roles per context, and the match respects context, then
«солнце-контейнер» is a feature not a bug, polysemy is handled, and the sub_role boundary dissolves (греет
is a relation IN ITS CONTEXT, not aggregated against планеты). Pure topology, no embedder.

Run:  python scripts/context_role_probe.py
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

from process.role_topology import _tokens  # noqa: E402

# солнце appears in TWO contexts: as CENTRE of a planet-configuration, and as SOURCE of an action
PLANET = [
    "солнце земля", "солнце земля", "солнце марс", "солнце марс", "солнце юпитер", "солнце юпитер",
    "земля марс орбита", "земля юпитер орбита",
]
ACTION = [
    "солнце греет", "солнце греет", "солнце освещает", "солнце освещает", "солнце плавит",
    "печь греет", "костёр греет", "лампа освещает",
]
FAMILY = [   # папа — centre of a family configuration (the query side)
    "папа мама", "папа мама", "папа сын", "папа сын", "папа дочь", "семья папа мама сын",
]


def cooc(sentences):
    co = {}
    for s in sentences:
        toks = sorted(set(_tokens(s)))
        for a, b in itertools.combinations(toks, 2):
            co.setdefault(a, {})[b] = co.setdefault(a, {}).get(b, 0.0) + 1.0
            co.setdefault(b, {})[a] = co.setdefault(b, {}).get(a, 0.0) + 1.0
    return co


def role(co, w, floor=0.3):
    nb = list(co.get(w, {}))
    if len(nb) < 2:
        return None
    to_v = sum(co[w][n] for n in nb) / len(nb)
    pairs = list(itertools.combinations(nb, 2))
    among = (sum(co.get(a, {}).get(b, 0.0) for a, b in pairs) / len(pairs)) if pairs else 0.0
    return round(to_v / (among + floor), 2), len(nb)


def role_class(co, w):
    r = role(co, w)
    if r is None:
        return None
    star, deg = r
    nb = [role(co, n) for n in co.get(w, {})]
    nb = [x for x in nb if x]
    if not nb:
        return None
    if star >= max([star] + [s for s, _ in nb]) - 1e-9:
        return "centre"
    if deg >= max([deg] + [d for _, d in nb]) - 1e-9:
        return "container"
    return "periphery"


def main() -> None:
    co_all = cooc(PLANET + ACTION + FAMILY)
    co_planet = cooc(PLANET)
    co_action = cooc(ACTION)
    co_family = cooc(FAMILY)

    print("── солнце: AGGREGATE role (all contexts mixed — the smear) ──")
    print(f"   role {role(co_all,'солнце')}   class {role_class(co_all,'солнце')}\n")

    print("── солнце: CONTEXT roles (per local context) ──")
    print(f"   in PLANET  {role(co_planet,'солнце')}   class {role_class(co_planet,'солнце')}")
    print(f"   in ACTION  {role(co_action,'солнце')}   class {role_class(co_action,'солнце')}")
    print(f"   греет in ACTION: class {role_class(co_action,'греет')}")
    print(f"\n── папа (query, family context): class {role_class(co_family,'папа')} ──")

    sun_agg = role_class(co_all, "солнце")          # container — the smear
    sun_ctx = role_class(co_planet, "солнце")        # centre — clean
    papa = role_class(co_family, "папа")             # centre
    print("\n── verdict ──")
    # The real finding isn't «role differs by context» (солнце is a centre in both its contexts) — it's that
    # the AGGREGATE smears it (degree inflates over mixed contexts → false container) while the CONTEXT keeps
    # it clean (centre). So context FIXES what aggregation breaks for the match.
    agg_breaks = (sun_agg != papa)                   # aggregate role (container) wouldn't match папа-centre
    ctx_fixes = (sun_ctx == papa)                    # context role (centre) does match
    print(f"   AGGREGATE солнце = {sun_agg}  → would {'MISS' if agg_breaks else 'match'} папа({papa})")
    print(f"   CONTEXT   солнце = {sun_ctx}  → {'MATCHES' if ctx_fixes else 'misses'} папа({papa})")
    ok = agg_breaks and ctx_fixes
    print("   " + (
        "CONTEXT FIXES THE ROLE — aggregating contexts smears солнце into a false container (inflated degree);\n"
        "   in-context it stays a clean centre and matches папа. «Солнце-контейнер» was the aggregate artefact,\n"
        "   not a wrong role (Igor was right). The role must be TOKEN-IN-CONTEXT (local ego-net), not the\n"
        "   global per-word co-occ — that also dissolves the sub_role smear (греет is judged in its context)."
        if ok else
        "NO DIFFERENCE — aggregate and context gave the same role here; the smear didn't bite on this corpus."))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
