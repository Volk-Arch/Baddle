"""directionality_probe — does source/sink ride the asym AXIS of the role-vector? (step B)

Igor 2026-06-24. The litmus said «add directionality = add an axis». accumulate_cooc is now DIRECTED (word
order), node_role's 4th coordinate is asym = (out − in)/(out + in). This checks: a SOURCE («солнце плавит
лёд» — солнце acts) reads asym +, a SINK (лёд — acted upon) reads asym −, and role_match splits them by that
axis. «Солнце плавит лёд» vs «лёд плавит солнце» would invert — same undirected star, opposite asym.

Run:  python scripts/directionality_probe.py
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
from process.role_topology import accumulate_cooc, node_role, role_match  # noqa: E402

CORPUS = (
    ["солнце плавит лёд"] * 3 + ["огонь жжёт дрова"] * 3 + ["ветер гонит облако"] * 3
    + ["солнце греет камень"] * 2 + ["огонь топит металл"] * 2 + ["ветер несёт пыль"] * 2
)
SOURCES = ["солнце", "огонь", "ветер"]
SINKS = ["лёд", "дрова", "облако", "камень", "металл", "пыль"]


def main() -> None:
    rt = Runtime(auto_load=False)
    accumulate_cooc(rt, CORPUS)

    print("── asym axis (source + / sink −) ──")
    for w in SOURCES + SINKS[:3]:
        r = node_role(rt, w)
        print(f"   {w:<9} asym {r[3]:+.2f}   (star {r[0]:.2f}, degree {r[1]}, clust {r[2]:.2f})" if r else f"   {w}: None")

    src_asym = [node_role(rt, w)[3] for w in SOURCES if node_role(rt, w)]
    snk_asym = [node_role(rt, w)[3] for w in SINKS if node_role(rt, w)]
    mates = [m for m, _ in role_match(rt, "солнце", k=4)]

    print(f"\n   role_match(солнце) → {mates}")
    print("\n── verdict ──")
    axis_splits = bool(src_asym) and bool(snk_asym) and min(src_asym) > 0 > max(snk_asym)
    mates_are_sources = bool(mates) and all(m in SOURCES for m in mates)
    print(f"   sources asym {[round(a, 2) for a in src_asym]} > 0 > sinks {[round(a, 2) for a in snk_asym]}  → {axis_splits}")
    print(f"   role_match(солнце) are all sources (not sinks): {mates_are_sources}  → {mates}")
    ok = axis_splits and mates_are_sources
    print("   " + (
        "DIRECTIONALITY IS AN AXIS — source reads asym +, sink asym −, and role_match pairs солнце with the\n"
        "   other SOURCES (огонь/ветер), not the sinks, by the asym coordinate. «Add directionality» was «add\n"
        "   an axis», not a mechanism — exactly the litmus. The role-vector now carries dynamic/causal role."
        if ok else
        "PARTIAL — " + ("asym didn't split source/sink. " if not axis_splits else "")
        + ("role_match pulled a sink, not pure sources. " if not mates_are_sources else "")))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
