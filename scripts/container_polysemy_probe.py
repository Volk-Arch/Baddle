"""container_polysemy_probe — does ego-net CONNECTIVITY tell a true container from a polysemy smear?

Igor 2026-06-25. The reverted dominant-cluster fix (82cb849) taught the real boundary: a true CONTAINER
(семья) and a POLYSEMOUS word (ядро) BOTH have high degree — that's why degree (and «take the dominant
cluster») can't tell them apart. The difference is the SHAPE of the breadth:
  · container — ONE coherent world: its neighbours mutually co-occur (мама/папа/сын/дочь appear together)
    → the ego-net is ONE connected component (+ loose context satellites). The breadth is REAL → keep it.
  · polysemy — N disjoint senses: atom-words never co-occur with linux-words or cell-words → the ego-net
    splits into N comparable components. The breadth is SPURIOUS → split into N per-sense roles.

So the discriminator is NOT a new mechanism — it's a READOUT of the co-occ graph already built: how many
SUBSTANTIAL connected components (size ≥ 2) does the ego-net have? Container → 1, polysemy → N. This probe
measures it against degree and the existing `clustering` axis, to see which actually separates the two when
degree does not. If components separate them cleanly, context-role wires as: 1 component → aggregate role
(container intact — fixes what 82cb849 broke); N components → split, role per component (polysemy handled).

Run:  python scripts/container_polysemy_probe.py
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
from process.role_topology import accumulate_cooc, node_role, _neighbours, _sym  # noqa: E402

CORPUS = [
    # ── TRUE CONTAINER: семья — one coherent world, members mutually co-occur ──
    "семья мама папа сын дочь", "мама папа сын", "мама дочь сын", "папа сын дочь",
    "семья мама папа", "семья сын дочь", "мама папа", "сын дочь", "мама дочь", "папа сын",
    "семья дом", "семья ужин", "семья праздник",          # loose context satellites (don't co-occur)

    # ── POLYSEMY: ядро — three DISJOINT senses (atom / linux / cell) ──
    "ядро атом протон электрон", "атом протон электрон", "ядро протон", "ядро атом",
    "ядро linux драйвер модуль", "linux драйвер модуль", "ядро драйвер", "ядро модуль",
    "ядро клетка мембрана днк", "клетка мембрана днк", "ядро клетка", "ядро мембрана",

    # ── clean CENTRE for contrast: солнце — narrow star, low degree ──
    "солнце земля", "солнце земля", "солнце марс", "солнце марс", "земля марс орбита",
]


def ego_components(rt, word):
    """Connected components of `word`'s neighbour-subgraph (edge = neighbours co-occur, _sym > 0).
    Union-find over the neighbours; returns the components as lists, largest first."""
    co = getattr(rt, "_word_cooc", {})
    inc = getattr(rt, "_word_cooc_in", {})
    nb = list(_neighbours(co, inc, word))
    parent = {n: n for n in nb}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in itertools.combinations(nb, 2):
        if _sym(co, a, b) > 0:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    comps: dict = {}
    for n in nb:
        comps.setdefault(find(n), []).append(n)
    return sorted(comps.values(), key=len, reverse=True)


def main() -> None:
    rt = Runtime(auto_load=False)
    accumulate_cooc(rt, CORPUS)

    tests = [("семья", "CONTAINER"), ("ядро", "POLYSEMY"), ("солнце", "CENTRE")]
    print(f"{'word':<9}{'kind':<11}{'star':>6}{'deg':>5}{'clust':>7}{'comps':>7}{'≥2':>5}{'top%':>7}   components")
    rows = {}
    for w, kind in tests:
        r = node_role(rt, w)
        comps = ego_components(rt, w)
        ge2 = [c for c in comps if len(c) >= 2]
        deg = r[1] if r else 0
        top_frac = (len(comps[0]) / deg) if (comps and deg) else 0.0
        rows[w] = dict(kind=kind, star=r[0] if r else 0, deg=deg, clust=r[2] if r else 0,
                       ncomp=len(comps), nge2=len(ge2), top=top_frac)
        sizes = "  ".join("{" + ",".join(sorted(c)) + "}" for c in comps)
        print(f"{w:<9}{kind:<11}{rows[w]['star']:>6.2f}{deg:>5}{rows[w]['clust']:>7.2f}"
              f"{len(comps):>7}{len(ge2):>5}{top_frac:>7.2f}   {sizes}")

    cont, poly, cen = rows["семья"], rows["ядро"], rows["солнце"]
    print("\n── verdict ──")
    # degree CANNOT separate (both wide) — that's the 82cb849 trap. The substantial-component count CAN.
    deg_blind = cont["deg"] >= 4 and poly["deg"] >= 4         # both look like containers by degree
    comp_separates = cont["nge2"] == 1 and poly["nge2"] >= 2  # container 1 coherent core, polysemy N senses
    top_separates = cont["top"] > poly["top"] + 0.2           # container has a dominant core; polysemy doesn't
    print(f"   degree blind?      container deg {cont['deg']} ≈ polysemy deg {poly['deg']}  → "
          f"degree can't tell them apart: {deg_blind}")
    print(f"   components split?  container {cont['nge2']} core  vs  polysemy {poly['nge2']} senses  → {comp_separates}")
    print(f"   dominant core?     container top {cont['top']:.2f}  vs  polysemy top {poly['top']:.2f}  → {top_separates}")
    print(f"   (clustering axis:  container {cont['clust']:.2f}  vs  polysemy {poly['clust']:.2f} — "
          f"{'separates' if cont['clust'] > poly['clust'] + 0.15 else 'NOT clean alone'})")
    ok = deg_blind and comp_separates and top_separates
    print("\n   " + (
        "CONNECTIVITY IS THE DISCRIMINATOR — container and polysemy both look wide by degree, but the ego-net's\n"
        "   SUBSTANTIAL-component count tells them apart: container = 1 coherent core (+ loose context), polysemy\n"
        "   = N disjoint senses. Wire it as a readout: 1 component → keep the aggregate role (container intact,\n"
        "   fixes 82cb849); N components → split into per-sense roles (polysemy). No new mechanism — a readout."
        if ok else
        "NOT SEPARATED — connectivity didn't split container from polysemy on this corpus (see the row above);\n"
        "   the discriminator needs another axis or the corpus is too thin."))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
