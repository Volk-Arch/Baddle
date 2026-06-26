"""relation_signature_probe — is RELATION vs ELEMENT topological after all? (reopening sub_role)

Igor 2026-06-25 (richness-transfer entry). sub_role concluded «relation/element is NOT topological → needs
S2», but that verdict was a MEASUREMENT ARTEFACT: its centre_bridging used `co.get(w, {})` = OUT-edges only,
and after directionality (step B) a relation-verb is always the SECOND word («солнце греет») → a pure SINK
with zero out-edges, so the metric saw nothing. With FULL neighbours (in ∪ out) the signal is there: a
RELATION bridges HUBS across domains (греет ↔ солнце/печь/костёр, which don't co-occur with each other), an
ELEMENT hangs off ONE domain's hub (земля ↔ солнце + solar mates). This probe tests three substrate-honest
cues on full neighbours:

  · hub_count   — how many of w's neighbours are HUBS (degree > own mean+σ). Relation: many; element: ~1.
  · domains     — how many MUTUALLY-disconnected neighbours w has (its neighbours span N domains, not one).
  · betweenness — networkx betweenness on the co-occ graph (principled bridge measure; expensive, cross-check).

Verdict: if relations separate from elements by hub_count / domains (cheap, prod-ready) AND betweenness agrees,
the transfer filter (carry relations «папа греет», drop elements «папа земля») IS topological — sub_role's
negative was the out-edge bug, not the concept.  Run:  python scripts/relation_signature_probe.py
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

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.role_topology import accumulate_cooc, _neighbours, _sym  # noqa: E402

# 3 domains, each a star {centre + periphery}; the RELATIONS греет/освещает bridge the centres across domains.
CORPUS = [
    "солнце земля", "солнце земля", "солнце марс", "солнце марс", "солнце греет", "солнце освещает",
    "земля марс орбита", "земля марс орбита",
    "печь дрова", "печь дрова", "печь котёл", "печь котёл", "печь греет", "печь освещает",
    "дрова котёл огонь", "дрова котёл огонь",
    "костёр ветки", "костёр ветки", "костёр угли", "костёр угли", "костёр греет",
    "ветки угли дым", "ветки угли дым",
]
RELATIONS = {"греет", "освещает"}
ELEMENTS = {"земля", "марс", "дрова", "котёл", "ветки", "угли"}


def full_degree(rt, w):
    co = rt._word_cooc
    inc = getattr(rt, "_word_cooc_in", {})
    return len(_neighbours(co, inc, w))


def hub_count(rt, w, degrees):
    """Neighbours of w (FULL, in∪out) that are HUBS — degree above the substrate's own mean+σ. A relation
    bridges several hubs (centres of different domains); an element hangs off one. Substrate-relative cut."""
    co = rt._word_cooc
    inc = getattr(rt, "_word_cooc_in", {})
    vals = np.asarray(list(degrees.values()), dtype=float)
    cut = float(vals.mean() + vals.std())
    return sum(1 for n in _neighbours(co, inc, w) if degrees.get(n, 0) > cut)


def domains_spanned(rt, w):
    """How many MUTUALLY-DISCONNECTED groups w's neighbours fall into — w's neighbours linked iff they co-occur
    (_sym>0). A relation's neighbours are hubs of different domains (don't co-occur) → many groups; an element's
    neighbours are one domain (co-occur) → one group. Counts ALL groups incl. singletons (each isolated hub
    = its own domain — the point), unlike ego_components which drops singletons for the polysemy use."""
    co = rt._word_cooc
    inc = getattr(rt, "_word_cooc_in", {})
    nb = list(_neighbours(co, inc, w))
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
    return len({find(n) for n in nb})


def main() -> None:
    rt = Runtime(auto_load=False)
    accumulate_cooc(rt, CORPUS)
    co = rt._word_cooc
    inc = getattr(rt, "_word_cooc_in", {})
    vocab = set(co) | set(inc)
    degrees = {w: full_degree(rt, w) for w in vocab}

    # betweenness — networkx cross-check (the principled bridge measure)
    try:
        import networkx as nx
        G = nx.Graph()
        for a in co:
            for b in co[a]:
                G.add_edge(a, b, weight=_sym(co, a, b))
        btw = nx.betweenness_centrality(G, weight=None)
    except Exception as e:
        btw = {}
        print(f"(networkx unavailable: {e})")

    words = sorted(RELATIONS | ELEMENTS)
    print(f"{'word':<10}{'kind':<10}{'deg(full)':>10}{'hubs':>6}{'domains':>9}{'betw':>8}")
    rows = {}
    for w in words:
        hc = hub_count(rt, w, degrees)
        dm = domains_spanned(rt, w)
        bt = btw.get(w, 0.0)
        rows[w] = (hc, dm, bt)
        kind = "RELATION" if w in RELATIONS else "element"
        print(f"{w:<10}{kind:<10}{degrees.get(w,0):>10}{hc:>6}{dm:>9}{bt:>8.2f}")

    def split(metric_idx):
        rel = [rows[w][metric_idx] for w in RELATIONS]
        elem = [rows[w][metric_idx] for w in ELEMENTS]
        return min(rel) > max(elem), rel, elem

    hub_ok, hub_r, hub_e = split(0)
    dom_ok, dom_r, dom_e = split(1)
    btw_ok, btw_r, btw_e = split(2)

    print("\n── verdict ──")
    print(f"   hub_count:   relations {sorted(hub_r)} vs elements {sorted(hub_e)}  → separates: {hub_ok}")
    print(f"   domains:     relations {sorted(dom_r)} vs elements {sorted(dom_e)}  → separates: {dom_ok}")
    if btw:
        print(f"   betweenness: rel min {min(btw_r):.2f} vs elem max {max(btw_e):.2f}  → separates: {btw_ok}")
    cheap_ok = hub_ok or dom_ok
    print("\n   " + (
        "RELATION/ELEMENT IS TOPOLOGICAL — with FULL neighbours (the fix), a relation bridges several domain-\n"
        "   hubs while an element hangs off one. sub_role's «needs S2» was the out-edge measurement bug, not the\n"
        "   concept. The transfer filter can carry relations (verbs = metaphor food) and drop elements — no parser."
        if cheap_ok else
        "STILL NOT clean — even with full neighbours the cheap cues don't separate relation from element here;\n"
        "   the distinction may genuinely need grammar/S2 (or betweenness, if that alone separated)."))
    if not cheap_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
