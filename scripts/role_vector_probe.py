"""role_vector_probe — does the role-vector extend by AXES, with directionality as one of them? (Igor's litmus)

Igor 2026-06-24. ego_embedding_probe showed the pure ego-net SPECTRUM is isomorphic per role but doesn't
SEPARATE roles (centre~periphery 1.0) — an absolute graph-invariant loses the RELATIVE position star carries.
But the role is already a vector — (star, degree). The question: extend it to a multi-dim RELATIVE vector and
let new structure be AXES, not new mechanisms. Crucially — does DIRECTIONALITY (source/sink) sit as one axis
(in/out asymmetry), so «solнце plavit lёd» vs «lёd plavit солнце» split by that coordinate, not a new subsystem?

Axes (all relative / local):
  · star      = (mean weight node↔neighbours) / (mean weight among neighbours)   — dominance (centre-ness)
  · degree    = #distinct neighbours (in+out)                                     — breadth (container-ness)
  · clustering= fraction of neighbour-pairs that are connected                    — periphery sits in a clump
  · asym      = (out_weight − in_weight) / (out+in)                               — SOURCE (+) vs SINK (−)

Verdict: each axis carries its facet — star splits the centre, degree the container, asym the source/sink.
Then «add directionality» = «add an axis», not «add a mechanism» — the role-vector extends, the zoo doesn't.

Pure topology (directed co-occ by word order), no embedder, no Runtime.

Run:  python scripts/role_vector_probe.py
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

from process.role_topology import _tokens  # noqa: E402

STATIC = (  # undirected roles — centre / container / periphery
    ["папа мама", "папа сын", "папа дочь"] * 3
    + ["семья папа мама сын дочь", "семья дом", "семья ужин", "семья праздник",
       "мама сын дочь"]
)
DIRECTED = (  # source → sink by word order
    ["солнце плавит лёд"] * 3 + ["огонь жжёт дрова"] * 3 + ["ветер гонит облако"] * 3
)
SOURCES = {"солнце", "огонь", "ветер"}
SINKS = {"лёд", "дрова", "облако"}


def directed_cooc(sentences):
    """co[a][b] = weight of a appearing BEFORE b in a sentence (directed)."""
    co = {}
    for s in sentences:
        toks = _tokens(s)                       # order preserved (list, not set)
        for i in range(len(toks)):
            for j in range(i + 1, len(toks)):
                co.setdefault(toks[i], {})[toks[j]] = co.setdefault(toks[i], {}).get(toks[j], 0.0) + 1.0
    return co


def main() -> None:
    co = directed_cooc(STATIC + DIRECTED)
    incoming = {}                               # in-edges, for degree + asym
    for a in co:
        for b, w in co[a].items():
            incoming.setdefault(b, {})[a] = incoming.get(b, {}).get(a, 0.0) + w

    def sym(a, b):
        return co.get(a, {}).get(b, 0.0) + co.get(b, {}).get(a, 0.0)

    def role_vector(word):
        nb = list(set(co.get(word, {})) | set(incoming.get(word, {})))   # in + out neighbours
        if len(nb) < 2:
            return None
        to_v = np.mean([sym(word, n) for n in nb])
        pairs = list(itertools.combinations(nb, 2))
        among = np.mean([sym(a, b) for a, b in pairs]) if pairs else 0.0
        star = to_v / (among + 0.3)
        degree = len(nb)
        clust = np.mean([1.0 if sym(a, b) > 0 else 0.0 for a, b in pairs]) if pairs else 0.0
        out_w = sum(co.get(word, {}).values())
        in_w = sum(incoming.get(word, {}).values())
        asym = (out_w - in_w) / (out_w + in_w + 1e-9)
        return dict(star=round(star, 2), degree=degree, clust=round(float(clust), 2), asym=round(asym, 2))

    print(f"{'word':<9}{'star':>6}{'degree':>8}{'clust':>7}{'asym':>7}   role")
    for w, role in [("папа", "CENTRE"), ("семья", "CONTAINER"), ("мама", "PERIPHERY"),
                    ("солнце", "SOURCE"), ("лёд", "SINK"), ("огонь", "SOURCE"), ("дрова", "SINK")]:
        v = role_vector(w)
        if v:
            print(f"{w:<9}{v['star']:>6}{v['degree']:>8}{v['clust']:>7}{v['asym']:>7}   {role}")

    papa, sem, mama = role_vector("папа"), role_vector("семья"), role_vector("мама")
    src = [role_vector(w)["asym"] for w in SOURCES if role_vector(w)]
    snk = [role_vector(w)["asym"] for w in SINKS if role_vector(w)]

    print("\n── verdict (each axis carries its facet) ──")
    star_splits = papa["star"] > sem["star"] and papa["star"] > mama["star"]
    deg_splits = sem["degree"] > papa["degree"] and sem["degree"] > mama["degree"]
    asym_splits = min(src) > 0 > max(snk)
    print(f"   star  → centre:    папа {papa['star']} > семья {sem['star']}, мама {mama['star']}  → {star_splits}")
    print(f"   degree→ container: семья {sem['degree']} > папа {papa['degree']}, мама {mama['degree']}  → {deg_splits}")
    print(f"   asym  → source/sink: sources {[round(s,2) for s in src]} > 0 > sinks {[round(s,2) for s in snk]}  → {asym_splits}")
    ok = star_splits and deg_splits and asym_splits
    print("   " + (
        "VECTOR EXTENDS BY AXES — star splits the centre, degree the container, and DIRECTIONALITY rides a\n"
        "   new axis (in/out asymmetry): source +, sink −. «Add directionality» = «add a coordinate», not a\n"
        "   mechanism. The role is ONE multi-dim vector; the open items (direction, context) are its axes."
        if ok else
        "PARTIAL — " + ("star didn't split centre. " if not star_splits else "")
        + ("degree didn't split container. " if not deg_splits else "")
        + ("asym didn't split source/sink. " if not asym_splits else "")))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
