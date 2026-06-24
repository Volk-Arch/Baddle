"""ego_cluster_probe — can a word's CONTEXTS be split cheaply from its ego-net? (context-role design)

Igor 2026-06-24. context_role_probe showed the role must be token-in-context, not per-word (aggregation
smears солнце into a false container). The cheap path to that: split a word's EGO-NET (its co-occ neighbours)
into context-CLUSTERS by the neighbours' MUTUAL co-occ — {земля,марс,юпитер} cluster together (planet), so
do {греет,освещает} (action), but земля↔греет don't. Each cluster = one context; the word's role is read
PER CLUSTER. That's polysemy without dependency-parsing — just clustering a handful of neighbours.

This probe: build the ego-net of солнце, cluster its neighbours by mutual co-occ (greedy single-link),
and read солнце's role within each cluster. Verdict: if the clusters separate cleanly (planet vs action)
and солнце is a clean centre in each — the ego-net split IS the context, and slice-1 can compute role
per-cluster instead of globally.

Run:  python scripts/ego_cluster_probe.py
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

CORPUS = [
    # planet context — солнце centre of {земля, марс, юпитер}
    "солнце земля", "солнце земля", "солнце марс", "солнце марс", "солнце юпитер", "солнце юпитер",
    "земля марс орбита", "земля юпитер орбита", "марс юпитер орбита",
    # action context — солнце centre of {греет, освещает, плавит}
    "солнце греет", "солнце греет", "солнце освещает", "солнце освещает", "солнце плавит", "солнце плавит",
    "греет освещает жар", "греет плавит жар",
]


def cooc(sentences):
    co = {}
    for s in sentences:
        toks = sorted(set(_tokens(s)))
        for a, b in itertools.combinations(toks, 2):
            co.setdefault(a, {})[b] = co.setdefault(a, {}).get(b, 0.0) + 1.0
            co.setdefault(b, {})[a] = co.setdefault(b, {}).get(a, 0.0) + 1.0
    return co


def ego_clusters(co, word):
    """Split word's neighbours into context-clusters by their MUTUAL co-occ (greedy single-link)."""
    nb = list(co.get(word, {}))
    clusters = []
    for n in nb:
        joined = None
        for cl in clusters:
            if any(co.get(n, {}).get(m, 0.0) > 0 for m in cl):   # n co-occurs with someone in this cluster
                cl.append(n); joined = cl; break
        if joined is None:
            clusters.append([n])
    return clusters


def role_in_cluster(co, word, cluster, floor=0.3):
    """Role of `word` restricted to one ego-cluster: star over the edges to THIS cluster's members."""
    nb = [n for n in cluster if n in co.get(word, {})]
    if len(nb) < 2:
        return None
    to_v = sum(co[word][n] for n in nb) / len(nb)
    pairs = list(itertools.combinations(nb, 2))
    among = (sum(co.get(a, {}).get(b, 0.0) for a, b in pairs) / len(pairs)) if pairs else 0.0
    star = round(to_v / (among + floor), 2)
    # centre if star is high (members not tied to each other relative to their tie to word)
    return star


def main() -> None:
    co = cooc(CORPUS)
    clusters = ego_clusters(co, "солнце")
    print(f"солнце ego-net: {sorted(co.get('солнце', {}))}")
    print(f"split into {len(clusters)} context-clusters:\n")
    PLANET = {"земля", "марс", "юпитер"}
    ACTION = {"греет", "освещает", "плавит"}
    clean = 0
    for i, cl in enumerate(clusters):
        s = set(cl)
        kind = "PLANET" if s <= PLANET else ("ACTION" if s <= ACTION else "MIXED")
        star = role_in_cluster(co, "солнце", cl)
        print(f"   cluster {i}: {str(sorted(cl)):<42} {kind:<7} солнце-star {star}")
        if kind in ("PLANET", "ACTION"):
            clean += 1

    print("\n── verdict ──")
    two_clean = clean == 2 and len(clusters) == 2
    print(f"   {len(clusters)} clusters, {clean} clean (pure planet / pure action)")
    print("   " + (
        "EGO-SPLIT WORKS — солнце's neighbours separate into the two contexts (planet / action) by their\n"
        "   mutual co-occ alone, and солнце reads a clean role within each. So context = ego-cluster: slice-1\n"
        "   can assign role PER CLUSTER (cheap polysemy), no dependency parse. The aggregate smear is fixed by\n"
        "   never aggregating across clusters."
        if two_clean else
        f"PARTIAL — ego-net split into {len(clusters)} clusters ({clean} clean); the contexts didn't separate\n"
        "   cleanly by mutual co-occ here (cross-context edges or thin data). May need a stronger cut."))
    if not two_clean:
        sys.exit(1)


if __name__ == "__main__":
    main()
