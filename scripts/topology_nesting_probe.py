"""topology_nesting_probe — three roles from topology: CENTRE vs PERIPHERY vs CONTAINER (nestedness)

Igor 2026-06-23. topology_extract found CENTRE vs PERIPHERY. His other principle is NESTEDNESS: папа ⊂ семья
— small inside big. Container and centre BOTH tie to everything, so degree alone won't split them. The
distinguishing topology:
  · CENTRE   — its neighbours (periphery) are NOT tied to each other → a star → star-score HIGH.
  · CONTAINER— its neighbours (centre + periphery) ARE tied to each other (they form the star) → star-score
    LOW, and degree HIGH (it holds the whole configuration).
  · PERIPHERY— low degree, leans on the centre.

So (star-score, degree) should separate three classes, and profiles should be ISOMORPHIC per-role across
domains (every centre ~ every centre, every container ~ every container). No embedder — pure co-occ topology.

Run (real embedder for the contrast):  python scripts/topology_nesting_probe.py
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

DOMAINS = {
    "семья":   dict(centre="папа",    container="семья",   periph=["мама", "сын", "дочь"],
                    context=["дом", "ужин", "праздник"]),
    "система": dict(centre="солнце",  container="система", periph=["земля", "марс", "юпитер"],
                    context=["космос", "орбита", "галактика"]),
    "страна":  dict(centre="столица", container="страна",  periph=["город", "регион", "село"],
                    context=["граница", "народ", "история"]),
    "оркестр": dict(centre="дирижёр", container="оркестр", periph=["скрипка", "труба", "флейта"],
                    context=["концерт", "симфония", "зал"]),
    "клетка":  dict(centre="ядро",    container="клетка",  periph=["мембрана", "митохондрия", "рибосома"],
                    context=["ткань", "организм", "деление"]),
}


def build_corpus():
    """Generate sentences: the centre–periphery STAR recurs often; the container holds the whole config AND
    lives in a wider CONTEXT (Igor's scale principle — the container is broader, so its degree grows), while
    periphery–periphery stays weak (the star isn't washed into a clique)."""
    sents = []
    for d in DOMAINS.values():
        for p in d["periph"]:
            sents += [f"{d['centre']} {p}"] * 3        # star edge, strong
        sents.append(f"{d['container']} {d['centre']} " + " ".join(d["periph"]))   # container ⊇ all (rare)
        sents.append(f"{d['container']} {d['centre']}")                            # container–centre
        for c in d["context"]:                          # container in its WIDER context → broader, higher degree
            sents.append(f"{d['container']} {c}")
    return sents


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder

    co: dict[str, dict[str, float]] = {}
    for s in build_corpus():
        toks = sorted(set(s.split()))
        for a, b in itertools.combinations(toks, 2):
            co.setdefault(a, {})[b] = co.setdefault(a, {}).get(b, 0.0) + 1.0
            co.setdefault(b, {})[a] = co.setdefault(b, {}).get(a, 0.0) + 1.0

    def star_score(v):
        nb = list(co.get(v, {}))
        if len(nb) < 2:
            return 0.0
        to_v = np.mean([co[v][n] for n in nb])
        among = [co.get(n1, {}).get(n2, 0.0) for n1, n2 in itertools.combinations(nb, 2)]
        return float(to_v / ((np.mean(among) if among else 0.0) + 0.3))

    def profile(v, maxlen):
        ws = sorted(co.get(v, {}).values(), reverse=True)[:maxlen]
        ws = ws + [0.0] * (maxlen - len(ws))
        a = np.asarray(ws, dtype=float)
        return a / (a.max() or 1.0)

    centres = [d["centre"] for d in DOMAINS.values()]
    containers = [d["container"] for d in DOMAINS.values()]
    periphs = [d["periph"][0] for d in DOMAINS.values()]
    maxlen = max(len(co.get(v, {})) for v in co)

    def stat(words):
        return np.mean([star_score(w) for w in words]), np.mean([len(co.get(w, {})) for w in words])

    print(f"encoder: {type(enc).__name__}\n")
    print(f"{'role':<11}{'star-score':>11}{'degree':>8}")
    for name, ws in [("CENTRE", centres), ("CONTAINER", containers), ("PERIPHERY", periphs)]:
        s, d = stat(ws)
        print(f"{name:<11}{s:>11.2f}{d:>8.1f}")
    c_s, _ = stat(centres)
    k_s, k_d = stat(containers)
    p_s, _ = stat(periphs)

    def cos(a, b):
        return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))

    def mean_pairs(words):
        prof = {w: profile(w, maxlen) for w in words}
        v = [cos(prof[words[i]], prof[words[j]]) for i in range(len(words)) for j in range(i + 1, len(words))]
        return float(np.mean(v)) if v else float("nan")

    def cross(wa, wb):
        pa = {w: profile(w, maxlen) for w in wa}
        pb = {w: profile(w, maxlen) for w in wb}
        return float(np.mean([cos(pa[a], pb[b]) for a in wa for b in wb]))

    print("\n── profile isomorphism PER ROLE across domains (no embedder) ──")
    cc, kk, ck = mean_pairs(centres), mean_pairs(containers), cross(centres, containers)
    print(f"   centre~centre:       {cc:+.3f}")
    print(f"   container~container: {kk:+.3f}")
    print(f"   centre~container:    {ck:+.3f}   (different role — should be lower)")

    cen_deg, per_deg = stat(centres)[1], stat(periphs)[1]
    print("\n── verdict ──")
    # The role is a point in the 2-D topology (star-score, degree) — NOT the weight-profile (isomorphic per
    # domain but blind to nestedness). The three roles separate on DIFFERENT axes:
    #   CENTRE    — HIGH star (its neighbours, the periphery, aren't tied to each other → a clean star);
    #   CONTAINER — HIGH degree (it holds the whole config AND a wider context — Igor's scale principle);
    #   PERIPHERY — low on both (leans on the centre, narrow).
    centre_by_star = c_s > k_s * 1.5 and c_s > p_s * 1.5           # centre stands out by STAR
    container_by_degree = k_d > cen_deg * 1.3 and k_d > per_deg * 1.3   # container stands out by DEGREE
    iso = cc > 0.85 and kk > 0.85                                  # each role isomorphic across domains
    roles_split = centre_by_star and container_by_degree
    print(f"   star-score: CENTRE {c_s:.2f} ≫ CONTAINER {k_s:.2f}, PERIPHERY {p_s:.2f}  → centre by star: {centre_by_star}")
    print(f"   degree:     CONTAINER {k_d:.1f} ≫ CENTRE {cen_deg:.1f}, PERIPHERY {per_deg:.1f}  → container by degree: {container_by_degree}")
    print(f"   profiles isomorphic per role across domains (centre {cc:.2f}, container {kk:.2f}): {iso}")
    print("   " + (
        "NESTEDNESS EXTRACTS — (star-score, degree) give three distinct topological roles, each isomorphic\n"
        "   across domains: centre = high STAR, container = high DEGREE (holds the star + a wider context),\n"
        "   periphery = low both. «папа ⊂ семья» reads off co-occ topology alone, no embedder."
        if roles_split and iso else
        "PARTIAL — " + ("roles didn't split on (star, degree). " if not roles_split else "")
        + ("profiles not isomorphic per role. " if not iso else "")))
    if not (roles_split and iso):
        sys.exit(1)


if __name__ == "__main__":
    main()
