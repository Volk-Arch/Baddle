"""ego_embedding_probe — does the metric zoo collapse into ONE ego-vector? (Igor's litmus)

Igor 2026-06-24: «не многовато ли дизайна — не решается ли всё эмерджентно из одного? растут как срезы 1
архитектуры.» The zoo — star-score · degree · role_class · gap-cut · ego_clusters — are all projections of ONE
object: the node's EGO-NET (its local subgraph). Igor's image: a topological EMBEDDING, like a semantic vector
but for ROLE. The cleanest such embedding is the SPECTRUM of the ego-net (eigenvalues of the local adjacency
matrix): one vector, a shape-invariant, containing star (star-ness) + degree (width) + clustering as facets.

Test: ego_vector(word) = top-k |eigenvalues| of its ego-net adjacency, normalised. Then check it does what
the whole zoo did:
  · centre~centre / container~container / periphery~periphery across domains — ISOMORPHIC per role (one vector);
  · centre~container LOW — the spectrum tells them apart (the weight-profile couldn't — needed degree too);
  · so the single ego-vector SUBSUMES star+degree+class. If it holds, the zoo collapses to one primitive.

Pure topology, no embedder, no Runtime.

Run:  python scripts/ego_embedding_probe.py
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
    sents = []
    for d in DOMAINS.values():
        for p in d["periph"]:
            sents += [f"{d['centre']} {p}"] * 3
        sents.append(f"{d['container']} {d['centre']} " + " ".join(d["periph"]))
        sents.append(f"{d['container']} {d['centre']}")
        for c in d["context"]:
            sents.append(f"{d['container']} {c}")
    return sents


def cooc(sentences):
    co = {}
    for s in sentences:
        toks = sorted(set(_tokens(s)))
        for a, b in itertools.combinations(toks, 2):
            co.setdefault(a, {})[b] = co.setdefault(a, {}).get(b, 0.0) + 1.0
            co.setdefault(b, {})[a] = co.setdefault(b, {}).get(a, 0.0) + 1.0
    return co


def ego_vector(co, word, k=6):
    """Topological embedding = spectrum of the ego-net. Build the local adjacency over {word + neighbours},
    take the top-k |eigenvalues|, normalise (scale-invariant). One vector — star/degree/clustering as facets."""
    nb = list(co.get(word, {}))
    if not nb:
        return None
    nodes = [word] + nb
    idx = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for a in nodes:
        for b, w in co.get(a, {}).items():
            if b in idx:
                A[idx[a], idx[b]] = w
    ev = np.sort(np.abs(np.linalg.eigvalsh(A)))[::-1][:k]
    ev = np.pad(ev, (0, max(0, k - len(ev))))
    return ev / (ev.max() or 1.0)


def cos(a, b):
    return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))


def main() -> None:
    co = cooc(build_corpus())
    centres = [d["centre"] for d in DOMAINS.values()]
    containers = [d["container"] for d in DOMAINS.values()]
    periphs = [d["periph"][0] for d in DOMAINS.values()]
    vec = {w: ego_vector(co, w) for w in centres + containers + periphs}

    def within(words):
        v = [cos(vec[a], vec[b]) for a in words for b in words if a < b and vec[a] is not None and vec[b] is not None]
        return float(np.mean(v)) if v else float("nan")

    def across(wa, wb):
        return float(np.mean([cos(vec[a], vec[b]) for a in wa for b in wb if vec[a] is not None and vec[b] is not None]))

    print("── ego-vector (ego-net spectrum) per role ──")
    for name, ws in [("CENTRE", centres), ("CONTAINER", containers), ("PERIPHERY", periphs)]:
        print(f"   {name:<10} e.g. {ws[0]:<9} {np.round(vec[ws[0]], 2)}")

    cc, kk, pp = within(centres), within(containers), within(periphs)
    c_k, c_p = across(centres, containers), across(centres, periphs)
    print("\n── isomorphism (one vector replacing the zoo) ──")
    print(f"   centre~centre       {cc:+.3f}")
    print(f"   container~container {kk:+.3f}")
    print(f"   periphery~periphery {pp:+.3f}")
    print(f"   centre~container    {c_k:+.3f}   (must be LOWER — spectrum tells them apart)")
    print(f"   centre~periphery    {c_p:+.3f}")

    print("\n── verdict ──")
    iso = cc > 0.9 and kk > 0.9 and pp > 0.9
    separates = (cc - c_k > 0.1) and (cc - c_p > 0.1)
    print(f"   roles isomorphic per class: {iso}   |   centre distinct from container+periphery: {separates}")
    print("   " + (
        "ZOO COLLAPSES — one ego-vector (the ego-net spectrum) is isomorphic within a role across domains AND\n"
        "   separates centre / container / periphery, subsuming star + degree + class. The metrics were facets\n"
        "   of this single object — role/analogy = ego-vector similarity, one primitive. Refactor candidate."
        if iso and separates else
        "DOESN'T fully collapse — " + ("roles not isomorphic per class. " if not iso else "")
        + ("ego-vector didn't separate centre from container/periphery. " if not separates else "")
        + "The spectrum loses something the (star, degree) pair kept; the zoo (or a richer vector) is justified."))
    if not (iso and separates):
        sys.exit(1)


if __name__ == "__main__":
    main()
