"""Topological ROLE of a node — the analogy channel orthogonal to the embedder (docs/relational-topology.md).

A word's role (centre / container / periphery) lives not in its vector but in the SHAPE of its co-occ
neighbourhood (proven probe-first 2026-06-23: topology_role / topology_extract / topology_nesting). The
embedder carries DOMAIN (папа~мама near); the topology carries ROLE (папа~солнце isomorphic, embedder 0.33).

THIS slice = birth: accumulate word co-occurrence as text is ingested, and read a node's role on demand:
  · star-score = (mean weight node↔neighbours) / (mean weight AMONG neighbours) — high = CENTRE of a star
    (its neighbours aren't tied to each other); low = the node sits among interconnected kin.
  · degree = distinct neighbours — high (with low star) = CONTAINER (holds the star + a wider context).
The recall-side MATCH (input → its role → same-role nodes across domains = structural analogue) is a later
slice. co-occ counts live on rt (in-memory for now; persistence = a later concern for cross-session growth).
"""
from __future__ import annotations

import re
import itertools

# function words co-occur with everything — they'd be false hubs; drop them
_STOP = {
    "в", "на", "и", "по", "с", "к", "у", "о", "не", "что", "как", "это", "за", "из", "для", "от", "до",
    "со", "об", "же", "бы", "ли", "да", "нет", "был", "была", "были", "быть", "есть", "весь", "вся", "все",
    "всё", "этот", "эта", "эти", "тот", "так", "там", "тут", "уже", "ещё", "его", "её", "их", "мой", "наш",
    "вместе", "друг", "друга", "около", "между", "очень", "слишком", "снова", "опять", "потом",
}
_MIN_NEIGHBOURS = 2     # a role needs a neighbourhood; below this there's no shape to read
_AMONG_FLOOR = 0.3      # smooths the star ratio so a 2-neighbour node with one weak edge doesn't blow up


def _tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[а-яёa-z]+", (s or "").lower()) if w not in _STOP and len(w) >= 3]


def accumulate_cooc(rt, sentences) -> None:
    """Grow word↔word co-occurrence counts from the ingested sentences (lightweight, on rt)."""
    co = getattr(rt, "_word_cooc", None)
    if co is None:
        co = rt._word_cooc = {}
    for s in sentences:
        toks = sorted(set(_tokens(s)))
        for a, b in itertools.combinations(toks, 2):
            co.setdefault(a, {})[b] = co.setdefault(a, {}).get(b, 0.0) + 1.0
            co.setdefault(b, {})[a] = co.setdefault(b, {}).get(a, 0.0) + 1.0


def node_role(rt, word: str):
    """Topological role of `word` = (star_score, degree) read from the co-occ neighbourhood, or None if the
    word has too little neighbourhood to have a shape yet. Substrate-relative by nature — no magic floor.

    ⊙ Context-role refit ATTEMPTED + reverted (2026-06-24): reading the role from the DOMINANT ego-cluster
    fixes a centre's aggregate smear (солнце false-container; context_role_probe / ego_cluster_probe) BUT
    breaks a true CONTAINER, whose role IS its breadth — narrowing to one cluster collapses container→centre
    (live_topology regression). Centre is cleanest in a narrow cluster, container cleanest in the wide
    aggregate. So context-role needs to TELL a true container (one connected cluster + context) from a
    polysemy smear (N disconnected clusters), not just take the dominant cluster. Open design."""
    co = getattr(rt, "_word_cooc", None)
    if not co:
        return None
    nb = list(co.get(word, {}))
    if len(nb) < _MIN_NEIGHBOURS:
        return None
    to_v = sum(co[word][n] for n in nb) / len(nb)
    pairs = list(itertools.combinations(nb, 2))
    among = (sum(co.get(n1, {}).get(n2, 0.0) for n1, n2 in pairs) / len(pairs)) if pairs else 0.0
    star = to_v / (among + _AMONG_FLOOR)
    return float(star), len(nb)


def role_class(rt, word: str):
    """Scale-invariant role CLASS — independent of how rich the neighbourhood is (Igor's scale principle;
    analogy_enrich_probe). A node is a CENTRE if its star-score is the LOCAL MAXIMUM among its neighbours
    (the periphery isn't tied to each other), a CONTAINER if its degree is the local max (it holds the whole
    config + a wider context), else PERIPHERY. So a POOR centre (папа, star 2.1) and a RICH centre (солнце,
    star 3.9) share the CENTRE class though their ABSOLUTE star differs — which is exactly what an analogy
    across a knowledge gap needs (role_match on absolute star failed to pair them)."""
    co = getattr(rt, "_word_cooc", {})
    r = node_role(rt, word)
    if r is None:
        return None
    star, deg = r
    nb = [x for x in (node_role(rt, n) for n in co.get(word, {})) if x]
    if not nb:
        return None
    if star >= max([star] + [s for s, _ in nb]) - 1e-9:
        return "centre"
    if deg >= max([deg] + [d for _, d in nb]) - 1e-9:
        return "container"
    return "periphery"


def role_match(rt, word: str, k: int = 4):
    """Role-mates of `word` — words of the SAME role-CLASS in OTHER local clusters (папа → солнце, столица).
    Scale-invariant: a poor centre matches a rich centre across the knowledge gap. The CLASS is the gate
    (so periphery/container don't leak in); ties broken by star-closeness. These are the structural analogues
    — same role, other domain, embedding-far (topology_match_probe: disjoint from the embedder's domain
    picks). Returns [(other_word, star_distance), …]."""
    co = getattr(rt, "_word_cooc", None)
    if not co:
        return []
    cls = role_class(rt, word)
    if cls is None:
        return []
    own = set(co.get(word, {})) | {word}
    s0 = node_role(rt, word)[0]
    mates = []
    for w in co:
        if w in own or role_class(rt, w) != cls:
            continue
        sw = node_role(rt, w)
        if sw:
            mates.append((w, abs(sw[0] - s0)))
    mates.sort(key=lambda t: t[1])
    return mates[:k]
