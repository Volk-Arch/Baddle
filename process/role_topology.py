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

import numpy as np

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
    """Topological role VECTOR of `word` = (star, degree, clustering), read from the co-occ neighbourhood, or
    None if too little neighbourhood. The role is ONE multi-dim relative vector (Igor's litmus, role_vector_
    probe; ego_embedding_probe: a pure spectrum can't — needs RELATIVE axes): star = centre-ness (dominates
    its neighbours), degree = container-ness (breadth), clustering = periphery (sits in a connected clump).
    `role_class` = a region of it; `role_match` = vector similarity. Open axes (asym = source/sink) EXTEND the
    vector, not the mechanism. Substrate-relative — no magic floor.

    ⊙ Context-role refit reverted (2026-06-24): the dominant-cluster fix collapses a true container→centre
    (its role IS breadth); container vs polysemy is open — a future axis (n-contexts), not a new mechanism."""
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
    clustering = (sum(1.0 for a, b in pairs if co.get(a, {}).get(b, 0.0) > 0) / len(pairs)) if pairs else 0.0
    return float(star), len(nb), float(clustering)


def _rel_vector(rt, word: str):
    """Scale-invariant role vector — axes normalised to the LOCAL max among the word + its neighbours, so a
    POOR centre (папа, star 2.1) and a RICH centre (солнце, star 3.9) land in the same place (Igor's scale
    principle; analogy_enrich_probe): star_rel ≈ 1 at a local-max centre, degree_rel ≈ 1 at a local-max
    container. clustering already ∈ [0,1]. This is what makes vector similarity match across a knowledge gap."""
    r = node_role(rt, word)
    if r is None:
        return None
    co = getattr(rt, "_word_cooc", {})
    nb = [x for x in (node_role(rt, n) for n in co.get(word, {})) if x]
    if not nb:
        return None
    max_star = max([r[0]] + [x[0] for x in nb]) or 1.0
    max_deg = max([r[1]] + [x[1] for x in nb]) or 1.0
    return np.array([r[0] / max_star, r[1] / max_deg, r[2]])


def role_class(rt, word: str):
    """Region of the role-vector: CENTRE = local-max star (star_rel ≈ 1), CONTAINER = local-max degree
    (degree_rel ≈ 1), else PERIPHERY. Scale-invariant (relative axes) — a poor centre and a rich centre share
    the region though their absolute star differs. A read-out of the vector, not a separate mechanism."""
    v = _rel_vector(rt, word)
    if v is None:
        return None
    star_rel, deg_rel, _clust = v
    if star_rel >= 1.0 - 1e-9:
        return "centre"
    if deg_rel >= 1.0 - 1e-9:
        return "container"
    return "periphery"


def role_match(rt, word: str, k: int = 4):
    """Role-mates of `word` — words in the SAME role-REGION (role_class) in OTHER local clusters, RANKED by
    role-VECTOR closeness. The region is the gate (keeps periphery/container out, so the channel stays
    orthogonal to the embedder — topology_match_probe; raw vector-similarity let periphery leak in); the
    vector ranks within it. role_class and the vector are the SAME object — a region of it and a point in it.
    Scale-invariant via the relative axes (a poor centre matches a rich one). Returns [(other_word, distance), …]."""
    co = getattr(rt, "_word_cooc", None)
    if not co:
        return []
    cls = role_class(rt, word)
    v0 = _rel_vector(rt, word)
    if cls is None or v0 is None:
        return []
    n0 = float(np.linalg.norm(v0)) or 1.0
    own = set(co.get(word, {})) | {word}
    out = []
    for w in co:
        if w in own or role_class(rt, w) != cls:   # region gate — same role only
            continue
        v = _rel_vector(rt, w)
        if v is None:
            continue
        sim = float(v @ v0 / ((float(np.linalg.norm(v)) or 1.0) * n0))
        out.append((w, sim))
    out.sort(key=lambda t: -t[1])                  # rank by vector closeness within the region
    return [(w, 1.0 - s) for w, s in out[:k]]      # (word, distance) for the callers
