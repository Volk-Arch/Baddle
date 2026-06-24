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
    word has too little neighbourhood to have a shape yet. Substrate-relative by nature — no magic floor."""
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


def role_match(rt, word: str, k: int = 4):
    """Words that play the SAME topological role as `word` — close in (star-score, degree) — sorted by role
    distance. These are the structural analogues (папа → солнце, столица): same role, OTHER domain. The
    channel is orthogonal to the embedder (which would return domain-mates мама/сын), so the caller filters
    by embedding-FAR to keep only cross-domain analogues. Returns [(other_word, role_distance), …]."""
    co = getattr(rt, "_word_cooc", None)
    r0 = node_role(rt, word)
    if not co or r0 is None:
        return []
    s0, d0 = r0
    out = []
    for w in co:
        if w == word:
            continue
        r = node_role(rt, w)
        if r is None:
            continue
        s, d = r
        out.append((w, abs(s - s0) + 0.3 * abs(d - d0)))   # role distance: star dominant, degree secondary
    out.sort(key=lambda t: t[1])
    # Cut at the largest GAP in role-distance — role-mates are the tight LOW cluster (papa~солнце~столица at
    # ~0, then a jump to the periphery). Substrate-relative, not a top-k guess: returns ONLY true same-role
    # words, so the recall side doesn't rake in role-distant neighbours that the embedder already covers.
    if len(out) >= 2:
        dists = [d for _, d in out]
        gaps = [(dists[i + 1] - dists[i], i) for i in range(len(dists) - 1)]
        big, idx = max(gaps)
        if big > 1e-6:
            out = out[: idx + 1]
    return out[:k]
