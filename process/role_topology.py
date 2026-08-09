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

# Cold-start PRIOR — a short stop-list of function words, dropped at ingest. At SCALE the salience gate in
# `role_class` (max(clustering,|asym|)) drops these by their OWN topology (neighbourhood scatters → low
# clustering, asym→0), making the list redundant. But on a SMALL from-scratch corpus the topology signal is
# sparse and can INVERT (a function word in few tight contexts looks connected; a content word spread thin looks
# scattered — probed: «отлив»≡«почему» on a fresh substrate), so the gate alone mis-fires. This prior bootstraps
# the cold start and the substrate OUTGROWS it as it reads more — NOT a крестыль (Igor 2026-06-26; do not re-cut,
# the showcase regressed when removed). See docs/relational-topology.md § «Оговорка о масштабе».
_STOP = {
    "в", "на", "и", "по", "с", "к", "у", "о", "не", "что", "как", "это", "за", "из", "для", "от", "до",
    "со", "об", "же", "бы", "ли", "да", "нет", "был", "была", "были", "быть", "есть", "весь", "вся", "все",
    "всё", "этот", "эта", "эти", "тот", "так", "там", "тут", "уже", "ещё", "его", "её", "их", "мой", "наш",
    "вместе", "друг", "друга", "около", "между", "очень", "слишком", "снова", "опять", "потом",
}
_MIN_NEIGHBOURS = 2     # a role needs a neighbourhood; below this there's no shape to read
_AMONG_FLOOR = 0.3      # smooths the star ratio so a 2-neighbour node with one weak edge doesn't blow up
_CACHE_MISS = object()  # sentinel — None is a VALID node_role result, so it can't double as a cache miss


def _tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[а-яёa-z]+", (s or "").lower()) if w not in _STOP and len(w) >= 3]


def accumulate_cooc(rt, sentences) -> None:
    """Grow DIRECTED word co-occurrence — `co[a][b]` = a appears BEFORE b in a sentence (word order = the
    source→sink direction). The SYMMETRIC weight `_sym` feeds star/degree/clustering (undirected shape — the
    old symmetric count == sym of the directed one, so those axes are unchanged); the in/out imbalance feeds
    the new `asym` axis (source +, sink −). `_word_cooc_in` mirrors in-edges so in-degree stays cheap."""
    co = getattr(rt, "_word_cooc", None)
    if co is None:
        co = rt._word_cooc = {}
    inc = getattr(rt, "_word_cooc_in", None)
    if inc is None:
        inc = rt._word_cooc_in = {}
    rt.__dict__.pop("_node_role_cache", None)      # co-occ changes → roles change → drop both caches
    rt.__dict__.pop("_ego_cache", None)
    # …and the ADJACENCY model, which is a different thing entirely. `co[a][b]` above means «a occurred
    # somewhere BEFORE b in this sentence» — at any distance — which is exactly what the topological role
    # needs (a neighbourhood, not an order). It is NOT «b follows a», and reading a sentence forward
    # needs precisely that: what comes NEXT. Building the stumble on the co-occurrence map let a word
    # five places away count as a prediction; `nxt[a][b]` counts only true neighbours.
    nxt = getattr(rt, "_word_next", None)
    if nxt is None:
        nxt = rt._word_next = {}
    for s in sentences:
        toks = _tokens(s)                          # order PRESERVED (list, not set) — direction needs it
        for i in range(len(toks) - 1):             # immediate successors — the reading model
            a, b = toks[i], toks[i + 1]
            if a != b:
                nxt.setdefault(a, {})[b] = nxt.setdefault(a, {}).get(b, 0.0) + 1.0
        seen = set()
        for i in range(len(toks)):
            for j in range(i + 1, len(toks)):
                a, b = toks[i], toks[j]
                if a == b or (a, b) in seen:       # one directed edge per ordered pair per sentence
                    continue
                seen.add((a, b))
                co.setdefault(a, {})[b] = co.setdefault(a, {}).get(b, 0.0) + 1.0
                inc.setdefault(b, {})[a] = inc.setdefault(b, {}).get(a, 0.0) + 1.0


def reading_surprise(rt, text: str, window: int = 2) -> "dict | None":
    """Read a sentence WORD BY WORD, predicting each next word — and stumble where prediction breaks.

    Until now a message was judged whole: one surprise number for the entire turn, computed once it had
    all arrived. But that is not how a sentence is met. It is READ, and the reader is running ahead of
    it — so an odd word planted mid-sentence should JOLT, exactly there, even when the turn as a whole
    is about a familiar subject. (Igor: «пусть читает и предсказывает по мере чтения того что написали
    — чтобы удивлялся на вставленные в текст неожиданные слова.» Not while it is being TYPED — reading
    what was written, which is a different thing and the right one.)

    Reads the ADJACENCY model (`_word_next[a][b]` — how often b came IMMEDIATELY after a), grown from
    every sentence the substrate ever ingested and persisted across lives. It used to read `_word_cooc`,
    which counts «a occurred somewhere before b» at ANY distance — so a word five places away scored as
    a prediction, and «предсказание следующего слова» was a claim the model could not support. The
    co-occurrence map keeps its own (correct) job: the topological ROLE, which wants a neighbourhood,
    not an order. The last two words are the context; a longer one is not a next-word model.

    A word's surprise is RELATIVE to what was expected instead (`1 − got/best`): 0 when it is precisely
    what the context led to, 1 when nothing led there at all. Words the substrate has never met are
    skipped — an unknown word is NOVELTY, which already has its own channel; this measures a KNOWN word
    turning up where it does not belong, which is the other thing entirely (and the interesting one).

    Returns the worst stumble — {word, after, surprise, z} — or None (nothing read, or nothing known)."""
    toks = _tokens(text)
    nxt = getattr(rt, "_word_next", None) or {}
    co = getattr(rt, "_word_cooc", None) or {}
    if len(toks) < 2 or not nxt:
        return None
    worst = None
    for i in range(1, len(toks)):
        w = toks[i]
        if w not in co and w not in (getattr(rt, "_word_cooc_in", None) or {}):
            continue                                   # never met it — that is novelty, not violation
        expect: dict = {}
        for c in toks[max(0, i - window):i]:           # the word(s) just read — what follows THEM
            for b, n in (nxt.get(c) or {}).items():
                expect[b] = expect.get(b, 0.0) + float(n)
        if not expect:
            continue
        best = max(expect.values())
        if best <= 0:
            continue
        s = 1.0 - min(1.0, expect.get(w, 0.0) / best)  # 0 = exactly expected · 1 = nothing led here
        if worst is None or s > worst["surprise"]:
            worst = {"word": w, "after": toks[i - 1], "surprise": float(s)}
    if worst is None:
        return None
    # Substrate-relative, as everywhere else: a stumble counts when it stands out from the substrate's
    # OWN reading — most words are unsurprising, so an absolute bar would either shout constantly or
    # never at all. Judge BEFORE absorbing this sample (judge-then-absorb, the form-gate order).
    n = int(getattr(rt, "_read_pe_n", 0))
    mean = float(getattr(rt, "_read_pe_mean", 0.0))
    m2 = float(getattr(rt, "_read_pe_m2", 0.0))
    z = 0.0
    if n >= 8:
        sd = max(1e-6, max(0.0, m2 - mean ** 2) ** 0.5)   # clamp: rounding can push the variance below 0
        z = (worst["surprise"] - mean) / sd
    rt._read_pe_n = n + 1
    rt._read_pe_mean = mean + (worst["surprise"] - mean) / (n + 1)
    rt._read_pe_m2 = m2 + (worst["surprise"] ** 2 - m2) / (n + 1)
    worst["z"] = float(z)
    return worst


def load_cooc(rt, co: dict, nxt: "dict | None" = None) -> None:
    """Restore the directed co-occ store from a bundle and rebuild the in-edge mirror
    as its transpose. Only `_word_cooc` (out-edges, `co[a][b]` = a-before-b count) is
    persisted — `_word_cooc_in` is DERIVED, never written to disk, so there's one
    source of truth and the mirror can't drift from it (this is why the bundle holds
    half the data). A reset / missing-key load passes `{}` → an empty store.

    `nxt` = the ADJACENCY model (`_word_next`), a separate store with a separate job: what word
    actually FOLLOWS what. Reading forward needs it, and it must survive a restart like everything
    else the substrate learns — otherwise the reader is illiterate every boot."""
    rt._word_next = {a: dict(nbrs) for a, nbrs in (nxt or {}).items()}
    rt._word_cooc = {a: dict(nbrs) for a, nbrs in (co or {}).items()}
    inc: dict = {}
    for a, nbrs in rt._word_cooc.items():
        for b, w in nbrs.items():
            inc.setdefault(b, {})[a] = w
    rt._word_cooc_in = inc
    rt.__dict__.pop("_node_role_cache", None)      # fresh co-occ → drop any stale role/ego caches
    rt.__dict__.pop("_ego_cache", None)


def _sym(co, a, b):
    """Undirected weight between a and b = both directions of the directed co-occ."""
    return co.get(a, {}).get(b, 0.0) + co.get(b, {}).get(a, 0.0)


def _neighbours(co, inc, word):
    """All neighbours of `word` — out-edges (co) ∪ in-edges (inc)."""
    return set(co.get(word, {})) | set(inc.get(word, {}))


def ego_components(rt, word: str, min_size: int = 2):
    """Substantial connected components of `word`'s ego-net — neighbours linked when they co-occur (_sym > 0),
    largest first. Each component is ONE context/sense the word lives in. ONE component (+ loose singletons) =
    a coherent neighbourhood: a centre or a CONTAINER (keep the aggregate role — its breadth is real). N ≥ 2 =
    POLYSEMY: атом-ядро / linux-ядро / клетка-ядро never co-occur, so they fall into disjoint components.
    Singletons (loose context — «семья дом») are dropped: they're satellites, not senses. This is the
    discriminator degree CAN'T be (container & polysemy are both wide — container_polysemy_probe)."""
    # Cache ALL components (down to singletons); filter by min_size on read. Deterministic for a fixed
    # co-occ; is_relation (min_size=1) calls this over the whole vocab in role_match while node_role's context
    # read calls it too — same O(vocab·nb²) blowup as node_role. Invalidated with the role cache on co-occ change.
    cache = rt.__dict__.setdefault("_ego_cache", {})
    allc = cache.get(word, _CACHE_MISS)
    if allc is _CACHE_MISS:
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
        allc = cache[word] = sorted(comps.values(), key=len, reverse=True)
    return [c for c in allc if len(c) >= min_size]


def is_relation(rt, word: str) -> bool:
    """Is `word` a RELATION (predicate), not a domain ENTITY? A relation bridges HUBS across domains — «греет»
    sits with солнце/печь/костёр (centres of different domains that don't co-occur), so its neighbours scatter
    into ISOLATED singletons with NO cohesive domain of its own: ≥2 ego-components, ALL singletons. An entity
    (centre/element) keeps a real domain cluster (a substantial component) — even солнце, whose relations attach
    as singletons, holds its {земля,марс,юпитер} core, so it is NOT flagged. Topological — the relation/element
    cue (relation_signature_probe: sub_role's «needs S2» was an out-edge measurement bug, not the concept).
    Used three ways: filter the transfer (`transfer_relations`), clean the role-vector scale (`_rel_vector`),
    and gate role-match candidates (a relation isn't an entity's role-mate)."""
    comps = ego_components(rt, word, min_size=1)
    return len(comps) >= 2 and all(len(c) == 1 for c in comps)


def _context_neighbours(rt, word, context):
    """The neighbour set a role is read over. `context=None` → ALL neighbours (the aggregate role, back-compat).
    With a `context` (the co-present words) AND the word polysemous (≥ 2 substantial components), restrict to
    the component(s) the context words fall in — the active SENSE. A coherent word (< 2 components: a centre or
    a container) is NEVER split — narrowing a container to one cluster collapses it to a centre (the 82cb849
    trap). So context only disambiguates a genuine polysemy; it leaves a true container's breadth intact."""
    co = getattr(rt, "_word_cooc", {})
    inc = getattr(rt, "_word_cooc_in", {})
    nb = list(_neighbours(co, inc, word))
    if not context:
        return nb
    comps = ego_components(rt, word)
    if len(comps) < 2:                                 # centre / container — role IS the whole breadth
        return nb
    ctx = set(context)
    hit = [c for c in comps if ctx & set(c)]
    if not hit:                                        # context doesn't disambiguate → fall back to aggregate
        return nb
    sense = set().union(*hit)
    return [n for n in nb if n in sense]


def asym_over(co, inc, node, nb) -> float:
    """ОСЬ НАПРАВЛЕННОСТИ, отдельно от осей ФОРМЫ — источник +1 … сток −1.

    ⊙⊙⊙⊙ Зачем отдельно. `star` и `clustering` читаются по ПАРАМ соседей, поэтому им нужна
    окрестность, и `_MIN_NEIGHBOURS` для них верен. Направленность же определена уже при ОДНОМ
    ребре: кто источник, а кто сток, видно из одного отношения. Держать их под общим порогом —
    значит отказывать в величине, которой порог не нужен, и отказ этот МОЛЧАЛИВЫЙ (None → нули).
    ⚠ Это не послабление порога: `_role_over` ниже возвращает None ровно как раньше, слово в слово.
    Новое только то, что оси направленности можно спросить ОТДЕЛЬНО — и первым спросил граф ЧАСТЕЙ
    предмета, где у части из двух ровно один сосед и роль поэтому не читалась НИКОГДА."""
    out_w = sum(co.get(node, {}).get(n, 0.0) for n in nb)
    in_w = sum(inc.get(node, {}).get(n, 0.0) for n in nb)
    return float((out_w - in_w) / (out_w + in_w + 1e-9))


def _role_over(co, inc, word, nb):
    """Role vector (star, degree, clustering, asym) over a GIVEN neighbour set — all neighbours = the aggregate
    role, one ego-component = a single sense. Factored out of node_role so a context can pick the sense; the
    asym sums in/out over THESE neighbours only (the whole set reproduces the old global imbalance exactly)."""
    if len(nb) < _MIN_NEIGHBOURS:
        return None
    to_v = sum(_sym(co, word, n) for n in nb) / len(nb)                 # symmetric weight → shape axes
    pairs = list(itertools.combinations(nb, 2))
    among = (sum(_sym(co, a, b) for a, b in pairs) / len(pairs)) if pairs else 0.0
    star = to_v / (among + _AMONG_FLOOR)
    clustering = (sum(1.0 for a, b in pairs if _sym(co, a, b) > 0) / len(pairs)) if pairs else 0.0
    return float(star), len(nb), float(clustering), asym_over(co, inc, word, nb)


def node_role(rt, word: str, context=None):
    """Topological role VECTOR of `word` = (star, degree, clustering, asym), read from the co-occ neighbourhood,
    or None if too little neighbourhood. The role is ONE multi-dim relative vector (Igor's litmus, role_vector_
    probe; ego_embedding_probe: a pure spectrum can't — needs RELATIVE axes): star = centre-ness (dominates its
    neighbours), degree = container-ness (breadth), clustering = periphery (sits in a connected clump), asym =
    DIRECTIONALITY (source +1 / sink −1, off the directed co-occ — «солнце плавит лёд» → солнце +, лёд −).
    `role_class` = a region of it; `role_match` = vector similarity. Substrate-relative — no magic floor.

    `context` (the co-present words) picks the active SENSE of a POLYSEMOUS word: its role within the matching
    ego-component, not the aggregate smear (context_role_probe — the role is a property of the token-IN-context,
    not the word; aggregating senses inflates degree into a false container). context=None → the aggregate."""
    co = getattr(rt, "_word_cooc", None)
    if not co:
        return None
    # Cache the aggregate (context=None) role — it's deterministic for a fixed co-occ, and role_match calls
    # node_role over the WHOLE vocab while _rel_vector re-calls it for every neighbour (shared neighbours
    # recomputed many times) → O(vocab·nb) node_role calls, each O(nb²). With books in co-occ (vocab ~950)
    # this made role_match seconds-per-turn. The cache collapses it to one node_role per word; invalidated
    # whenever co-occ changes (accumulate_cooc / load_cooc). Context-specific reads aren't cached (rare, sense-
    # split per query).
    if context is None:
        cache = rt.__dict__.setdefault("_node_role_cache", {})
        hit = cache.get(word, _CACHE_MISS)
        if hit is not _CACHE_MISS:
            return hit
    inc = getattr(rt, "_word_cooc_in", {})
    r = _role_over(co, inc, word, _context_neighbours(rt, word, context))
    if context is None:
        cache[word] = r
    return r


def _rel_vector(rt, word: str, context=None):
    """Scale-invariant role vector — axes normalised to the LOCAL max among the word + its neighbours, so a
    POOR centre (папа, star 2.1) and a RICH centre (солнце, star 3.9) land in the same place (Igor's scale
    principle; analogy_enrich_probe): star_rel ≈ 1 at a local-max centre, degree_rel ≈ 1 at a local-max
    container. clustering ∈ [0,1] and asym ∈ [−1,1] need no rescale — already relative. 4 axes: star_rel,
    degree_rel, clustering, asym (direction). `context` picks a polysemous word's sense (node_role); the
    neighbours' roles stay aggregate — they only set the local-max scale. This is what makes vector similarity
    match across a knowledge gap."""
    r = node_role(rt, word, context)
    if r is None:
        return None
    # Scale reference = the LOCAL neighbourhood, which under a context IS the sense (normalising against the
    # whole ego-net would let a hub from ANOTHER sense, e.g. галактика, demote a clean centre of THIS one).
    # Exclude RELATION-neighbours too: a relation is a meta-centre (it out-stars the hubs it bridges — греет
    # star 10 ≫ солнце), so counting it in the local max would demote a true domain-centre to container
    # (richness_transfer_probe). The word's OWN role keeps all neighbours; only the max-scale drops relations.
    nb = [x for x in (node_role(rt, n) for n in _context_neighbours(rt, word, context)
                      if not is_relation(rt, n)) if x]
    if not nb:
        return None
    max_star = max([r[0]] + [x[0] for x in nb]) or 1.0
    max_deg = max([r[1]] + [x[1] for x in nb]) or 1.0
    return np.array([r[0] / max_star, r[1] / max_deg, r[2], r[3]])


def role_class(rt, word: str, context=None):
    """Region of the role-vector: CENTRE = local-max star (star_rel ≈ 1), CONTAINER = local-max degree
    (degree_rel ≈ 1), else PERIPHERY. Scale-invariant (relative axes) — a poor centre and a rich centre share
    the region though their absolute star differs. A read-out of the vector, not a separate mechanism. With a
    `context` the region is read on the resolved SENSE (a polysemous word's in-context role), not the aggregate.

    SALIENCE GATE — a topological role is structurally SALIENT along at least one axis: a CONNECTED
    neighbourhood (high clustering → a domain centre/container) OR a consistent DIRECTION (high |asym| → a
    source/sink). A frequent FUNCTION word («кстати», «кто», «они») is NEITHER: its neighbours come from
    UNRELATED contexts (low clustering — scattered) AND it sits in no direction (low |asym| — co-occurs both
    before and after content). A scattered UNDIRECTED hub is a frequency artefact, not a role. The directed-
    source caveat is exactly why |asym| is in the gate, not clustering alone (role_degree_probe): «огонь» has
    4 ego-components and clustering 0.14 — it looks like a function word by cohesion, but it's asym +1 (a real
    source) and survives, while «привет/они» (asym ≈ 0) drop. Not a stop-list — служебные отсеиваются ИХ
    топологией (рассыпаны И ненаправлены). 0.5 = «salient past half-max on at least one structural axis»."""
    v = _rel_vector(rt, word, context)
    if v is None:
        return None
    star_rel, deg_rel, clustering, asym = v[0], v[1], v[2], v[3]
    if max(clustering, abs(asym)) < 0.5:
        return None                 # scattered AND undirected hub: a frequency artefact, no topological role
    if star_rel >= 1.0 - 1e-9:
        return "centre"
    if deg_rel >= 1.0 - 1e-9:
        return "container"
    return "periphery"


def role_match(rt, word: str, k: int = 4, context=None):
    """Role-mates of `word` — words in the SAME role-REGION (role_class) in OTHER local clusters, RANKED by
    role-VECTOR closeness. The region is the gate (keeps periphery/container out, so the channel stays
    orthogonal to the embedder — topology_match_probe; raw vector-similarity let periphery leak in); the
    vector ranks within it. role_class and the vector are the SAME object — a region of it and a point in it.
    Scale-invariant via the relative axes (a poor centre matches a rich one). Returns [(other_word, distance), …].

    `context` (the other co-present words of the input) resolves a polysemous QUERY to its active SENSE first —
    «банк река» reads the river-bank role, «банк деньги» the finance role, not the aggregate smear. A pure
    ENHANCEMENT: context=None keeps the aggregate behaviour unchanged (the no-context drift / probes)."""
    co = getattr(rt, "_word_cooc", None)
    if not co:
        return []
    cls = role_class(rt, word, context)
    v0 = _rel_vector(rt, word, context)
    if cls is None or v0 is None:
        return []
    n0 = float(np.linalg.norm(v0)) or 1.0
    own = set(co.get(word, {})) | {word}
    out = []
    for w in co:
        if w in own or is_relation(rt, w) or role_class(rt, w) != cls:   # same role only; a relation isn't an entity-mate
            continue
        v = _rel_vector(rt, w)
        if v is None:
            continue
        sim = float(v @ v0 / ((float(np.linalg.norm(v)) or 1.0) * n0))
        out.append((w, sim))
    out.sort(key=lambda t: -t[1])                  # rank by vector closeness within the region
    return [(w, 1.0 - s) for w, s in out[:k]]      # (word, distance) for the callers


def transfer_relations(rt, word: str) -> set:
    """The RELATIONS among `word`'s neighbours — the predicates an analogy carries to a sparse concept of the
    SAME role in another domain: «солнце греет/освещает» → «папа греет/освещает» (Gentner structure-mapping),
    dropping солнце's domain-elements (земля/марс — its world, not the form). The carried set enriches the
    sparse concept with FORM it never had. richness_transfer_probe."""
    co = getattr(rt, "_word_cooc", {})
    inc = getattr(rt, "_word_cooc_in", {})
    return {n for n in _neighbours(co, inc, word) if is_relation(rt, n)}
