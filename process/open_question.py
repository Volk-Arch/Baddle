"""Open question — a GAP the substrate can't close on its own, held as an open loop
that SURFACES from the wave (not composed by the LLM).

#1 of the emergent-question cluster (docs/how-baddle-works.md §3b). When the substrate
meets something it can't resolve — high novelty + empty recall, bound to the user — that
unclosed gap is stored as an `open_question` graph node carrying the Zeigarnik charge
(Beta α=β=1, frontier = MAX variance, exactly like a fresh goal). It is auto-embedded
(graph.embedder callback), so it RESONATES back through scout / RAG when the topic returns,
and its high uncertainty pulls scout's seed selection — the question SURFACES by the
substrate's own dynamics, no LLM. The LLM only VERBALIZES the surfaced gap as a question
later (like listen_reply verbalizes resonance); WHAT to ask came from the wave.

A felt stamp (valence + state_phases) rides along so the gap can ALSO surface by
state-resonance (spontaneous recall), the way a charged memory does — «всплыло».

Litmus: reuses Zeigarnik open loops (process/goals) + the spontaneous/scout surfacing
that already exists. No new question engine — an open_question is an open loop of a
special kind; closing it (an answer) discharges the loop just like a goal outcome.
"""
from __future__ import annotations
from utils.swallow import swallowed

OPEN_Q_ALPHA = 1.0   # Zeigarnik frontier — same as a fresh goal: max variance = pull
OPEN_Q_BETA = 1.0

# A gap becomes a question when the input is OPEN (no closing substrate-relative recall)
# AND its FORM is readable (not alien key-mash) — «открытость × форма-своя» (see
# maybe_note_gap). Both halves mature with the substrate, so no charge/novelty floor is needed.
QUESTION_COOLDOWN_S = 90.0    # don't pepper — a surfaced question every ~1.5 min at most
# MY OWN VOICE — node types the causal window must never build on. Efference copy: what I said is not
# evidence about the world the way another's utterance is, and a wave that thinks about its own last
# reply predicts itself instead of them (`_absorb_own_utterance` states the same principle for the
# dialogue expectation). Named once so the seed retrieval and the spreading activation cannot drift
# apart — they did, and the reply came back one hop past the exclusion.
_OWN_VOICE_TYPES = frozenset({"baddle_response", "wave_response", "open_question"})
_CYCLE_MIN_NODES = 3          # portrait must hold ≥ this to read cycle_completion / theme_fit meaningfully (a
#                            # trivial 1-node portrait is degenerately «collected» 1.0 ≠ a real held thought).
QUESTION_SURFACE_PROX = 0.45  # state-resonance bar for an open gap to «всплыть» now
MAX_ASKS = 3                  # after this many asks an unanswered gap is let go
ANSWER_RESONANCE_MIN = 0.40   # user reply this close (cosine) to the question's topic = answered


def note_gap(rt, text: str, valence=None, state_phases=None, gap_kind: str = "semantic") -> int:
    """Store an unresolved gap as an `open_question` open loop. The text is what the
    substrate met and couldn't close (the user's utterance / action); the felt stamp
    lets it resurface by mood too. `gap_kind` records WHICH line broke — 'semantic' (line 1:
    nothing in memory settles it → «зачем/почему?»), 'flow' (line 2: a topic jump off the
    current thread → «а это к чему сейчас?»), or 'both' — so the verbalization can ask in
    kind. Returns the node id, or -1 on failure / empty text."""
    text = (text or "").strip()
    if not text:
        return -1
    extras = {
        "status": "open",
        "kind": "open_question",
        "gap_kind": gap_kind,
        "source_text": text[:300],
        "valence": (float(valence) if valence is not None else None),
        "state_phases": ([float(p) for p in state_phases] if state_phases is not None else None),
        "ask_count": 0,
    }
    try:
        qid = rt.graph.add_node(
            text[:300], node_type="open_question", topic="question", extras=extras)
    except Exception:
        return -1
    node = rt.graph.get_node(qid)
    if node is not None:
        # Seed the open-loop charge on the node's Beta — frontier (max variance) until
        # an answer resolves it. `_node_uncertainty` reads this as the Zeigarnik pull.
        node.alpha, node.beta = OPEN_Q_ALPHA, OPEN_Q_BETA
        node.confidence = round(node.alpha / (node.alpha + node.beta), 3)
    return qid


def _engages_via_role(rt, text, emb=None):
    """Ladder STEP 4 — «engaged by FORM, not orphan» (Igor 2026-06-23, docs/relational-topology.md §лестница). When
    steps 1-3 found NO standout node (no exact/causal match), the input may still land in a known ROLE-CLUSTER:
    its BACKGROUND-resonance (the retrieved set's MEAN — not the absent top) stands out above the substrate's
    OWN typical background. That is «дотянулся через форму» — a structural-analog cluster exists, so the thought
    isn't orphan, it's held by a role. Returns the cluster's nodes (densest neighbours — for analogy-context +
    graph integration) or None (truly orphan → question, step 5).

    Substrate-relative (own running background mean+σ, no magic floor — same shape as the surprise/urge gates;
    orphan_role_probe: a role-gap's background +0.23 separates from an alien's +0.09). Bootstraps silent until
    the substrate has a felt sense of «typical background»."""
    try:
        import numpy as _np
        from core.phase_memory import adaptive_resonance_threshold, _ADAPTIVE_MIN_SAMPLES
        t = (text or "").strip()
        if len(t) < 4:
            return None
        # Re-use the caller's embedding when given (chat.execute already encoded the turn — APIEmbedder is a
        # network call, so don't pay for it twice); fall back to encoding when called standalone (the probes).
        emb = _np.asarray(rt.text_encoder.encode(t) if emb is None else emb, dtype=float)
        hits = rt.graph.retrieve_similar(emb, top_k=24, min_similarity=0.0, scope="graph",
                                         exclude_types={"baddle_response", "wave_response", "open_question"})
        sims, nodes = [], []
        for nid, s in hits:
            node = rt.graph.get_node(nid)
            if node is not None and (getattr(node, "text", "") or "").strip() != t:
                sims.append(float(s)); nodes.append(node)
        if len(sims) <= _ADAPTIVE_MIN_SAMPLES:
            return None                            # too little to judge a cluster
        top, rest = sims[0], _np.asarray(sims[1:])
        bg = float(rest.mean())                    # background resonance = the role-cluster signal
        is_standout = top >= adaptive_resonance_threshold(rest)   # a near node = engaged directly (step 1)
        m = getattr(rt, "_role_bg_mean", None)
        a = 0.9
        if m is None:                              # bootstrap — no felt «typical background» yet
            rt._role_bg_mean, rt._role_bg_m2, rt._role_bg_n = bg, bg * bg, 1
            return None
        n = int(getattr(rt, "_role_bg_n", 1))
        m2 = float(getattr(rt, "_role_bg_m2", bg * bg))
        sd = max(0.0, m2 - m * m) ** 0.5
        # role-engaged = NO standout node, but the background stands out above the substrate's OWN typical
        # (a dense role-cluster). Judge against the moments BEFORE absorbing this one (judge-then-absorb).
        is_role = (not is_standout) and n >= 8 and bg > m + sd
        if not is_role:                            # standout & true-orphan train the baseline; a role-cluster
            rt._role_bg_mean = a * m + (1 - a) * bg    # is the OUTLIER and must not drag «typical» up
            rt._role_bg_m2 = a * m2 + (1 - a) * bg * bg
            rt._role_bg_n = n + 1
            return None                            # engaged by node (step 1) / truly orphan (step 5)
        kin = [nodes[i + 1] for i in range(len(rest)) if rest[i] >= bg]   # form-kin: neighbours at/above bg
        return kin[:4] or None
    except Exception:
        return None


def _portrait_disruption(bc, emb) -> float:
    """How poorly an input fits the held THEME = 1 − theme_fit. 0 = the input belongs to the theme we're
    holding, →1 = a topic-JUMP that resonates with nothing held. The ABSTRACTION floor (Igor 2026-06-22
    «тема = сумма волн / Фурье-моды держимого поля»): `theme_fit` reads the input's resonance with the
    held field AS A WHOLE, normalised by the theme's own coherence — substrate-relative, no magic absolute
    bar. Replaces 1−recognize-overlap (settle+nearest = MAX over ONE node + an encoder-dependent absolute
    bar 0.5, which blurred to ~0.5 for EVERYTHING on api — the царь-прогон finding: held-out in-theme and
    topic-jump both ~0.5, theme didn't hold). TELEMETRY / schema-probe readout now — the working-memory fray
    went EMERGENT (refresh-decay, dd95a35) and the flow-break question went FELT (input-surprise jolt), so
    this no longer DRIVES either; theme_fit itself still floors WM-chunking. Probe: schema_abstraction_probe."""
    import numpy as _np
    return float(_np.clip(1.0 - bc.theme_fit(bc._project(_np.asarray(emb, dtype=float))), 0.0, 1.0))


class _FlowFelt:
    """FELT jump-signal for the flow-break question (Igor 2026-06-22 — the LAST measured jump-driver to go).
    The brain does NOT compute a «topic-fit score» to decide whether to be surprised; it FEELS the jolt —
    novelty / prediction-error → LC-noradrenaline. So the signal is the input's SEMANTIC surprise against the
    CURRENT thread: `1 − cos(input, thread-EMA)` — a prediction-error vs what the thread led it to expect,
    taken AT THE SOURCE (the embedding, before diffusion), NOT off the chem level (ACh-thaw lesson: denoising
    makes noise look as big and inert as a real jolt).

    CONTEXTUAL, not global: it rides surprise-vs-the-thread (LC), not recognition-novelty-vs-all-memory
    (hippocampal `novelty`, the DA currency) — a topic-jump is a break with the CURRENT flow, and a familiar
    thing (велосипед we discussed yesterday) jumping into a dacha thread still breaks it though it's globally
    known. Measured: global novelty's jumps (0.69–0.86) overlap its continuations (≤0.64); the thread-surprise
    separates strictly (jumps ≥0.75, continuations ≤0.62). It replaced `_portrait_disruption` (1 − theme_fit),
    which SOFTENED on a wide held portrait — a clear jump scored disrupt 0.34 below an in-theme 0.45 and slipped.

    STAND-OUT bar — substrate-relative (mean+Kσ of its OWN thread-surprise, the shape of the autonomic
    `_urge_standout`, NOT an encoder-dependent magic floor) with OUTLIER REJECTION: only thread-level inputs
    (s ≤ bar) feed the background, so a run of topic-jumps can't drag the bar up after itself (the plain mean+kσ
    chased its own spikes — caught only the FIRST jump). The bar bakes in the UNCERTAINTY of its OWN estimate, so
    there is NO «warmup» constant (Igor «зачем вообще эта цифра»): the unbiased σ (Bessel n−1) + a prediction-
    interval √(1+1/n) inflate the bar while samples are few → it stays quiet until a felt sense of «typical»
    exists of itself, and tightens to mean+Kσ as evidence accrues. The ONLY floor is n≥2 (σ is undefined on one
    point) — a mathematical necessity, not a tuned threshold. This IS Igor's Beta-CI logic: few data → wide
    interval → high bar → silent; more data → the interval narrows → the bar can be crossed. Jump-robust +
    scale-free, and the «warmup» now EMERGES from the statistics instead of being picked. Probe: flow_line_probe."""
    _A_EMA = 0.6     # thread-EMA — the thread is the last few turns; adapts fast (a new topic BECOMES the thread)
    _K = 1.5         # stand-out bar = mean + K·σ (σ prediction-interval-inflated on few samples — no warmup const)

    def __init__(self):
        self.thread = None
        self.n = 0
        self.sx = self.sxx = 0.0               # running Σs / Σs² of THREAD-level surprise (outlier-rejected)
        self.last_s = self.last_bar = None     # ⊙окно: интроспекция, читают `flow_line_probe` и `tsar_dialogue`

    def breaks(self, emb) -> bool:
        import numpy as _np
        emb = _np.asarray(emb, dtype=float)
        if self.thread is None or self.thread.shape != emb.shape:
            self.thread = emb.copy()
            return False
        denom = (float(_np.linalg.norm(emb)) * float(_np.linalg.norm(self.thread))) or 1.0
        s = 1.0 - float(emb @ self.thread) / denom              # FELT surprise vs the thread (prediction-error)
        self.thread = self._A_EMA * self.thread + (1.0 - self._A_EMA) * emb   # the input joins the thread
        bar = None
        if self.n >= 2:                                         # σ is undefined on one point — the only floor
            mean = self.sx / self.n
            var = max(0.0, (self.sxx - self.sx * self.sx / self.n) / (self.n - 1))   # unbiased (Bessel n−1)
            bar = mean + self._K * var ** 0.5 * (1.0 + 1.0 / self.n) ** 0.5          # + prediction-interval widen
        self.last_s, self.last_bar = s, bar     # ⊙окно: интроспекция, читают `flow_line_probe` и `tsar_dialogue`
        jump = bool(bar is not None and s > bar)
        if not jump:                                            # OUTLIER REJECTION — only the thread feeds the bg
            self.n += 1
            self.sx += s
            self.sxx += s * s
        return jump


def _input_breaks_flow(rt, text: str) -> bool:
    """2nd line — TEMPORAL / flow break: a topic JUMP off the CURRENT thread, independent of whether the thing
    is semantically known. A familiar thing (line 1 closed) can still land OUT of nowhere — that discontinuity
    is its own question («а это к чему сейчас?»). Igor's «штраф за смену темы» as a SOURCE of a question, now
    FELT (the input's thread-surprise jolt) rather than a theme_fit measurement — see `_FlowFelt`. One felt
    sense per runtime, lazily made; no belief_core dependency (decoupled from working-memory capacity)."""
    try:
        t = (text or "").strip()
        if len(t) < 4:
            return False
        ff = getattr(rt, "_flow_felt", None)
        if ff is None:
            ff = rt._flow_felt = _FlowFelt()
        return ff.breaks(rt.text_encoder.encode(t))
    except Exception:
        return False


def _load_belief_window(rt, query_emb, k: int = 16) -> None:
    """RAM working memory (Igor 2026-06-17 RAM model → 2026-06-22 accretion). Two regimes, and which one
    runs EMERGES from PRESENCE, not a flag (Igor 2026-06-22): with the user HERE the window HOLDS an
    accreting phase PORTRAIT (working memory of the conversation) — RAG hits refresh, the rest decays by a
    WAVE-NATIVE fray (`max` of portrait DISRUPTION = «смена темы = разрушение портрета», and cycle-
    incompletion = a scattered portrait frays of itself, 962424); a hard topic-jump осыпает the old
    concepts = «забыл, о чём говорили». In SOLITUDE (rest) there is no conversation to hold — the drift
    pages in a CLEAN topical window for causal blуждание (else accreted unrelated concepts pollute
    causal_completion → false gaps). «Держу разговор пока собеседник тут; один — мысль блуждает.» Causal
    edges among the loaded set are re-planted each turn. Probe: live_working_memory_probe / belief_causal."""
    bc = getattr(rt.substrate, "belief_core", None)
    g = getattr(rt, "graph", None)
    if bc is None or g is None:
        return
    # min_similarity=0.3 — seed with nodes RELATED to the input (reject the unrelated → empty window
    # → #5 оторванность, not a false question). Measured: related input pulls a 0.2–0.85 tail, an
    # unrelated one sits ≤0.16 (belief_causal_probe data).
    def _loadable(node):
        # BAYES link: don't build causality on a node the substrate EXAMINED and REJECTED (Beta
        # belief < 0.4) — its causal edges aren't trusted. Untouched nodes (0.5 prior) load normally;
        # same bar as RAG grounding (ad1caea). So Bayes confidence gates what the causal wave is built on.
        # OWN VOICE: the type gate lives HERE, not only on the retrieval below, because the spreading
        # activation loads causal neighbours directly — and chat links a user turn to baddle's reply
        # with `followed_by`, so every reply came straight back one hop past the retrieval's exclusion.
        # Measured on a cold substrate: the held portrait carried 13 `baddle_response` nodes and the
        # ИТОГ led with baddle's own last words in 6 of 8 settles, so each «придумал» re-voiced the
        # previous reply. `_absorb_own_utterance` already states the principle — feeding my own words
        # back «would let it drift into self-echo, predicting myself instead of them»; it just wasn't
        # enforced where the window is built. One rule, one place, honoured by every load path.
        return (node is not None and node.embedding
                and str(getattr(node, "type", "")) not in _OWN_VOICE_TYPES
                and float(getattr(node, "confidence", 0.5)) >= 0.4)
    hits = g.retrieve_similar(query_emb, top_k=k, min_similarity=0.3, scope="graph",
                              exclude_types=set(_OWN_VOICE_TYPES))
    loaded = {}                                  # nid → projected phases (for accretion + edges)
    for nid, _sim in hits:
        node = g.get_node(nid)
        if _loadable(node):
            loaded[nid] = bc._project(node.embedding)
    # SPREADING ACTIVATION: a concept activates its causal NEIGHBOURHOOD — pull in the direct
    # causal neighbours of the seed (one hop each side) even if they fell below the RAG bar, so the
    # local chain loads WHOLE. Else completion sees a FALSE gap where the window simply got truncated
    # (a middle node misreads as an end). Biological: activating a node spreads to what causes/follows it.
    seed = set(loaded)
    for rel in ("caused_by", "followed_by"):
        for a, b in g.get_edges(rel):
            if a in seed and b not in loaded and _loadable(g.get_node(b)):
                loaded[b] = bc._project(g.get_node(b).embedding)
            elif b in seed and a not in loaded and _loadable(g.get_node(a)):
                loaded[a] = bc._project(g.get_node(a).embedding)
    # SUPPRESSION, NOT RESET (Igor 2026-07-17: «у человека нет reset — есть подавление лишнего»). ONE
    # regime whether the user is here or the substrate wanders alone: the window ACCRETES a phase
    # portrait — fresh causal/RAG hits refresh to full basin depth, the standing field DECAYS (× decay^
    # fray) and the faded drop out. Stale concepts are SUPPRESSED, not erased; a resonant concept the
    # drift just bore survives the decay (reentry), the off-topic fade. The reason a hard `reset` existed
    # in solitude — the drift's causal_completion polluted by accreted concepts → false gaps — is now
    # dissolved: causality is a CLEAN directed-topology projection (belief_core._predicted_next), so a
    # suppressed, edge-less concept projects to ~0 and cannot pollute the read (docs/wave-operations.ru.md,
    # «замер vs динамика»). The bloat lever was always the INTAKE (capped k=16), never the wipe. «Держу
    # разговор; один — мысль блуждает» is the SAME accreting field — the fray just runs faster when the
    # drift jumps topic and nothing refreshes the old.
    bc.accrete_window([(str(nid), ph) for nid, ph in loaded.items()])
    # re-plant causal edges among the HELD set (phases already projected)
    for rel in ("caused_by", "followed_by"):
        for a, b in g.get_edges(rel):
            if a in loaded and b in loaded:
                bc.plant_edge(loaded[a], loaded[b])


def _centre_word(rt, text):
    """The question's CENTRE word — the role-bearing token with the highest star (the event/entity the
    question is ABOUT, not a function word). This is the «inside-sentence star» (role topology over words)
    that seeds the «between-sentence star» (the causal chain) — Igor's two-level topology. Function words /
    scatter-hubs are dropped by the salience gate (role_class None). Returns the word or None."""
    try:
        from process.role_topology import role_class, node_role, _tokens
    except Exception:
        return None
    best, best_star = None, -1.0
    for w in _tokens(text or ""):
        try:
            if role_class(rt, w) is None:           # function word / scatter-hub — not an event node
                continue
            r = node_role(rt, w)
            if r is not None and float(r[0]) > best_star:
                best, best_star = w, float(r[0])
        except Exception:
            continue
    return best


def _clean_causal_completion(rt, query_emb, query_text: str = "", seed_k: int = 2, hops: int = 2, cap: int = 6):
    """Causal completion on a NARROW clean causal chain — the question's OWN local chain, not the accreted
    held portrait (chunked for bounded WM → cause==effect, the block went silent, causal_chat_probe) and not
    a wide RAG window either. The KEY is window SIZE: on a clean 4-node chain the wave gives sharp direction
    (causal_edges_probe: «отлив»→cause «луны сходятся», effect «светоросль», overlap 0.61/0.67), but a wide
    window of ~15 scattered RAG hits blurs the W_asym prediction to the bar (~0.5, false gaps). So: SEED on
    the top-`seed_k` nodes nearest the question, then WALK the causal chain ±`hops` along followed_by/caused_by
    from the seed (one local chain, not many fragments), capped at `cap` nodes. A throwaway BeliefCore leaves
    the held portrait untouched — two windows for two operations; causal reasoning is a narrow active chain
    (prefrontal causal simulation), not the whole context. The wave CARRIES the causality (W_asym,
    belief_causal_probe); the graph only SOURCES nodes + edges — основа с волны. INT graph-node-id keys, or None."""
    import numpy as _np
    from core.belief_core import BeliefCore
    g = getattr(rt, "graph", None)
    src = getattr(getattr(rt, "substrate", None), "belief_core", None)
    if g is None or src is None:
        return None
    try:
        def _emb_of(nid):
            node = g.get_node(nid)
            if (node is not None and node.embedding
                    and float(getattr(node, "confidence", 0.5)) >= 0.4):
                return _np.asarray(node.embedding, dtype=float)
            return None
        # SEED — prefer the question's CENTRE word (the topological star = the event it's about), whose
        # sentences sit on the right between-sentence causal chain. Dodges the RAG-embedding miss
        # (causal_twolevel_probe: «почему большой отлив» RAG-seeds «лодки», but centre-word «отлив» seeds the
        # real chain луны→отлив→светоросль). Falls back to RAG when the question has no clear centre word.
        loaded = {}
        cw = _centre_word(rt, query_text) if query_text else None
        if cw is not None and hasattr(g, "nodes_with_words"):
            try:
                for nid in g.nodes_with_words([cw]):
                    e = _emb_of(nid)
                    if e is not None:
                        loaded[nid] = e
                    if len(loaded) >= seed_k:
                        break
            except Exception:
                swallowed()
        if not loaded:                              # no centre word / not in graph → RAG seed
            hits = g.retrieve_similar(query_emb, top_k=seed_k, min_similarity=0.3, scope="graph",
                                      exclude_types={"baddle_response", "wave_response", "open_question"})
            for nid, _sim in hits:
                e = _emb_of(nid)
                if e is not None:
                    loaded[nid] = e
        seed_ids = list(loaded)                     # the centre-word (or RAG) SEED — the chain's START node(s)
        # WALK the causal chain ±hops from the seed — load the LOCAL chain whole (a middle node else misreads
        # as a chain end → false gap), but stop at `cap` so the window stays narrow (wide window blurs W_asym).
        frontier = set(loaded)
        for _ in range(hops):
            if len(loaded) >= cap:
                break
            nxt = set()
            for rel in ("caused_by", "followed_by"):
                for a, b in g.get_edges(rel):
                    for src_id, dst_id in ((a, b), (b, a)):
                        if src_id in frontier and dst_id not in loaded and len(loaded) < cap:
                            e = _emb_of(dst_id)
                            if e is not None:
                                loaded[dst_id] = e
                                nxt.add(dst_id)
            frontier = nxt
        if len(loaded) < 2:
            return None
        bc = BeliefCore(n_units=src.n, gain=src.gain)        # clean throwaway — held portrait untouched
        for nid, emb in loaded.items():
            bc.plant_belief(str(nid), emb)
        for rel in ("caused_by", "followed_by"):
            for a, b in g.get_edges(rel):
                if a in loaded and b in loaded:
                    bc.plant_relation(loaded[a], loaded[b])
        # Walk the wave FROM the seed NODE of the chain, not from the blurred question. belief_causal_probe
        # gave BOTH edges only because its query was a precise planted node; a question-embedding
        # («почему у меори бывает большой отлив?») is blurred → forward/backward predict loses one side
        # (causal_wave_chain_probe: «отлив» from the question → cause None, from the node → луны + светоросль,
        # both). The seed node is the first loaded (the centre-word's sentence) — стоим на узле цепи и идём
        # по волне. W_asym untouched — это та же волна, просто запущенная с точки, а не со стороны.
        def _cos(a, b):
            na, nb = float(_np.linalg.norm(a)), float(_np.linalg.norm(b))
            return float(a @ b / (na * nb)) if na and nb else 0.0
        # Stand on the SEED node (the centre-word's sentence, closest to the question), NOT on a walked-in
        # neighbour — only the seed sits AT the chain point both edges extend from. (Picking the whole
        # window's max-cosine could land on a neighbour → one edge folds onto `here`, the край teryается.)
        seed_emb = max((loaded[n] for n in seed_ids), key=lambda e: _cos(query_emb, e)) if seed_ids else query_emb
        comp = bc.causal_completion_embed(seed_emb)
        # cause==effect → the wave folded onto ONE neighbour both ways: no real DIRECTION, just an
        # association — not a causal pair. Drop both sides (a genuine gap, one side None, survives).
        if comp.get("cause") and comp.get("effect") and str(comp["cause"][0]) == str(comp["effect"][0]):
            comp = {**comp, "cause": None, "effect": None}
        return comp
    except Exception:
        return None


def _input_breaks_consistency(rt, text: str) -> bool:
    """2nd line — CAUSAL CONSISTENCY: can the substrate COMPLETE the causal neighbourhood of the input?
    Load the relevant window from the graph (RAM), then `belief_core.causal_completion` predicts the
    input's CAUSE (backward along learned edges) and EFFECT (forward). A question is born when EXACTLY
    ONE side is a gap — the statement sits at the EDGE of a known causal chain: cause missing → «почему?»,
    effect missing → «к чему / что дальше?» (Igor 2026-06-17: «иду по волне причин-следствий, не могу
    дополнить → спрашиваю»; probe belief_causal_probe).

    Both sides complete → no question (the chain wraps it). Both sides empty → #5 оторванность (the input
    is ungrounded, not a causal question — handled elsewhere). Substrate-relative BY NATURE, no σ cutoff:
    a young/sparse causal net leaves most edges incomplete → the substrate asks a lot (a child); a rich
    net completes most → asks rarely. The maturation curve IS the point, not a bug.

    Replaced the disproven `cortical_resonator.cross_time_surprise` (a GLOBAL field can't carry specific
    causality — wave-architecture-audit). belief_core CAN: planted attractors = concepts, asymmetric
    edges = causality, run forward AND backward."""
    try:
        import numpy as _np
        bc = getattr(rt.substrate, "belief_core", None)
        if bc is None:
            return False
        t = (text or "").strip()
        if len(t) < 4:
            return False
        cur = _np.asarray(rt.text_encoder.encode(t), dtype=float)
        _load_belief_window(rt, cur)           # accrete the held portrait (fray is wave-native, inside)
        if bc.n_nodes < 2:
            return False                       # nothing related in the graph — #5 оторванность / flow carries
        comp = bc.causal_completion_embed(cur)
        cause_gap = comp.get("cause") is None
        effect_gap = comp.get("effect") is None
        if cause_gap == effect_gap:
            return False                       # both complete → no Q; both empty → #5 оторванность
        rt._causal_gap_type = "почему" if cause_gap else "к чему"   # типизирует вопрос для формулировки
        return True                            # edge of a known chain → ask the missing side
    except Exception:
        return False


def maybe_note_gap(rt, text: str) -> int:
    """Detect a question-worthy GAP and store it as an open loop — «вопрос = РАССОГЛАСОВАНИЕ × форма-
    своя» (Igor 2026-06-17: мозг согласует «любой ценой»; вопрос = что не смог согласовать).

    TWO CONSISTENCY LINES — a question is born if EITHER breaks (a superposition, not a switch):
      · `_input_breaks_flow` (temporal) — doesn't continue the current thread → «а это к чему?»;
      · `_input_breaks_consistency` (causal) — broke the learned cross-time model → «как это вяжется?».
    Both are substrate-relative and memory-INDEPENDENT — unlike the OLD familiarity signal («видел ли
    похожее»), retired from cadence because it broke by memory size (young flood / adult mute), not by
    topic difficulty (probe consistency_probe; memory cadence-consistency-not-similarity). The causal
    line wakes as the substrate is LIVED with (cross-time STDP grows from experience).

    FORM (not alien): `_form_learnability` ≥ 0.5 — a shape the substrate reads as language. An
    alien key-mash is ALSO inconsistent, but that's #5 «оторванность», not a question — form separates
    «зачем нож?» (readable) from noise (unreadable).

    Felt valence rides along only as COLOUR (no gate): a neutral-but-inconsistent input is still a
    question. Returns the node id or -1."""
    try:
        text = (text or "").strip()
        if len(text) < 4:
            return -1
        open_flow = _input_breaks_flow(rt, text)   # line 1 — doesn't continue the thread (temporal, FELT:
        #                                          # reads the input-surprise jolt _absorb_input_surprise set)
        open_cons = _input_breaks_consistency(rt, text)  # line 2 — broke the learned causal model (смысл,
        #                                          # done right: consistency not familiarity)
        if not (open_flow or open_cons):       # reconciled on both → no gap
            return -1
        try:
            if float(rt._form_learnability(text)) < 0.5:
                return -1                      # alien form → #5 оторванность, not a question
        except Exception:
            swallowed()
        # A topic jump DOMINATES the kind (a flow break is the more salient thing to voice); otherwise
        # it's the causal gap, TYPED by which side couldn't complete — «почему» (no cause) / «к чему»
        # (no effect), set by _input_breaks_consistency. So the question asks the missing direction.
        gap_kind = "flow" if open_flow else getattr(rt, "_causal_gap_type", "consistency")
        # CAUSAL DISSONANCE → chem (п.3, Igor 2026-06-17): a gap in the causal chain is a mismatch — it
        # raises NE (arousal) + ACh (learning-gate: ready to learn the missing link), the SAME currency a
        # sensory surprise uses (core.appraisal.arousal_offsets). Biologically «не сходится причинно» =
        # arousal + plasticity. A flow jump already rode the input appraisal, so only the causal line does this.
        if open_cons and gap_kind in ("почему", "к чему"):
            try:
                from core.appraisal import arousal_offsets
                import numpy as _np
                ne, ach = arousal_offsets(0.4)     # a causal mismatch = a moderate jolt
                st = rt.loop.state
                st.chem[2] = float(_np.clip(st.chem[2] + ne, 0.05, 1.45))
                st.chem[3] = float(_np.clip(st.chem[3] + ach, 0.05, 1.45))
                rt.loop._pending_felt_thaw = float(ach)
            except Exception:
                swallowed()
        val = getattr(rt.loop, "_pending_felt_valence", None)
        try:
            sp = [float(p) for p in rt._state_phase_signature()]
        except Exception:
            sp = None
        return note_gap(
            rt, text,
            valence=(float(val) if val is not None else None),
            state_phases=sp, gap_kind=gap_kind)
    except Exception:
        return -1


def _scout_on_gap(rt, node):
    """Nobody's here to ask, but a charged open_question SURFACED — so the substrate goes to the
    external oracle (scout) POINTED at THIS gap, not at a random seed. ONE directed probe biased to
    the gap's own embedding (n_attempts=1, no convergence loop); its output re-enters the wave, and
    if it resonates with the gap it helps discharge it. This is now the ONLY autonomous scout — scout
    was removed as a tonic urge-drive (process/autonomic), so its frequency = the rate of surfaced
    questions, not DA («волна сформировала запрос → точечно в scout», Igor 2026-06-17). Best-effort.

    ⊘ Yields while the senses own the loop (`_senses_live`): a scout probe is a synchronous LLM
    round-trip, and fired mid-corner it stalls the drive loop. The gap keeps its charge and the
    probe fires once the stream quiets — nothing is lost, only deferred."""
    try:
        if rt._senses_live():
            return None
        from process.scout import scout as _scout
        nid = _scout(
            rt.graph, rt.text_encoder, rt.llm_gateway, rt.substrate, rt.loop.state,
            n_attempts=1, bias_embedding=getattr(node, "embedding", None))
        if nid is None:
            return None
        n = rt.graph.get_node(nid)
        if n is not None:
            n.extras["trigger"] = "open_question_scout"
            n.extras["gap_node_id"] = int(node.id)
        try:
            rt._ingest_autonomic_to_wave([nid], source="scout_seed")
        except Exception:
            swallowed()
        try:
            rt._emit_event("question_scout", {"gap_node_id": int(node.id), "node_id": int(nid)})
        except Exception:
            swallowed()
        # Did the oracle GROW the missing causal side? scout linked its seed by `followed_by`
        # (process/scout), so re-completing the gap now tells whether the chain closed.
        _resolve_or_retire_gap(rt, node)
        return nid
    except Exception:
        return None


def _resolve_or_retire_gap(rt, node) -> None:
    """After a scout probe at rest: did it FILL the missing causal side? Re-load the window
    and re-run `causal_completion` on the gap — the SAME metric that bore the gap now buries
    it. The missing side is filled → close(resolved=True): the oracle knew, DA reward. Note
    we re-check the side that was ACTUALLY missing (gap_kind), not topic-resonance — scout is
    biased toward the gap so it always echoes the topic; only a filled causal side is a real
    close, not «a thought on the subject».

    Still missing after MAX_ASKS probes → the oracle has NO knowledge here («у учителя нет
    знаний», Igor) → retire to DORMANT (retire_dormant): stop draining scout, no felt sting.
    Best-effort."""
    try:
        import numpy as _np
        bc = getattr(rt.substrate, "belief_core", None)
        ex = getattr(node, "extras", {}) or {}
        emb = getattr(node, "embedding", None)
        if bc is not None and emb is not None:
            _load_belief_window(rt, _np.asarray(emb, dtype=float))   # scout re-check (at rest → clean window)
            if bc.n_nodes >= 2:
                comp = bc.causal_completion_embed(_np.asarray(emb, dtype=float))
                cause_ok = comp.get("cause") is not None
                effect_ok = comp.get("effect") is not None
                gap_kind = str(ex.get("gap_kind", ""))
                filled = (cause_ok if gap_kind == "почему"
                          else effect_ok if gap_kind == "к чему"
                          else (cause_ok and effect_ok))   # legacy/flow: both sides present
                if filled:
                    close_question(rt, node.id, resolved=True, resolution=1.0)
                    return
        tries = int(ex.get("scout_tries", 0)) + 1
        ex["scout_tries"] = tries
        node.extras = ex
        if tries >= MAX_ASKS:
            retire_dormant(rt, node.id)
    except Exception:
        swallowed()


def retire_dormant(rt, qid: int) -> None:
    """«Нет знаний у учителя» — repeated scouts couldn't fill the missing causal side, so the
    gap is unanswerable FOR NOW. SETTLE the loop — grow BOTH α and β so its Beta variance
    collapses (examined, no lean): the Zeigarnik pull drops → it stops surfacing → the scout
    drain ends. But WITHOUT the «отпустил» sting — NO `_curiosity_unmet` (no DA dip, no felt
    dip): an unknowable gap mustn't hurt the mood (Igor: «не должно влиять на самочувствие»).
    The node stays embedded with status 'dormant', so if the topic later returns WITH the
    knowledge it can resurface («может в дальнейшем иногда всплывать»). Best-effort."""
    node = rt.graph.get_node(qid)
    if node is None:
        return
    ex = getattr(node, "extras", {}) or {}
    ex["status"] = "dormant"
    try:
        from process.goals import LOOP_CLOSE_STRENGTH
        # settle BOTH sides → variance collapses → no frontier pull (no reward, no punishment)
        node.alpha = float(getattr(node, "alpha", 1.0)) + LOOP_CLOSE_STRENGTH
        node.beta = float(getattr(node, "beta", 1.0)) + LOOP_CLOSE_STRENGTH
        node.confidence = round(node.alpha / (node.alpha + node.beta), 3)
    except Exception:
        swallowed()
    node.extras = ex
    try:
        rt._emit_event("gap_dormant", {"node_id": int(qid)})
    except Exception:
        swallowed()


def maybe_voice_question(rt, lang: str = "ru"):
    """Per-tick — when a charged open gap SURFACES (resonates with the current felt moment), act on
    it. Someone here to ask → verbalize it as a question (`_verbalize_open_question`, #2). Nobody here
    → think on it by going to the oracle POINTED at the gap (`_scout_on_gap`) — «волна сформировала
    запрос → точечно в scout» (Igor 2026-06-17). Either way the gap came from the WAVE (state-resonance
    picks WHICH one surfaces); the LLM only acts on the surfaced one. A shared cooldown keeps both
    paths punctuating, not peppering. Best-effort, silent on failure."""
    import time as _t
    try:
        if _t.time() - float(getattr(rt, "_last_question_ts", 0.0)) < QUESTION_COOLDOWN_S:
            return None
        qs = open_questions(rt)
        if not qs:
            return None
        import numpy as _np
        from core.phase_memory import phase_proximity
        cur = _np.asarray(rt._state_phase_signature(), dtype=float)

        def _resonance(q):
            sp = (getattr(q, "extras", {}) or {}).get("state_phases")
            if not sp:
                return -1.0
            sp = _np.asarray(sp, dtype=float)
            if sp.shape != cur.shape:
                return -1.0
            return float(phase_proximity(cur, sp))

        best = max(qs, key=_resonance)
        if _resonance(best) < QUESTION_SURFACE_PROX:
            return None                        # nothing surfacing now — stays charged
        if not rt._llm_active() or rt._llm_busy():
            return None
        if rt._user_present():
            return _verbalize_open_question(rt, best, lang)   # someone here → ask it aloud (#2)
        # nobody to ask → go to the oracle, POINTED at the surfaced gap; share the cooldown
        rt._last_question_ts = _t.time()
        # ⊗ `lang` СЮДА БОЛЬШЕ НЕ ПЕРЕДАЁТСЯ: у `process.scout.scout()` параметра языка НЕТ
        # ВОВСЕ, и он молча ронялся. Симметрия с `_verbalize_open_question(rt, best, lang)` была
        # обманчивой — тот язык действительно читает. ⊘ «На каком языке субстрат идёт к ОРАКУЛУ»
        # остаётся открытым вопросом, а не решённым молча (перепись мёртвых параметров 08-10).
        return _scout_on_gap(rt, best)
    except Exception:
        return None


def _verbalize_open_question(rt, node, lang: str = "ru"):
    """LLM puts a gap into words — it VERBALIZES, doesn't invent (the gap came from the wave,
    like listen_reply verbalizes a resonance). Advances ask_count, tracks the voiced question as
    a dialog-RPE prediction (#2), emits the event. Returns the text or None. Shared by the reactive
    path (voice_fresh_question — a gap born of THIS turn) and the per-tick surfacing
    (maybe_voice_question — a charged gap that re-floated). First ask = «зачем/почему» про это;
    re-ask = «зайди с другого угла» (the gap stayed open and surfaced again)."""
    import time as _t
    ex = getattr(node, "extras", {}) or {}
    asks = int(ex.get("ask_count", 0))
    if asks >= MAX_ASKS:
        close_question(rt, node.id, resolved=False)   # asked enough → «отпустил»
        return None
    gap_kind = str(ex.get("gap_kind", "semantic"))
    if asks == 0 and gap_kind == "flow":
        # Line 2 — a TOPIC JUMP off the current thread: the thing may be clear, but it landed
        # out of nowhere. Ask about the DISCONTINUITY itself, not about the content.
        prompt = (
            f"Собеседник РЕЗКО сменил тему — вот на это: «{node.text[:160]}». Это всплыло "
            "будто из ниоткуда, не из того, о чём шла речь. Спроси ОДИН короткий живой вопрос "
            "ИМЕННО ПРО ЭТУ СМЕНУ — к чему это сейчас, почему вдруг об этом, как это связано. "
            "От первого лица, без кавычек и пояснений, только сам вопрос.\n"
            "НО если собеседник сам ЗАДАЛ тебе вопрос или просит тебя о чём-то (а не рассказывает "
            "о себе) — не отвечай вопросом на вопрос, верни ПУСТУЮ строку."
        )
    elif asks == 0 and gap_kind == "почему":
        # Causal line — the statement sits at the START of a known chain: the wave has its EFFECT but
        # NO CAUSE. Ask the missing cause — почему/из-за чего/что к этому привело.
        prompt = (
            f"Собеседник сказал вот это: «{node.text[:160]}». Ты понимаешь, к чему это ведёт, но "
            "НЕ ВИДИШЬ ПРИЧИНЫ — из-за чего это, что к этому привело. Спроси ОДИН короткий живой "
            "вопрос ИМЕННО ПРО ПРИЧИНУ — почему так, из-за чего. От первого лица, без кавычек, "
            "только сам вопрос.\n"
            "НО если собеседник сам ЗАДАЛ тебе вопрос или просит тебя о чём-то — не отвечай "
            "вопросом на вопрос, верни ПУСТУЮ строку."
        )
    elif asks == 0 and gap_kind == "к чему":
        # Causal line — the statement sits at the END of a known chain: the wave has its CAUSE but
        # NO EFFECT. Ask the missing effect — к чему это ведёт, что теперь будет, чем обернётся.
        prompt = (
            f"Собеседник сказал вот это: «{node.text[:160]}». Ты понимаешь, откуда это взялось, но "
            "НЕ ВИДИШЬ, К ЧЕМУ это ведёт — что теперь будет, чем обернётся. Спроси ОДИН короткий "
            "живой вопрос ИМЕННО ПРО СЛЕДСТВИЕ — к чему это, что дальше. От первого лица, без "
            "кавычек, только сам вопрос.\n"
            "НО если собеседник сам ЗАДАЛ тебе вопрос или просит тебя о чём-то — не отвечай "
            "вопросом на вопрос, верни ПУСТУЮ строку."
        )
    elif asks == 0:
        # Fallback (semantic/legacy) — ask «зачем/почему» about the thing itself.
        prompt = (
            f"Собеседник сказал/сделал вот это: «{node.text[:160]}». Тебя это зацепило, "
            "и ты не можешь понять это сам. Задай собеседнику ОДИН короткий живой вопрос "
            "ИМЕННО ПРО ЭТО — чтобы понять (например, зачем/почему). От первого лица, "
            "без кавычек и пояснений, только сам вопрос по этой теме.\n"
            "НО если собеседник сам ЗАДАЛ тебе вопрос или просит тебя о чём-то (а не рассказывает "
            "о себе) — не отвечай вопросом на вопрос, верни ПУСТУЮ строку."
        )
    else:
        # Re-ask — the gap is still open and surfaced again. Reformulate, don't repeat
        # (Igor: «переформулируешь, подходишь с другой стороны, gap остаётся»).
        prompt = (
            f"Ты уже спрашивал про это: «{node.text[:160]}», но так и не понял — и вопрос "
            "всплыл снова. Спроси ЕЩЁ РАЗ, но ЗАЙДИ С ДРУГОГО УГЛА, переформулируй, не "
            "повторяй дословно. Один короткий живой вопрос от первого лица, без кавычек."
        )
    try:
        text = rt.llm_gateway.chat(
            prompt, rt.substrate, rt.loop.state, graph=None, text_encoder=None,
            rag_top_k=0, runtime=rt, lang=lang).strip()
    except Exception:
        return None
    if not text:
        return None
    rt._last_question_ts = _t.time()
    rt._last_voiced_question = int(node.id)        # the next user turn may answer it (#2)
    ex["ask_count"] = asks + 1
    node.extras = ex
    # The voiced question IS a prediction — the user's next message is ground truth (#2,
    # reuses the dialog-RPE umbrella already tracking spontaneous/chat voice).
    try:
        rt._track_response_for_dialog_rpe(text, [])
    except Exception:
        swallowed()
    try:
        rt._emit_event("question", {"text": text[:400], "node_id": int(node.id),
                                    "ask_count": ex["ask_count"]})
    except Exception:
        swallowed()
    return text


def voice_fresh_question(rt, qid: int, lang: str = "ru"):
    """Reactive — a gap JUST born from THIS turn's input (maybe_note_gap) is voiced in the SAME reply
    as «[возник вопрос] …». CADENCE (measured `cadence_probe`, live api-embedder 2026-06-19): NOT a
    flood — punctuated, even quiet (young 0/10, adult 1/10 on a real script). The old «flood» worry
    was on a different embedder; here the maturation curve falls out of the two birth lines themselves:
    The two birth lines are distinct now: `_input_breaks_flow` (topic-jump) is FELT — the input's
    thread-surprise jolt (1 − cos vs the thread-EMA, standing out at the substrate's own mean+1.5σ; see
    `_FlowFelt`), and `_input_breaks_consistency` reads the belief_core causal model. (The thread-EMA, once
    retired in favour of theme_fit, is BACK — as the felt surprise signal, since theme_fit softened on a wide
    held portrait.) A cold substrate (no felt baseline yet, sparse causal net) stays mostly silent of itself —
    felt-flow needs a few turns to feel «typical». No rate-gate needed: birth is already sparse.
    (Rejected dead-ends kept for the record: a DA-wanting peak integrates monotonically → always fires;
    an answer-refractory goes silent forever in a monologue.)"""
    try:
        if qid is None or int(qid) < 0:
            return None
        if not rt._user_present() or not rt._llm_active():
            return None                        # NOT gated on _llm_busy — we're inside the chat turn
        node = rt.graph.get_node(int(qid))
        if node is None or (getattr(node, "extras", {}) or {}).get("status") != "open":
            return None
        return _verbalize_open_question(rt, node, lang)
    except Exception:
        return None


def maybe_close_question(rt, user_text: str) -> bool:
    """The user's reply may ANSWER baddle's last voiced question — if it resonates with
    the question's topic (semantic cosine), discharge that open loop (#2). An off-topic
    reply leaves the gap open (it resurfaces → re-ask). Returns True if closed. Best-
    effort. Called on each user turn (process/chat) right after the dialog-RPE compute."""
    qid = getattr(rt, "_last_voiced_question", None)
    if qid is None:
        return False
    node = rt.graph.get_node(qid)
    if node is None or (getattr(node, "extras", {}) or {}).get("status") != "open":
        rt._last_voiced_question = None
        return False
    q_emb = getattr(node, "embedding", None)
    if q_emb is None or rt.text_encoder is None:
        return False
    import numpy as _np
    u = _np.asarray(rt.text_encoder.encode(user_text), dtype=float)
    q = _np.asarray(q_emb, dtype=float)
    denom = (float(_np.linalg.norm(u)) * float(_np.linalg.norm(q))) or 1.0
    cos = float(u @ q) / denom
    if cos >= ANSWER_RESONANCE_MIN:
        # resolution = how sharply the answer landed on the question → the RPE's «better-than-
        # expected» size (a precise on-topic answer rewards more; article).
        close_question(rt, qid, resolved=True, resolution=cos)
        rt._last_voiced_question = None
        return True
    return False


def open_questions(rt) -> list:
    """Live OPEN (still unanswered) question nodes — the charged loops."""
    out = []
    for n in rt.graph.nodes:
        if getattr(n, "type", "") != "open_question":
            continue
        if (getattr(n, "extras", {}) or {}).get("status") == "open":
            out.append(n)
    return out


# Dopamine model — DA is a PHASIC reward-prediction-error, NOT a tonic accumulator (Schultz; and
# the «закрытие гештальта → микро-выброс дофамина» of the curiosity article, Igor 2026-06-17):
#   · DA выброс on a POSITIVE RPE — an answer CLOSING the gestalt is better-than-expected
#     (`_reward_curiosity`), scaled by the uncertainty it cleared × how sharply it landed. VARYING.
#   · DA подавление on a NEGATIVE RPE — a question let go unanswered is worse-than-expected
#     (`_curiosity_unmet`). as-expected → ~0. Never flat (Igor: «0.125 кривой»).
# WANTING (the pull of an open question) is NOT a DA level — it lives STRUCTURALLY as the open
# loop's Zeigarnik charge: the node's Beta variance already pulls reactivation / seed-selection /
# resonance («незакрытое тянет внимание»). The old per-tick `question_anticipation` ADDED to
# chem[0] every tick a question stood open → DA integrated monotonically to its cap → action
# threshold collapsed → autonomic scout-storm . An integrator
# is not an RPE — removed. `NOVELTY_DA` (core/appraisal) is the DA currency; the fraction is a
# gentleness ratio, not a magic floor.
_DA_SUPPRESS_FRACTION: float = 0.5    # an unanswered question dips DA at half a reward's swing


def _reward_curiosity(rt, charge: float, resolution: float = 1.0,
                      expected: float = 0.5) -> None:
    """DA on a POSITIVE reward-prediction-error — an answer resolving a question the substrate did NOT
    expect to resolve is better-than-expected → a DA выброс scaled by that surprise (`1 − expected`,
    the belief BEFORE the outcome) × how well it resolved (`resolution` = answer↔question cosine).
    VARYING by both, never a fixed bump (article: DA = RPE). This is the WANTING reward. Separately,
    `novelty_satiation` records LIKING («доволен, что узнал») — a DIFFERENT contour (Berridge:
    wanting ≠ liking), calibrated independently."""
    try:
        import numpy as _np
        from core.appraisal import NOVELTY_DA
        st = rt.loop.state
        # ⊙ A REWARD-prediction-error needs the PREDICTION. This used to scale DA by `charge` — the
        # Beta VARIANCE — which is symmetric under α↔β: a question the substrate confidently expected
        # to close (μ=0.9) and one it expected to fail (μ=0.1) carry the SAME variance, and so got the
        # same dopamine. A resolution that was expected all along is not «better than expected»; one
        # that came against the odds is. So the surprise is `1 − μ`, the belief BEFORE this outcome.
        # (`charge` keeps its own, correct job below: how much uncertainty was actually cleared.)
        surprise = max(0.0, min(1.0, 1.0 - float(expected)))
        rpe = surprise * max(0.0, min(1.0, float(resolution)))
        st.chem[0] = float(_np.clip(st.chem[0] + NOVELTY_DA * rpe, 0.05, 1.45))
        rt.substrate.novelty_satiation = max(            # LIKING — Berridge's other contour: not «was I
            float(getattr(rt.substrate, "novelty_satiation", 0.0)), float(charge))   # surprised» but «how
        #                                                 much did I learn» — uncertainty cleared. Charge is right HERE.
    except Exception:
        swallowed()


def _curiosity_unmet(rt, expected: float = 0.5) -> None:
    """A question let go UNanswered = worse-than-expected → NEGATIVE reward-prediction-error → DA
    подавление (article: хуже ожидания → подавление) + a brief felt dip (Igor: «отсутствие ответа
    ухудшает состояние кратковременно»). The DA DROP is the «didn't get it» sting that pushes
    seeking; both transient (chem reversion + felt decay settle them).

    ⊙ The sting is the MIRROR of the reward: it scales with how much the substrate EXPECTED this one to
    close (`expected`). Letting go of a question it never believed it could answer barely stings; losing
    one it was sure of hurts. Scaling it by the Beta variance instead — as this did — made both identical,
    because a variance cannot tell hope from resignation.

    ⊗ И `charge` отсюда СНЯТ 08-10: он передавался и молча ронялся. У награды
    (`_reward_curiosity`) он свою работу имеет — «сколько неопределённости реально снято», — а у
    жала работы нет: жало есть ЗЕРКАЛО ожидания, и это уже сказано абзацем выше. Параметр жил
    симметрией сигнатур, а не смыслом."""
    try:
        import numpy as _np
        from core.appraisal import NOVELTY_DA
        st = rt.loop.state
        sting = max(0.0, min(1.0, float(expected)))
        st.chem[0] = float(_np.clip(
            st.chem[0] - NOVELTY_DA * _DA_SUPPRESS_FRACTION * sting, 0.05, 1.45))
        cur = getattr(rt.loop, "_pending_felt_valence", None)
        dip = -0.15 * sting
        rt.loop._pending_felt_valence = dip if cur is None else float(cur) + dip
    except Exception:
        swallowed()


def close_question(rt, qid: int, resolved: bool = True, resolution: float = 1.0) -> None:
    """An answer arrived (or the substrate let it go) — DISCHARGE the loop with the terminal
    `LOOP_CLOSE_STRENGTH`, so its variance drops and the Zeigarnik tension releases (same mechanism
    a goal outcome uses). resolved=True → DA выброс on the positive reward-prediction-error
    (`_reward_curiosity`), scaled by the cleared uncertainty × `resolution` (answer↔question cosine,
    passed by `maybe_close_question`) + liking (satiation); resolved=False = «отпустил» → DA
    подавление + felt dip (`_curiosity_unmet`). Wanting (anticipation) is held separately per-tick by
    `question_anticipation`. DA is a reward-prediction-error, never a flat bump (article; Igor)."""
    node = rt.graph.get_node(qid)
    if node is None:
        return
    ex = getattr(node, "extras", {}) or {}
    # The tension the loop carried (Zeigarnik): a fresh open_question sits at max Beta variance;
    # closing resolves that much uncertainty. Reward / frustration scale with it (a long-charged
    # question rewards more than a stale one). 1/12 = a fresh α=β=1 frontier loop's variance.
    a, b = float(getattr(node, "alpha", 1.0)), float(getattr(node, "beta", 1.0))
    pre_var = (a * b) / (((a + b) ** 2) * (a + b + 1.0)) if (a + b) > 0 else 0.0
    charge = max(0.0, min(1.0, pre_var / (1.0 / 12.0)))
    # …and the BELIEF this outcome is judged against: P(it closes), held BEFORE the outcome arrived.
    # The variance above says how UNSETTLED the question was; only the mean says whether what happened
    # was better or worse than the substrate thought — and an RPE without that is not an RPE at all.
    expected = (a / (a + b)) if (a + b) > 0 else 0.5
    ex["status"] = "answered" if resolved else "dropped"
    try:
        from process.goals import LOOP_CLOSE_STRENGTH
        if resolved:
            node.alpha = a + LOOP_CLOSE_STRENGTH
            _reward_curiosity(rt, charge, resolution, expected=expected)
        else:
            node.beta = b + LOOP_CLOSE_STRENGTH
            _curiosity_unmet(rt, expected=expected)
        node.confidence = round(node.alpha / (node.alpha + node.beta), 3)
    except Exception:
        swallowed()
    node.extras = ex
