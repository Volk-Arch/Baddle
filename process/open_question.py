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

OPEN_Q_ALPHA = 1.0   # Zeigarnik frontier — same as a fresh goal: max variance = pull
OPEN_Q_BETA = 1.0

# A gap becomes a question when the input is OPEN (no closing substrate-relative recall)
# AND its FORM is readable (not alien key-mash) — «открытость × форма-своя» (see
# maybe_note_gap). Both halves mature with the substrate, so no charge/novelty floor is needed.
QUESTION_COOLDOWN_S = 90.0    # don't pepper — a surfaced question every ~1.5 min at most
_DISRUPT_FRAY_SCALE = 12.0    # working-memory fraying per unit of portrait DISRUPTION (1 − theme_fit = how
#                            # poorly the input fits the held THEME). A fitting input (theme_fit≈1) barely
#                            # frays the portrait; a foreign one (low fit) осыпает it. Wave-native «смена
#                            # темы = разрушение портрета» via the theme's abstraction (sum of waves / Фурье-
#                            # моды держимого поля), not the embedder thread-surprise nor nearest-overlap.
_FLOW_BREAK_BAR = 0.5         # a flow-break (topic-jump) = the input fits the held theme below HALF its OWN
#                            # coherence (disruption > 0.5 ⟺ theme_fit < 0.5). A SCALE-FREE RATIO bar — a
#                            # fraction of the theme's own coherence, NOT an absolute overlap magnitude. So it
#                            # is ENCODER-INDEPENDENT, where the old absolute 0.5 broke on api (царь-прогон):
#                            # the theme-as-a-whole gives a stable unit, so no mean+σ (which collapses on a
#                            # coherent thread) and no encoder-dependent magic floor are needed.
_COMPLETION_FRAY_SCALE = 4.0  # INTERNAL fray (Habr 962424): a portrait that didn't close its cycle frays
_CYCLE_MIN_NODES = 3          # of itself — `fray += (1−cycle_completion)·scale`. Scattered, overloaded
#                            # working memory loses its periphery even without a topic-jump («не удержал»).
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


def _input_is_open(rt, text: str) -> bool:
    """Substrate-relative OPENNESS — the substrate has NO memory that STANDS OUT as a real match
    for this input, so it can't settle it from itself (the «question» half of «openness × форма»).

    Measured by EMBEDDER cosine (discriminates topic; phase circular_similarity compresses to ~0.9
    and can't tell open from closed). A match COUNTS as closing only if the top candidate is an
    OUTLIER-HIGH above the background of the other retrieved candidates (`adaptive_resonance_threshold`,
    the substrate's own mean+kσ — no magic floor). If the top is just like the rest (no standout),
    nothing really matches → open. Young/sparse memory has no standouts → asks a lot; as memory fills,
    true matches start to stand out → fewer open → the maturation curve falls out for free."""
    try:
        import numpy as _np
        from core.phase_memory import adaptive_resonance_threshold, _ADAPTIVE_MIN_SAMPLES
        t = (text or "").strip()
        emb = rt.text_encoder.encode(t)
        hits = rt.graph.retrieve_similar(
            emb, top_k=24, min_similarity=0.0, scope="graph",
            exclude_types={"baddle_response", "wave_response"})
        sims = []
        for nid, sim in hits:
            node = rt.graph.get_node(nid)
            if node is not None and (getattr(node, "text", "") or "").strip() == t:
                continue                       # skip THIS input's own just-ingested node (echo)
            sims.append(float(sim))
        if len(sims) <= _ADAPTIVE_MIN_SAMPLES:
            return True                        # too little to judge a standout → open (young asks)
        top, rest = sims[0], _np.asarray(sims[1:])
        bar = adaptive_resonance_threshold(rest)   # mean + 2σ of the background candidates
        return top < bar                       # top doesn't stand out as a real match → open
    except Exception:
        return True                            # on error lean open — don't silently suppress


def _portrait_disruption(bc, emb) -> float:
    """How poorly an input fits the held THEME = 1 − theme_fit. 0 = the input belongs to the theme we're
    holding, →1 = a topic-JUMP that resonates with nothing held. The ABSTRACTION floor (Igor 2026-06-22
    «тема = сумма волн / Фурье-моды держимого поля»): `theme_fit` reads the input's resonance with the
    held field AS A WHOLE, normalised by the theme's own coherence — substrate-relative, no magic absolute
    bar. Replaces 1−recognize-overlap (settle+nearest = MAX over ONE node + an encoder-dependent absolute
    bar 0.5, which blurred to ~0.5 for EVERYTHING on api — the царь-прогон finding: held-out in-theme and
    topic-jump both ~0.5, theme didn't hold). ONE signal feeds BOTH the working-memory fray and the
    flow-break question. Caller checks the portrait is rich enough (bc.n_nodes). Probe: schema_abstraction_probe."""
    import numpy as _np
    return float(_np.clip(1.0 - bc.theme_fit(bc._project(_np.asarray(emb, dtype=float))), 0.0, 1.0))


def _input_breaks_flow(rt, text: str) -> bool:
    """2nd line — TEMPORAL / flow break: a topic JUMP off the CURRENT thread, independent of whether
    the thing is semantically known. A familiar thing (line 1 closed) can still land OUT of nowhere —
    that discontinuity is its own question («а это к чему сейчас?»). Igor's «штраф за смену темы» as a
    SOURCE of a question.

    WAVE-NATIVE (Igor 2026-06-22). The THREAD is the HELD phase PORTRAIT (belief_core working memory,
    accreted by _load_belief_window each turn); a jump = the input does NOT fit the THEME we're holding —
    its `_portrait_disruption` (1 − theme_fit) rises ABOVE the bar (theme_fit < 0.5 = less than half as
    connected to the theme as the theme's own members). The SAME wave signal the working-memory fray rides
    (423e254): one idea, one mechanism. Replaces the embedder thread-EMA (`_thread_emb`), and then nearest-
    overlap: the царь-прогон showed nearest (MAX over one node) blurs to ~0.5 for EVERYTHING on api (a jump
    matches one node as well as a held-out in-theme input matches none). theme_fit reads the WHOLE field
    («тема = сумма волн / Фурье-моды держимого поля», Igor 2026-06-22) — a SCALE-FREE RATIO bar (NOT mean+σ,
    NOT an absolute overlap): the theme-as-a-whole gives a stable unit (a continuation fits ~1, a jump ~0),
    so neither a σ-outlier test (collapses on a coherent thread) nor an encoder-dependent magic floor (broke
    on api) is needed. EMERGENT — the portrait must first fill (n_nodes); a cold/thin one stays silent."""
    try:
        t = (text or "").strip()
        if len(t) < 4:
            return False
        bc = getattr(rt.substrate, "belief_core", None)
        if bc is None or bc.n_nodes < 3:
            return False                          # portrait too thin to tell a jump from a thread
        return _portrait_disruption(bc, rt.text_encoder.encode(t)) > _FLOW_BREAK_BAR
    except Exception:
        return False


def _load_belief_window(rt, query_emb, k: int = 64) -> None:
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
    try:
        # min_similarity=0.3 — seed with nodes RELATED to the input (reject the unrelated → empty window
        # → #5 оторванность, not a false question). Measured: related input pulls a 0.2–0.85 tail, an
        # unrelated one sits ≤0.16 (belief_causal_probe data).
        def _loadable(node):
            # BAYES link: don't build causality on a node the substrate EXAMINED and REJECTED (Beta
            # belief < 0.4) — its causal edges aren't trusted. Untouched nodes (0.5 prior) load normally;
            # same bar as RAG grounding (ad1caea). So Bayes confidence gates what the causal wave is built on.
            return (node is not None and node.embedding
                    and float(getattr(node, "confidence", 0.5)) >= 0.4)
        hits = g.retrieve_similar(query_emb, top_k=k, min_similarity=0.3, scope="graph",
                                  exclude_types={"baddle_response", "wave_response", "open_question"})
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
        # HELD vs CLEAN emerges from PRESENCE — no explicit flag; the substrate's own «есть ли собеседник»
        # decides whether it holds the conversation portrait or pages a clean causal window.
        hold = False
        try:
            hold = bool(rt._user_present())
        except Exception:
            hold = False
        if hold:
            # WORKING MEMORY — the conversation lives as an accreting phase PORTRAIT. EXTERNAL fray =
            # topic DISRUPTION, WAVE-NATIVE (Igor 2026-06-22 «смена темы = разрушение портрета»): does this
            # input FIT the held portrait? recognize the projected input in the CURRENT portrait — a foreign
            # input (low overlap) DISRUPTS it = a topic-jump = high fray (replaces the embedder thread-
            # surprise). INTERNAL fray (962424): a portrait that won't close its cycle frays of itself.
            if bc.n_nodes >= _CYCLE_MIN_NODES:
                disrupt = 1.0 + _portrait_disruption(bc, query_emb) * _DISRUPT_FRAY_SCALE
            else:
                disrupt = 1.0
            comp = bc.cycle_completion() if bc.n_nodes >= _CYCLE_MIN_NODES else 1.0
            internal = 1.0 + (1.0 - comp) * _COMPLETION_FRAY_SCALE
            bc.accrete_window([(str(nid), ph) for nid, ph in loaded.items()], fray=max(disrupt, internal))
        else:
            # CLEAN topical window — the drift's causal_completion needs ONLY this input's chain, not the
            # accreted conversation portrait (accreted unrelated concepts would pollute the wave → false
            # gaps). So self-gap detection / causal-wander page in fresh, like the original RAM swap.
            bc.reset()
            for nid, ph in loaded.items():
                bc.plant_node(str(nid), ph)
        # re-plant causal edges among the HELD set (phases already projected)
        for rel in ("caused_by", "followed_by"):
            for a, b in g.get_edges(rel):
                if a in loaded and b in loaded:
                    bc.plant_edge(loaded[a], loaded[b])
    except Exception:
        pass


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
    Both are substrate-relative and memory-INDEPENDENT. The OLD `_input_is_open` (familiarity = «видел
    ли похожее») is retired from cadence: it broke by memory size (young flood / adult mute), not by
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
        open_flow = _input_breaks_flow(rt, text)   # line 1 — doesn't continue the thread (temporal;
        #                                          # advances the thread-EMA, so call before any return)
        open_cons = _input_breaks_consistency(rt, text)  # line 2 — broke the learned causal model (смысл,
        #                                          # done right: consistency not familiarity)
        if not (open_flow or open_cons):       # reconciled on both → no gap
            return -1
        try:
            if float(rt._form_learnability(text)) < 0.5:
                return -1                      # alien form → #5 оторванность, not a question
        except Exception:
            pass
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
                pass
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


def _scout_on_gap(rt, node, lang: str = "ru"):
    """Nobody's here to ask, but a charged open_question SURFACED — so the substrate goes to the
    external oracle (scout) POINTED at THIS gap, not at a random seed. ONE directed probe biased to
    the gap's own embedding (n_attempts=1, no convergence loop); its output re-enters the wave, and
    if it resonates with the gap it helps discharge it. This is now the ONLY autonomous scout — scout
    was removed as a tonic urge-drive (process/autonomic), so its frequency = the rate of surfaced
    questions, not DA («волна сформировала запрос → точечно в scout», Igor 2026-06-17). Best-effort."""
    try:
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
            pass
        try:
            rt._emit_event("question_scout", {"gap_node_id": int(node.id), "node_id": int(nid)})
        except Exception:
            pass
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
        pass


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
        pass
    node.extras = ex
    try:
        rt._emit_event("gap_dormant", {"node_id": int(qid)})
    except Exception:
        pass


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
        return _scout_on_gap(rt, best, lang)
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
        pass
    try:
        rt._emit_event("question", {"text": text[:400], "node_id": int(node.id),
                                    "ask_count": ex["ask_count"]})
    except Exception:
        pass
    return text


def voice_fresh_question(rt, qid: int, lang: str = "ru"):
    """Reactive — a gap JUST born from THIS turn's input (maybe_note_gap) is voiced in the SAME reply
    as «[возник вопрос] …». CADENCE (measured `cadence_probe`, live api-embedder 2026-06-19): NOT a
    flood — punctuated, even quiet (young 0/10, adult 1/10 on a real script). The old «flood» worry
    was on a different embedder; here the maturation curve falls out of the two birth lines themselves:
    Both lines are wave-native now: `_input_breaks_flow` (topic-jump) reads portrait DISRUPTION and
    `_input_breaks_consistency` reads the causal model — the embedder thread-EMA (weak, continuity ~0.72,
    poor discrimination) retired (recon flow_wave_recon_probe: the wave separates a jump strictly better).
    A cold substrate (thin portrait, sparse causal net) stays mostly silent of itself. No rate-gate
    needed: birth is already sparse.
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
    try:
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
    except Exception:
        pass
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
# threshold collapsed → autonomic scout-storm (probe scripts/scout_storm_probe.py). An integrator
# is not an RPE — removed. `NOVELTY_DA` (core/appraisal) is the DA currency; the fraction is a
# gentleness ratio, not a magic floor.
_DA_SUPPRESS_FRACTION: float = 0.5    # an unanswered question dips DA at half a reward's swing


def _reward_curiosity(rt, charge: float, resolution: float = 1.0) -> None:
    """DA on a POSITIVE reward-prediction-error — an answer RESOLVING an uncertain question is
    better-than-expected → a DA выброс scaled by the uncertainty it cleared (`charge` = the loop's
    Beta variance, ≈50% at α=β=1) × how well it resolved (`resolution` = answer↔question cosine).
    VARYING by both, never a fixed bump (article: DA = RPE). This is the WANTING reward. Separately,
    `novelty_satiation` records LIKING («доволен, что узнал») — a DIFFERENT contour (Berridge:
    wanting ≠ liking), calibrated independently."""
    try:
        import numpy as _np
        from core.appraisal import NOVELTY_DA
        st = rt.loop.state
        rpe = max(0.0, float(charge)) * max(0.0, min(1.0, float(resolution)))
        st.chem[0] = float(_np.clip(st.chem[0] + NOVELTY_DA * rpe, 0.05, 1.45))
        rt.substrate.novelty_satiation = max(            # liking — independent contour
            float(getattr(rt.substrate, "novelty_satiation", 0.0)), float(charge))
    except Exception:
        pass


def _curiosity_unmet(rt, charge: float) -> None:
    """A question let go UNanswered = worse-than-expected → NEGATIVE reward-prediction-error → DA
    подавление (article: хуже ожидания → подавление) + a brief felt dip (Igor: «отсутствие ответа
    ухудшает состояние кратковременно»). The DA DROP is the «didn't get it» sting that pushes
    seeking; both transient (chem reversion + felt decay settle them)."""
    try:
        import numpy as _np
        from core.appraisal import NOVELTY_DA
        st = rt.loop.state
        st.chem[0] = float(_np.clip(
            st.chem[0] - NOVELTY_DA * _DA_SUPPRESS_FRACTION * float(charge), 0.05, 1.45))
        cur = getattr(rt.loop, "_pending_felt_valence", None)
        dip = -0.15 * float(charge)
        rt.loop._pending_felt_valence = dip if cur is None else float(cur) + dip
    except Exception:
        pass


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
    ex["status"] = "answered" if resolved else "dropped"
    try:
        from process.goals import LOOP_CLOSE_STRENGTH
        if resolved:
            node.alpha = a + LOOP_CLOSE_STRENGTH
            _reward_curiosity(rt, charge, resolution)
        else:
            node.beta = b + LOOP_CLOSE_STRENGTH
            _curiosity_unmet(rt, charge)
        node.confidence = round(node.alpha / (node.alpha + node.beta), 3)
    except Exception:
        pass
    node.extras = ex
