"""Chat pipeline — V2 chat round (wave-only / LLM).

Extracted 2026-05-15 per logic audit (2026-05-15) finding B.
Functions take Runtime as `rt` param.

Pipeline:
  1. Wave-only path (если wave_only=True) — pure phase memory walk,
     skips LLM entirely.
  2. LLM chat_and_record — the verbal layer ALWAYS speaks, grounded in the
     substrate's own recall channels (wave / felt / RAG / process). The old
     keyword-regex first-responders (wave_proxy: «помнишь…», «вчера»,
     «обычно по утрам») are all dissolved into that grounding — recall by
     recognition, verbalized, never a raw card as the reply.
  3. User text + response ЗВУЧАТ: `PhoneticTextAdapter` кодирует их в псевдо-аудио и кладёт
     в фонемический слот коры — тем же путём, что живой микрофон.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional
from adapters.text import EmbedderUnavailable
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def is_text_polluted(text: str) -> bool:
    """Reject entries с similarity-prefix leak («(0.83) ...») или
    очевидный markdown noise. Past LLM responses sometimes echoed
    wave-resonance internal format back, then ingested себя. Skip them
    от retrieval AND ingestion."""
    if not text:
        return True
    s = text.strip()
    if not s:
        return True
    # «(N.NN) ...» pattern
    if re.match(r'^\(\d+(\.\d+)?\)', s):
        return True
    # Leading «[…]» service-bracket — the LLM echoing the prompt's internal
    # marker format into a reply («[вспомнил] Хороший вопрос.» got stored,
    # then resonated forever). Markdown links `[text](url)` are spared by
    # the (?!\() guard.
    if re.match(r'^\[[^\]\n]{1,40}\](?!\()', s):
        return True
    # Non-answer placeholders («…тишина… …») are not memories — never store or
    # recall them, else empty-memory silence pollutes future resonance.
    if s.lower().lstrip("…. ").startswith("тишина"):
        return True
    return False


def ingest_response_to_wave(rt: "Runtime", response_text: str) -> None:
    """LLM response → sentence-level text-bound snapshots, provenance «от языка» (TEACHER, not lived-own).
    The reply came THROUGH the language organ (LLM), which voices the wave's own settled thought but also
    fills in knowledge of its own — so what re-surfaces must read as «озвучил язык», like a teacher's words,
    not «я это сам прожил/подумал» (Igor 2026-07-17: разделить своё от подсказанного). The WAVE-only path
    (`wave_response`, no LLM) stays «сам говорил» — that IS the substrate's own. felt-stamp is softened at
    ingest (heard ≠ lived all through the body).

    GATED by `rt.s2_teaches`, and OFF by default since 2026-07-23: S2 is a pure VERBALIZER — it voices,
    the wave does not learn from the spoken REPLY. Measured cost of the old default: over half of new
    snapshots were the model's own words, and on recall the wave put its own confabulation ABOVE what
    the interlocutor actually said.
    ⊙ This gate is about REPLIES ONLY. The substrate's own settled thought («придумал») writes to the
    wave unconditionally and as «сам додумался» — its content is the wave's own ИТОГ, and it was never
    what «обратное эхо» meant. It used to share this function, so the switch-off silenced it too."""
    if not getattr(rt, "s2_teaches", False):
        return                                   # verbalizer-only — the wave doesn't learn from its voiced reply
    ingest_text_to_wave(rt, response_text, source="language_voiced")


def ingest_text_to_wave(rt: "Runtime", text: str, source: str) -> None:
    """Generic text → sentence-level phase_memory entries.

    Lighter than ingest_book — no graph node (caller may have added).
    Inject sentence rhythm к body (gentle 40% blend), tick, snapshot
    phases + bind text. Sources: 'baddle_response' (LLM), 'user_message'
    (chat input в wave-only mode), 'snippet' (manual feed).

    Skips polluted entries (similarity-prefix leak) — prevents feedback
    loop где LLM echoed wave format → re-ingested → re-surfaced.
    """
    if not text or not text.strip():
        return
    import numpy as _np
    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
    from process.book_ingest import split_sentences

    # min_chars=2 для chat: book_ingest's default 10 filtered «привет» (6 chars)
    # — Igor sent 10x «привет», none reached phase_memory, retrieval always
    # returned «тишина» because nothing matching ever got stored.
    sentences = split_sentences(text, min_chars=2, max_sentences=10)
    if not sentences:
        return
    # Filter polluted sentences before ingest
    sentences = [s for s in sentences if not is_text_polluted(s)]
    if not sentences:
        return
    # Topological-role co-occ (docs/relational-topology.md) — accumulate word co-occurrence so a node's ROLE
    # (centre/container/periphery) can be read from the SHAPE of its neighbourhood. This is the analogy
    # channel ORTHOGONAL to the embedder (which carries domain): папа~солнце isomorphic by topology though
    # embedding-distant. Birth only here; the recall-side role-match is a later slice. Best-effort.
    # Higher-d text phases (TEXT_PHASE_DIM) — pure semantic signature, no body hijack.
    adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
    # Felt MOMENT of this message — bound к each snapshot so a later recall carries
    # «когда я это пережил» (V1 episodic). Same stamp the book ingest uses (one helper:
    # chem + valence + state_phases; display fields derive on read via projections.py).
    _felt = rt._felt_context()
    if source == "language_voiced" and "valence" in _felt:
        # heard ≠ lived all through the body — soften the affective stamp so a re-surfacing teacher-line
        # colours the mood LESS than a genuinely lived moment (the «echo, not event» gain the daydream uses).
        try:
            from api.runtime_affect import _DAYDREAM_AFFECT_GAIN as _voiced_gain
        except Exception:
            _voiced_gain = 0.33
        _felt = {**_felt, "valence": float(_felt.get("valence", 0.0)) * _voiced_gain}
    # ONE embedder call for all sentences — not one round-trip each (profiled blocker 2026-06-25).
    try:
        all_phases = _np.asarray(adapter.encode_batch(sentences, rt.text_encoder), dtype=float) % (2 * _np.pi)
    except Exception:
        return
    for idx, sentence in enumerate(sentences):
        text_phases = all_phases[idx]
        # Phonetic «how it sounded» (cochlear) is DEFERRED. Synthesising pseudo-audio + the 24-band
        # gammatone+Hilbert filter is ~2s/sentence (profiled 2026-06-26) and runs BEFORE the reply returns
        # → it would delay the answer. But cochlear is SECONDARY: semantic text_phases is the primary recall
        # address; cochlear only precision-weights wave_walk + feeds REM replay, both behind
        # `if cochlear_phases` guards. The substrate «hears its own answer» AFTER speaking it, not before —
        # efferent copy follows the motor act. Stored None; filled AT REST by _consolidate_pending_cochlear
        # (autonomic tick), so two-pathway recall + REM still get it, consolidated in quiet. feedback_two_pathway_encoding.
        rt.tick(1)
        rt.substrate.phase_memory.add(
            text_phases, ts=float(rt.loop.ts),
            context={
                "text": sentence[:300],
                "source": source,
                "kind": "sentence",
                "cochlear_phases": None,             # deferred → consolidated at rest
                **_felt,                             # chem + valence + state_phases
            },
        )


def _consolidate_pending_cochlear(rt, limit: int = 3) -> int:
    """Rest-time consolidation of the DEFERRED phonetic pathway. ingest_text_to_wave stores sentence
    snapshots with cochlear_phases=None (synth is ~2s/sentence — kept off the reply path; the substrate
    hears its own answer AFTER speaking it). Called from the autonomic tick AT REST, this fills a few
    pending snapshots' «how it sounded» from their stored text, so two-pathway recall + REM replay still
    have it — consolidated in quiet, like real perceptual consolidation. Tri-state on the field: None =
    pending, [] = tried-but-failed (no retry loop), list = done. Returns how many were filled this call."""
    import numpy as _np
    pm = getattr(getattr(rt, "substrate", None), "phase_memory", None)
    adapter = getattr(rt, "_cortical_text_adapter", None)
    if pm is None or adapter is None:
        return 0
    done = 0
    for snap in pm._snapshots:
        if done >= limit:
            break
        ctx = snap.context
        if not ctx or ctx.get("cochlear_phases") is not None or ctx.get("kind") != "sentence":
            continue                                  # already filled/tried, or not a deferred sentence snap
        text = str(ctx.get("text", "")).strip()
        if not text:
            ctx["cochlear_phases"] = []               # nothing to synth — mark tried
            continue
        try:
            coch = adapter.encode(text)
            ctx["cochlear_phases"] = [float(p) for p in _np.asarray(coch, dtype=float) % (2 * _np.pi)]
            done += 1
        except Exception:
            ctx["cochlear_phases"] = []               # mark tried (avoid retrying an un-synthesizable text)
    return done


def wave_walk(
    rt: "Runtime",
    user_text: str,
    n_steps: int = 3,
    min_similarity: float = 0.20) -> list[dict]:
    """FIELD recall — memory as a MEDIUM the wave relaxes through (2026-07-04; probe 2/2 vs the
    old greedy walk's 1/2, and the chain carries provenance).

    The query seeds an arrival-time field over the top-M window of text-bound snapshots; edge
    costs are RANK-CONTRAST (the window's own sim distribution — nomic sims compress into
    0.85-0.96, a flat fill; rank restores the terrain). The chain = the first n_steps items by
    arrival: kin entries stay together (the greedy walk's lateral inhibition pushed RELATED
    records away), and each item carries `via` — the associative path it was recalled through
    (кот → крыша → черепица → Феодосия).

    body_blend is legacy (the cursor drift died with the greedy walk) — accepted, unused.

    Returns ordered chain {text, phases, similarity (direct, for consumers), age_seconds,
    source, via} — пустой list если memory не помнит ничего similar.
    """
    import numpy as _np
    from core.phase_memory import circular_similarity

    adapter = getattr(rt, "_resonance_text_adapter", None)
    if adapter is None:
        from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
        adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
        rt._resonance_text_adapter = adapter

    # Encode user query в same 8-d text space as stored entries
    try:
        cursor_phases = adapter.encode(user_text, rt.text_encoder)
        cursor_phases = _np.asarray(cursor_phases, dtype=float) % (2 * _np.pi)
    except Exception:
        return []

    # Phonetic «how it sounds» encoding — used as precision modulator
    # in selection. Two-pathway design (см. feedback_two_pathway_encoding):
    # semantic stays primary address, phonetic boosts confidence on matches.
    query_cochlear: "_np.ndarray | None" = None
    try:
        cochlear_raw = rt._cortical_text_adapter.encode(user_text)
        query_cochlear = _np.asarray(cochlear_raw, dtype=float) % (2 * _np.pi)
    except Exception:
        query_cochlear = None

    memory = getattr(rt.substrate, "phase_memory", None)
    if memory is None or len(memory) < 1:
        return []

    chain: list[dict] = []
    chain_snap_refs: list = []         # mutable refs — used by dialog RPE LTP/LTD
    now = float(rt.loop.ts)

    # ── FIELD RECALL (2026-07-04, probe 2/2 vs greedy 1/2) — memory as a MEDIUM the wave relaxes
    # through, not a list the cursor greedily scans. The greedy walk + lateral inhibition died here:
    # inhibition pushed away RELATED entries (the second «за рулём» record lost to случайный хлам),
    # while the least-action path keeps kin together AND carries its own provenance («вспомнил через
    # что»). Same lesson as the affordance field: collapse needs a medium with honest contrast.
    #
    # 1) candidates: the same filters as ever (text-bound, unpolluted, non-voice, dim-matched),
    #    direct sim to the query with the phonetic precision modulation (two-pathway) unchanged;
    # 2) top-M WINDOW by direct sim (the medium; admission floor = min_similarity as before);
    # 3) RANK-CONTRAST edges — nomic sims compress into 0.85-0.96 (a flat fill, no terrain):
    #    cost(u,v) = the fraction of the window's own pairwise sims ≥ sim(u,v) — a rare-strong link
    #    is nearly free, a common-weak one expensive; own-distribution, no constants;
    # 4) Dijkstra from the query; the chain = the first n_steps items by ARRIVAL, each carrying its
    #    via-path. No lateral inhibition (the path can't repeat items), no cursor drift (the path IS
    #    the thread of thought).
    cands: list = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text:
            continue
        text_str = str(text).strip()
        if len(text_str) < 3 or is_text_polluted(text_str):
            continue
        if str(ctx.get("source", "")) == "voice":
            continue  # voice fragments are audio-encoded, not text
        snap_phases = _np.asarray(snap.phases, dtype=float)
        if snap_phases.shape[0] != cursor_phases.shape[0]:
            continue  # dim guard (the stale `!= 8` check once silenced ALL recall — «...тишина...»)
        sim = float(circular_similarity(cursor_phases, snap_phases))
        # Phonetic precision modulation (two-pathway): phonetic match keeps the semantic sim
        # intact, mismatch halves it — on the QUERY edges (the query is what was heard/typed).
        phon_snap = ctx.get("cochlear_phases")
        if query_cochlear is not None and phon_snap:
            try:
                phon_arr = _np.asarray(phon_snap, dtype=float)
                if phon_arr.shape == query_cochlear.shape:
                    sim = sim * (0.5 + 0.5 * float(circular_similarity(query_cochlear, phon_arr)))
            except Exception:
                swallowed()
        if sim >= min_similarity:
            cands.append((sim, snap, snap_phases))
    if cands:
        cands.sort(key=lambda c: -c[0])
        window = cands[:48]                                  # the medium (O(M²), not O(N²))
        m = len(window)
        S = _np.zeros((m + 1, m + 1))
        for i in range(m):
            S[0, i + 1] = S[i + 1, 0] = window[i][0]
            for j in range(i + 1, m):
                S[i + 1, j + 1] = S[j + 1, i + 1] = float(
                    circular_similarity(window[i][2], window[j][2]))
        pool = _np.sort(S[_np.triu_indices(m + 1, k=1)])
        import heapq as _hq
        INF = 1e18
        dist = [INF] * (m + 1)
        prev_node = [-1] * (m + 1)
        dist[0] = 0.0
        pq = [(0.0, 0)]
        while pq:
            d, u = _hq.heappop(pq)
            if d > dist[u] + 1e-12:
                continue
            for v in range(1, m + 1):
                if v == u:
                    continue
                nd = d + float(1.0 - _np.searchsorted(pool, S[u, v], side="left") / len(pool)) + 1e-3
                if nd < dist[v] - 1e-12:
                    dist[v] = nd
                    prev_node[v] = u
                    _hq.heappush(pq, (nd, v))
        # CLONE FOLDING — the one honest half of the dead lateral inhibition: the same text
        # re-ingested N times (10× «привет») arrives as a pack and would eat the chain. Fold
        # arrivals nearly identical to an already-chosen item; the threshold is the window's OWN
        # p99 sim (clones live in the extreme tail; a diverse memory's p99 stays above kin, so
        # RELATIVES — за-рулём family — still arrive together, which inhibition used to kill).
        dup_thr = float(pool[-max(1, len(pool) // 100)])
        chosen_ph: list = []
        order = sorted(range(1, m + 1), key=lambda v: dist[v])
        for v in order:
            if len(chain) >= n_steps:
                break
            if dist[v] >= INF / 2:
                continue
            sim_v, snap, _ph = window[v - 1]
            if chosen_ph and any(float(circular_similarity(_ph, c)) >= dup_thr for c in chosen_ph):
                continue
            chosen_ph.append(_ph)
            ctx = snap.context or {}
            via = []
            cur = prev_node[v]
            while cur > 0:                                   # provenance — «вспомнил через что»
                via.append(str((window[cur - 1][1].context or {}).get("text", ""))[:80])
                cur = prev_node[cur]
            chain.append({
                "text": str(ctx.get("text", "")).strip()[:200],
                "phases": [float(p) for p in snap.phases],
                "similarity": round(sim_v, 3),
                "age_seconds": round(max(0.0, now - snap.ts), 2),
                "source": str(ctx.get("source", "")),
                "via": list(reversed(via)),
            })
            chain_snap_refs.append(snap)

    # CAUSAL extension (cross-space ring, step 2): the walk so far traversed FELT/semantic resonance
    # (phase_memory); now let belief_core carry it ONE causal step — predict the EFFECT of the last
    # fragment and append it («…и из этого следует…»), so the directed walk crosses into the causal space
    # too. Silent when the wave has no learned effect. The walk now spans felt + causal, not one space.
    if chain:
        bc = getattr(rt.substrate, "belief_core", None)
        last_text = chain[-1].get("text", "")
        if bc is not None and last_text:
            _cemb = _np.asarray(rt.text_encoder.encode(last_text), dtype=float)
            from process.open_question import _load_belief_window
            _load_belief_window(rt, _cemb)
            if bc.n_nodes >= 2:
                _nxt, _ov = bc.predict(bc._project(_cemb))
                if _nxt is not None and float(_ov) > 0.5:
                    _eff = rt.graph.get_node(int(_nxt))
                    if (_eff and _eff.text
                            and not any(c.get("text", "")[:60] == _eff.text[:60] for c in chain)):
                        chain.append({
                            "text": _eff.text[:200],
                            "phases": [],
                            "similarity": round(float(_ov), 3),
                            "age_seconds": 0.0,
                            "source": "causal",
                        })

    # Side-effect: expose chain snap refs за dialog RPE LTP/LTD next turn.
    rt._last_chain_snap_refs = chain_snap_refs

    return chain


def _self_estranged(rt: "Runtime") -> bool:
    """«Не я сейчас» — `self_recognition` is an outlier-LOW vs its own recent
    history (mean − 2σ) → don't lean on recall; let the LLM answer from general
    knowledge. Substrate-relative; quiet until a distribution exists.

    Recall STRENGTH is no longer a stashed scalar: it EMERGES per-query from the
    `adaptive_resonance_threshold` outlier filter in the wave-grounding (strong
    resonance surfaces several snaps, weak none — the filter IS the gate, working
    from the first query on a loaded corpus). This guard only VETOES that grounding
    when the substrate doesn't recognize its own current state.
    """
    import numpy as _np
    sr = float(getattr(rt.loop, "_last_self_recognition", 0.0))
    sr_hist = getattr(rt, "_self_recognition_hist", None)
    if sr_hist is None:
        sr_hist = []
        rt._self_recognition_hist = sr_hist
    sr_hist.append(sr)
    if len(sr_hist) > 100:
        sr_hist.pop(0)
    if len(sr_hist) < 30:
        return False
    sa = _np.asarray(sr_hist, dtype=float)
    return sr < float(sa.mean()) - 2.0 * float(sa.std())


# ── Threads — graph navigation over the branch structure (Slack-style) ──────
# A thread = the branched_from subtree of conversational nodes (the side
# conversation that forked from a card). Built over edges that already exist;
# analogy bridges (branched_from edges whose child is an analogy_bridge node)
# are excluded — those are internal transfer, not conversation.

_THREAD_CHILD_TYPES = frozenset({"user_message", "baddle_response", "wave_response"})


# ── Thread-scoped LLM context (Phase B) — lineage + auto-collapse ────────────
# A reply within a thread should see the THREAD's own lineage (root → … →
# parent), not the main-channel history. When the lineage outgrows the budget,
# older turns collapse into a recap — the convergence half of the cone cycle
# applied to a thread (accumulate divergence in the branch → collapse to a gist).

_THREAD_CTX_MAX_CHARS = 6000   # ~token proxy; over this → auto-collapse
_THREAD_KEEP_RECENT = 6        # last N turns always kept verbatim



_OWN_VOICE_TYPES = frozenset({"baddle_response", "wave_response"})


def load_belief_window(rt, query_emb, k: int = 16) -> None:
    """Рабочая память разговора: узлы графа, резонирующие со входом, и их причинные соседи грузятся в окно
    веры (`accrete_window` — свежее освежается, остальное осыпается само), рёбра «что за чем» пересаживаются."""
    bc = rt.substrate.belief_core
    g = rt.graph

    def _loadable(node):
        return (node is not None and node.embedding and str(getattr(node, "type", "")) not in _OWN_VOICE_TYPES
                and float(getattr(node, "confidence", 0.5)) >= 0.4)
    hits = g.retrieve_similar(query_emb, top_k=k, min_similarity=0.3, scope="graph", exclude_types=set(_OWN_VOICE_TYPES))
    loaded = {}
    for nid, _sim in hits:
        node = g.get_node(nid)
        if _loadable(node):
            loaded[nid] = bc._project(node.embedding)
    seed = set(loaded)
    for rel in ("caused_by", "followed_by"):
        for a, b in g.get_edges(rel):
            if a in seed and b not in loaded and _loadable(g.get_node(b)):
                loaded[b] = bc._project(g.get_node(b).embedding)
            elif b in seed and a not in loaded and _loadable(g.get_node(a)):
                loaded[a] = bc._project(g.get_node(a).embedding)
    bc.accrete_window([(str(nid), ph) for nid, ph in loaded.items()])
    for rel in ("caused_by", "followed_by"):
        for a, b in g.get_edges(rel):
            if a in loaded and b in loaded:
                bc.plant_edge(loaded[a], loaded[b])


def execute(rt: "Runtime", text: str, session_id: str | None = None,
            prev_session_indices: list[int] | None = None, history_override: list[dict] | None = None,
            focus_thread: bool = False) -> tuple[str, dict, int, list[str], list[dict]]:
    """Круг разговора: ошибка предсказания прошлого ответа → химия; вход в кору формой (звук) и смыслом;
    окно веры из графа по входу; своё припоминание волной до слова (`wave_walk` — снимки, что кормят
    ответ, судятся следующим входом); рот со своим состоянием и памятью; вход ложится в гиппокамп."""
    from process.chat_session import record_session_turn, session_history
    rt._mark_user_activity()
    rt._apply_dialog_feedback(rt._compute_dialog_rpe(text))
    sess_history = (history_override if history_override is not None
                    else session_history(rt, session_id, prev_session_indices))
    rt._set_cortical_input_slot(*rt.CORTICAL_PHONEMIC_SLOTS, phases=rt._cortical_text_adapter.encode(text))
    rt._set_cortical_input_slot(*rt.CORTICAL_SEMANTIC_SLOTS,
                                phases=rt._cortical_semantic_adapter.encode(text, rt.text_encoder))
    try:
        load_belief_window(rt, rt.text_encoder.encode(text))
    except EmbedderUnavailable:
        swallowed()
    wave_resonance_lines: list[str] = []
    wave_resonance_items: list[dict] = []
    try:
        from process.llm_gateway import _wave_resonance_lines, wave_resonance_lines_with_phases
        wave_resonance_lines = _wave_resonance_lines(text, rt, rt.substrate, rt.text_encoder, top_k=3)
        wave_resonance_items = wave_resonance_lines_with_phases(text, rt, rt.substrate, rt.text_encoder, top_k=3)
    except Exception:
        wave_resonance_lines, wave_resonance_items = [], []
    try:
        wave_walk(rt, text, n_steps=3)
    except Exception:
        swallowed()
    rt._last_self_estranged = _self_estranged(rt)
    _llm_kwargs = dict(runtime=rt, lang="ru", history=sess_history)
    if focus_thread:
        _llm_kwargs["rag_top_k"] = 0
        _llm_kwargs["suppress_wave"] = True
    _u, response_nid, response = rt.llm_gateway.chat_and_record(
        text, rt.substrate, rt.loop.state, graph=rt.graph, text_encoder=rt.text_encoder, **_llm_kwargs)
    rt.graph.link_chat_continuation(_u)
    record_session_turn(rt, session_id, _u, response_nid)
    ingest_text_to_wave(rt, text, source="user_message")
    if response:
        ingest_response_to_wave(rt, response)
    rt._track_response_for_dialog_rpe(response or "", rt._last_chain_snap_refs)
    return (response, rt.state_snapshot(), response_nid, wave_resonance_lines, wave_resonance_items)
