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
  3. User text + response pushed к streaming adapter для substrate to
     «hear» word-by-word.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional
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
    try:
        from process.role_topology import accumulate_cooc
        accumulate_cooc(rt, sentences)
    except Exception:
        swallowed()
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
        try:
            rt.tick(1)
        except Exception:
            swallowed()
        try:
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
        except Exception:
            swallowed()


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
    min_similarity: float = 0.20,
    body_blend: float = 0.5,
) -> list[dict]:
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
    try:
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
    except Exception:
        swallowed()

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


def _input_settled(retrieved) -> bool:
    """Did the input find a DIRECT match — a retrieval hit that STANDS OUT over the rest (substrate-relative
    `adaptive_resonance_threshold`, the same standout test the ladder's step-4 detector uses)? If so, the
    topology analogy channel (a FALLBACK rung) stays quiet — analogy fires «когда неочевидно», not every turn
    (Igor 2026-06-25: «люди ищут связи когда неочевидно, не думают о связях каждый шаг»). Too few hits to judge
    a standout → treat as NOT settled (the analogy may help; role_match self-gates by returning [] when no
    role-mate exists, so probing a thin retrieval is harmless)."""
    try:
        import numpy as _np
        from core.phase_memory import adaptive_resonance_threshold, _ADAPTIVE_MIN_SAMPLES
        sims = [float(s) for _, s in (retrieved or [])]
        if len(sims) <= _ADAPTIVE_MIN_SAMPLES:
            return False
        return sims[0] >= adaptive_resonance_threshold(_np.asarray(sims[1:]))
    except Exception:
        return False


def _parse_hand_command(text: str):
    """A direct command to the HAND, or None. Returns ("write"|"draw"|"redraw", arg):
      «напиши / напечатай X»      → write the text X by hand,
      «нарисуй / изобрази X»      → draw X (a word → written; «что видишь» → redraw live),
      «перерисуй…» / «…что видишь» → redraw whatever the eye sees now.
    Not a question for the LLM — the body acts. Case preserved for the written word."""
    import re
    raw = (text or "").strip()
    m = re.match(r"^\s*(напиши|напечатай|нарисуй|изобрази|перерису\w+)\b(.*)$", raw, re.IGNORECASE)
    if not m:
        return None
    verb_raw = m.group(1).lower()
    arg = m.group(2).strip()
    arg = re.sub(r"^((мне|нам|пожалуйста|слово|букву|цифру|это|вот\s+это)\s+)+", "", arg, flags=re.IGNORECASE).strip()
    arg = arg.strip(" \"'«».,!?:;—-").strip()
    if verb_raw.startswith("перерису") or re.search(r"что\s+(видишь|вижу|перед)", arg, re.IGNORECASE):
        return ("redraw", "")
    verb = "write" if verb_raw in ("напиши", "напечатай") else "draw"
    if not arg:
        return ("redraw", "") if verb == "draw" else None
    return (verb, arg)


def execute(
    rt: "Runtime",
    text: str,
    wave_only: bool = False,
    session_id: str | None = None,
    prev_session_indices: list[int] | None = None,
    prefer_chat: bool = False,
    history_override: list[dict] | None = None,
    focus_thread: bool = False,
) -> tuple[str, dict, int, list[str], list[dict]]:
    """Chat round. Returns (response, state_snapshot, response_node_id,
    wave_resonance_lines, wave_resonance_items).

    `wave_only=True` — pure wave dialog: skips LLM entirely. Response
    derived от phase_memory resonance retrieval; substrate quotes its
    own text-bound snapshots that match user's stimulus phase pattern.
    Когда memory пуст или не matches → «...тишина...». LLM не calling
    значит мгновенный отклик + zero deps на external model.

    `prefer_chat=True` — UI banner saw a mode match and user explicitly
    chose «just chat». Skip auto mode-tool dispatch so the user gets
    a plain chat reply без surprise hybrid_think escalation.
    """
    from process.chat_session import record_session_turn, session_history

    # Fresh per turn — the gateway fills this with «chat»-mode state observations; clearing here keeps
    # a wave-only / non-LLM turn from surfacing a previous turn's stale values (Igor 2026-06-18).
    rt._state_channel_obs = {}
    rt._mark_user_activity()
    rt._mark_origin("user_input")

    # Dialog-level RPE: substrate's last response was a prediction of what
    # follows; this user message is ground truth. Compute RPE BEFORE the new
    # response generates — perturbs 5HT axis and LTP/LTD's last chain snaps.
    # No-op on the first turn (last_response_phases is None).
    try:
        _dialog_rpe = rt._compute_dialog_rpe(text)
        rt._apply_dialog_feedback(_dialog_rpe)
    except Exception:
        swallowed()

    # An open_question baddle voiced may be ANSWERED by this turn — if it resonates with
    # the question's topic, discharge that loop (#2). Off-topic → the gap stays open and
    # will resurface to re-ask (process/open_question).
    try:
        from process.open_question import maybe_close_question
        maybe_close_question(rt, text)
    except Exception:
        swallowed()

    # Resolve multi-turn LLM history. `history_override` (a thread reply passes
    # the auto-collapsed thread lineage) wins; else the session history seeded
    # от the client's prev_session_indices resume handle.
    sess_history = (
        history_override if history_override is not None
        else session_history(rt, session_id, prev_session_indices)
    )
    try:
        rt.streaming_adapter.push_text(text)
    except Exception:
        swallowed()
    # Phonemic cortical input — text → IPA → pseudo-audio → cochlear → phases
    # → slot [0, PHONEMIC_DIM). Substrate hears the message as audio, the same
    # way microphone audio enters (feed_audio uses the SAME adapter slot).
    try:
        text_cortical = rt._cortical_text_adapter.encode(text)
        rt._set_cortical_input_slot(
            *rt.CORTICAL_PHONEMIC_SLOTS, phases=text_cortical,
        )
    except Exception:
        swallowed()

    # Semantic cortical input — text → embedder → PhaseTextAdapter(64) → slot [21, 85). The MEANING
    # path riding alongside phonemic FORM (two-pathway, todo-32): units carry sense, so cross-time
    # STDP learns causal MEANING from lived experience, not just form-transitions. Audio has no
    # semantic feed (a sound isn't text) — it stays form-only, as ears do.
    try:
        sem_phases = rt._cortical_semantic_adapter.encode(text, rt.text_encoder)
        rt._set_cortical_input_slot(
            *rt.CORTICAL_SEMANTIC_SLOTS, phases=sem_phases,
        )
    except Exception:
        swallowed()

    # RAG retrieval for the LLM's context. It no longer drives a cortical slot: that channel carried
    # `node_id_to_phase`, a stable HASH of the retrieved node's id at a rank-dependent position, and a
    # hash has no metric — two semantically close nodes get unrelated angles, so STDP could only bind
    # exact repeats. Measured with the unrelated-pair baseline the old probe lacked: training on a
    # shared retrieval pushed «кот»/«кошка» APART while an unrelated pair drifted together, binding
    # specificity −0.102. The field's memory channel is now belief's held portrait (written every tick
    # in the runtime tick, adapters/phase_belief) — the organ that recognises, on a code that carries
    # distance. The graph keeps its own four roles, RAG for the LLM among them (docs/graph-roles.ru.md).
    try:
        if rt.graph is not None and rt.text_encoder is not None:
            query_emb = rt.text_encoder.encode(text)
            retrieved = rt.graph.retrieve_similar(
                query_emb,
                top_k=8,                       # what the LLM context wants, with dedup headroom
                min_similarity=0.4,
                scope="graph",
                exclude_types={"baddle_response", "wave_response"},
            )
            # Stash for llm_gateway — avoids second graph walk per turn.
            rt._last_rag_cache = {
                "query_emb": query_emb,
                "retrieved": retrieved,
                "min_similarity": 0.4,
            }
            # Ladder STEP 4 — engaged by FORM, not orphan (docs/relational-topology.md §лестница, Igor 2026-06-23). An input
            # that didn't settle directly (no standout node in the RAG walk) may still be held by a ROLE-
            # CLUSTER — the same role played in another domain («вожак в центре стаи» ↔ «ядро в центре атома»,
            # «солнце в центре системы»). That cluster is bound by Hebb/form, its members embedding-DISTANT,
            # so the proximity walk (min_sim 0.4) wouldn't pull them — the thought «дотянулась через форму»,
            # not nearness. Mix the cluster into the LLM context as a structural analogue (floor-sim = the RAG
            # min_similarity, so a form-engaged node enters at the relevance of a borderline proximity hit and
            # isn't crowded out by nothing). `_engages_via_role` returns the cluster ONLY when no node stood out
            # AND the background resonance beats the substrate's own typical — else None (settled / truly
            # orphan → question, step 5). Appended AFTER the cortex slice (line above) so the analogue reaches
            # only deliberate S2 reasoning, not the cortical form channel. Probe: ladder_wire_probe.
            try:
                from process.open_question import _engages_via_role
                kin = _engages_via_role(rt, text, emb=query_emb)   # re-use the turn's embedding, no 2nd encode
                if kin:
                    seen = {nid for nid, _ in retrieved}
                    retrieved.extend((n.id, 0.4) for n in kin if n.id not in seen)
            except Exception:
                swallowed()
            # Slice 2 — TOPOLOGICAL role-match (docs/relational-topology.md), the analogy channel ORTHOGONAL
            # to the embedder. A role-bearing word of the input (папа) → same-role words in OTHER domains
            # (солнце/столица — role_match's star/degree gap-cut) → their carrier nodes, mixed in as a
            # structural analogue the embedder CAN'T reach: it carries DOMAIN (папа~мама), topology carries
            # ROLE (папа~солнце, embedding-far). topology_match_probe: role-mates are embedding-far AND
            # disjoint from the embedder's picks. Capped at 3 so it punctuates, not floods.
            try:
                from process.role_topology import role_match, _tokens
                # Analogy is a FALLBACK rung (the engagement ladder) — fire slice-2 ONLY when the input did NOT
                # settle directly (no standout retrieval hit). «Связи ищут когда неочевидно, не каждый шаг»
                # (Igor 2026-06-25). role_match self-gates (returns [] without a role-mate), so a thin retrieval
                # is safe; this keeps the channel from analogising every turn over already-grounded input.
                if not _input_settled(retrieved):
                    toks = _tokens(text)
                    mates = set()
                    for w in toks:
                        ctx = [t for t in toks if t != w]   # co-present words pick w's active SENSE (polysemy)
                        mates.update(m for m, _ in role_match(rt, w, k=3, context=ctx))
                    if mates:
                        seen = {nid for nid, _ in retrieved}
                        added = 0
                        # Inverted-index lookup, not an O(all nodes) scan — F11 «one walk», big-graph ready.
                        for nid in rt.graph.nodes_with_words(
                            mates, types=("user_message", "baddle_response", "wave_response"),
                        ):
                            if added >= 3:
                                break
                            if nid not in seen:
                                retrieved.append((nid, 0.4))
                                seen.add(nid)
                                added += 1
                # role_kin USE — persisted analogies the drift already found and KEPT as edges (papa↔столица
                # by role). If a carrier of an input word has a role_kin edge, pull the linked node DIRECTLY —
                # recall the connection без re-deriving it. Closes the persist→use loop (runtime_affect drift).
                seen2 = {nid for nid, _ in retrieved}
                in_words = set(_tokens(text))
                k_added = 0
                for a, b in rt.graph.get_edges("role_kin"):
                    if k_added >= 3:
                        break
                    for src, dst in ((a, b), (b, a)):
                        ns = rt.graph.get_node(src)
                        if ns and dst not in seen2 and in_words & set(_tokens(getattr(ns, "text", ""))):
                            retrieved.append((dst, 0.4))
                            seen2.add(dst)
                            k_added += 1
                            break
            except Exception:
                swallowed()
    except Exception:
        swallowed()

    # Compute wave resonance — phase_memory snapshots что отозвались.
    # Same retrieval как LLM context gets. Surface к user explicitly.
    # Structured items carry stored phases — client renders bound text
    # AND synthesizes substrate's «voice» (pent tonal phrase derived от
    # stored phase pattern) синхронно.
    wave_resonance_lines: list[str] = []
    wave_resonance_items: list[dict] = []
    try:
        from process.llm_gateway import (
            _wave_resonance_lines,
            wave_resonance_lines_with_phases,
        )
        wave_resonance_lines = _wave_resonance_lines(
            text, rt, rt.substrate, rt.text_encoder, top_k=3,
        )
        wave_resonance_items = wave_resonance_lines_with_phases(
            text, rt, rt.substrate, rt.text_encoder, top_k=3,
        )
    except Exception:
        wave_resonance_lines = []
        wave_resonance_items = []

    # ──── Hand: «напиши / нарисуй X» → the substrate WRITES / DRAWS it with its own hand ──
    # The intent is RECOGNISED by resonance (process.hand_intent), not a regex intercept — «изобрази
    # собаку» / «можешь начертить круг» fire the same as «нарисуй X», and the substrate learns the phrasing
    # from use (regex is only the bootstrap seed + offline fallback). «напиши X» writes text from its learned
    # glyph forms; «нарисуй X» draws X's FORM if it has seen it, else honestly says it doesn't know how X
    # looks; «нарисуй что видишь» redraws the live view. It emits a 'drawing' event the client renders.
    from process.hand_intent import recognise_hand_intent, learn_hand_phrasing
    _hand = recognise_hand_intent(rt, text)
    if _hand is not None:
        from process.hand import hand_write, hand_draw, hand_draw_form
        verb, arg = _hand
        res = None                                           # did the hand actually ACT? (learn only then)
        vs = getattr(rt, "_video_stream", None)
        if verb == "redraw":
            res = hand_draw(rt, trigger="chat")
            response_text = ("✎ Перерисовываю, что вижу — рука повторяет контуры. Смотри «Действия» → «рисование»."
                             if res else "Сейчас мне нечего перерисовать — глаз ничего не держит (включи камеру или видео в «зрении»).")
        elif verb == "draw":
            # draw X's form FROM MEMORY — only if the substrate has seen it (honest «не знаю» otherwise)
            if vs is not None and vs.knows_form(arg):
                res = hand_draw_form(rt, arg, trigger="chat")
                response_text = (f"✎ Рисую «{arg}» по памяти — смотри «Действия» → «рисование»." if res
                                 else f"Знаю «{arg}», но нарисовать сейчас не вышло.")
            else:
                response_text = (f"Я не знаю, как выглядит «{arg}» — я рисую по памяти только то, что видел глазами. "
                                 f"Покажи мне (наведи камеру в «зрении» или научи «это {arg}»), и я запомню, как это выглядит. "
                                 f"А ещё могу НАПИСАТЬ это слово — скажи «напиши {arg}».")
        elif not (vs is not None and getattr(vs, "_letter_forms", None)):
            response_text = "Я ещё не выучил формы букв — нажми «📖 выучить алфавит» в «рисовании», и я напишу это своей рукой."
        else:
            res = hand_write(rt, arg, trigger="chat")
            if res:
                rb = (res.get("read_back") or "").strip()
                response_text = f"✍ Пишу «{arg}» своей рукой — смотри «Действия» → «рисование»."
                if rb:
                    response_text += f" Читаю свою руку назад: «{rb}»."
            else:
                response_text = f"«{arg}» написать не вышло — таких букв я ещё не знаю."
        # The intent is confirmed by its CONSEQUENCE, not by its own echo: an exemplar is kept only when
        # the hand actually acted. Learning it before the attempt (as this did) let a misfire entrench
        # itself — a classifier that can only dig in. Now a failed act teaches nothing.
        if res:
            learn_hand_phrasing(rt, text, verb)
        try:
            user_nid = rt.text_encoder.to_graph_node(
                rt.graph, text, node_type="user_message", topic="hand_command", confidence=1.0)
            rt.graph.link_chat_continuation(user_nid)
        except Exception:
            user_nid = -1
        response_nid = -1
        try:
            response_nid = rt.text_encoder.to_graph_node(
                rt.graph, response_text, node_type="baddle_response", topic="hand_command",
                confidence=0.8, extras={"via": "hand", "act": _hand[0]})
        except Exception:
            swallowed()
        try:
            record_session_turn(rt, session_id, user_nid, response_nid)
            rt._track_response_for_dialog_rpe(response_text, getattr(rt, "_last_chain_snap_refs", []))
        except Exception:
            swallowed()
        return (response_text, rt.state_snapshot(), response_nid,
                wave_resonance_lines, wave_resonance_items)

    # ──── Tool-routed: substrate enters research mode (cognitive engine) ──
    # Igor's «подумать» chip / explicit trigger keyword → hybrid_think
    # convergence loop (V1 mode_research parity). Returns collapsed text +
    # iteration count instead of regular single-shot chat reply.
    try:
        intent_meta = rt.route_chat_intent(text)
        picked = intent_meta.get("picked_tool")

        # search_memory handler — wave-first retrieval + LLM compile
        # (Igor 2026-05-18: «должны данные из wave передаться»). Substrate's
        # phase_memory does the actual recall through circular_similarity;
        # LLM only stitches the retrieved memories.
        if (
            picked and picked.get("handler") == "search_memory"
            and not prefer_chat
        ):
            from process.search_memory import search_memory as _search_memory
            try:
                user_nid = rt.text_encoder.to_graph_node(
                    rt.graph, text, node_type="user_message",
                    topic="search_memory", confidence=1.0,
                )
                rt.graph.link_chat_continuation(user_nid)
            except Exception:
                user_nid = -1
            result = _search_memory(rt, text)
            response_text = result.get("response") or "…тишина…"
            retrieved = result.get("retrieved", [])
            header = f"◊ Поиск в памяти · {len(retrieved)} резонансов\n\n"
            response_text = header + response_text
            response_nid = -1
            try:
                response_nid = rt.text_encoder.to_graph_node(
                    rt.graph, response_text, node_type="baddle_response",
                    topic="search_memory", confidence=0.8,
                    extras={
                        "via": "search_memory",
                        "retrieved_count": len(retrieved),
                    },
                )
            except Exception:
                swallowed()
            # A memory-search reply is still a reply — feed the clean answer
            # (sans «◊ Поиск …» header) into the wave so it's re-resonable later,
            # not graph-only. But ONLY a real recall is a memory: when nothing
            # resonated (retrieved empty) the «…память не звучит на эту тему»
            # non-answer must NOT enter the wave — it would pollute future
            # resonance, the same reason «…тишина…» is filtered.
            if retrieved:
                try:
                    ingest_response_to_wave(rt, result.get("response") or "")
                except Exception:
                    swallowed()
            record_session_turn(rt, session_id, user_nid, response_nid)
            # F1 (audit 2026-05-28): tool-routed responses also predict the
            # user's next reply — bring under dialog-RPE umbrella. Without
            # this, the next turn's RPE compares к stale `_last_response_phases`
            # from a different prior path, skewing 5HT/NE updates.
            rt._track_response_for_dialog_rpe(
                response_text, getattr(rt, "_last_chain_snap_refs", []),
            )
            return (response_text, rt.state_snapshot(), response_nid,
                    wave_resonance_lines, wave_resonance_items)

        # `think_mode` = V1-port mode-tool handler (process/modes.py, port
        # done 2026-05-18). `think` is the legacy handler — kept compatible
        # для any older tool descriptors floating around.
        if (
            picked and picked.get("handler") in ("think", "think_mode")
            and not prefer_chat
        ):
            mode_id = picked.get("mode_id")
            # Strip trigger keyword from query — «подумай свобода» → «свобода»
            query = text
            for kw in picked.get("keywords") or ():
                low = query.lower()
                if low.startswith(kw.lower()):
                    query = query[len(kw):].strip(' ,:;-').strip()
                    break
            if not query:
                query = text
            # Prefill mode args от raw chat text (V1 prefill_args port).
            args: dict = {}
            if mode_id:
                from process.intent_router import prefill_args
                from process.tools import get_tool
                tool_obj = get_tool(picked.get("name") or mode_id)
                if tool_obj is not None:
                    args = prefill_args(tool_obj, query)
            # Persist user message в graph
            try:
                user_nid = rt.text_encoder.to_graph_node(
                    rt.graph, text, node_type="user_message",
                    topic=mode_id or "think", confidence=1.0,
                )
                rt.graph.link_chat_continuation(user_nid)
            except Exception:
                user_nid = -1
            # Run cognitive engine — multi-iter convergence + mode-aware
            # seed shape / finalize strategy when mode_id set.
            try:
                think_result = rt.think(
                    query, max_iter=50, mode_id=mode_id, args=args,
                )
            except Exception as e:
                think_result = {
                    "final_text": f"⚠ cognitive engine failed: {e}",
                    "iterations": 0,
                    "stop_reason": "error",
                }
            final_text = think_result.get("final_text") or "…тишина… (cognitive engine не сошёлся)"
            iters = think_result.get("iterations", 0)
            stop = think_result.get("stop_reason", "?")
            avg_conf = think_result.get("avg_confidence", 0.0)
            mode_label = picked.get("label") or "research mode"
            # Surface metadata into response — mode label visible
            response_text = (
                f"◊ {mode_label} · {iters} iter · stop:{stop} · conf:{avg_conf}\n\n"
                f"{final_text}"
            )
            response_nid = -1
            try:
                response_nid = rt.text_encoder.to_graph_node(
                    rt.graph, response_text, node_type="baddle_response",
                    topic=mode_id or "think", confidence=float(avg_conf or 0.5),
                    extras={
                        "via": "cognitive_engine",
                        "mode_id": mode_id,
                        "iterations": iters,
                        "stop_reason": stop,
                        "root_node_id": think_result.get("root_node_id"),
                        "final_node_id": think_result.get("final_node_id"),
                    },
                )
            except Exception:
                swallowed()
            # NOTE: the research final_text is fed to the wave inside rt.think
            # (ingest_as_reply) — one place covers every user-facing think path.
            record_session_turn(rt, session_id, user_nid, response_nid)
            rt._record_s2("chat:cognitive_engine")
            # F1: dialog-RPE tracking — same closure as search_memory branch.
            rt._track_response_for_dialog_rpe(
                response_text, getattr(rt, "_last_chain_snap_refs", []),
            )
            return (response_text, rt.state_snapshot(), response_nid,
                    wave_resonance_lines, wave_resonance_items)
    except Exception:
        swallowed()  # fall through к normal chat if intent routing fails

    # ──── Substrate self-recall (pre-cognition) — decides what to SAY ──────
    # The substrate walks its own text-bound phase space FIRST and forms the CONTENT from memory
    # before the verbal layer speaks: «substrate decides what to say», a Libet-style commitment
    # formed before the words. Recall runs BEFORE ingesting this turn → genuine past, not an echo
    # of the just-said message.
    # HONEST BOUNDARY (audit 2026-07-14): this shapes WHAT is said, it does NOT gate WHETHER the LLM
    # speaks. There is no `_recall_is_confident` — that function never existed, the comment claiming
    # it did was aspiration. In the AUTO path the LLM always verbalises (core/wave_bridge: «сигнал
    # есть; авто-гейтинг по нему — нет»); only the explicit wave_only flag answers from the wave
    # alone. An automatic S1-confidence gate is an OPEN roadmap item, not current behaviour.
    try:
        _self_chain = wave_walk(rt, text, n_steps=3)
    except Exception:
        _self_chain = []
    _explicit_wave = bool(wave_only or getattr(rt, "wave_only_global", False))

    if _explicit_wave:
        # Explicit wave_only — raw-inspection mode: surface the recall chain
        # verbatim, no LLM. The AUTO path no longer bypasses the LLM (below).
        user_nid = -1
        try:
            user_nid = rt.text_encoder.to_graph_node(
                rt.graph, text, node_type="user_message",
                topic="chat", confidence=1.0,
            )
            # Chain this turn к the previous turn's last chat node
            rt.graph.link_chat_continuation(user_nid)
        except Exception:
            swallowed()
        # Substrate учится без LLM — ingest user message как text-bound
        # phase_memory snapshot. Future chats могут retrieve этот input
        # back. Substrate's memory растёт от dialog alone.
        try:
            ingest_text_to_wave(rt, text, source="user_message")
        except Exception:
            swallowed()
        chain = _self_chain  # recall already ran above (pre-ingest)

        if chain:
            response_text = "\n".join(f"  • {it['text']}" for it in chain)
        else:
            response_text = "…тишина… (substrate не помнит ничего похожего)"
        # Persist the wave answer as a wave_response node so the chat thread
        # surfaces both sides symmetrically with LLM-mode — BUT only a real
        # answer. A «…тишина…» non-answer is NOT a recallable memory: persisting
        # it (phase-stamped) leaked silence into future resonance (find_resonant
        # surfaced the «тишина» node). Empty chain → no node (response_nid = -1,
        # already a handled case in record_session_turn).
        response_nid = -1
        if chain:
            try:
                response_nid = rt.text_encoder.to_graph_node(
                    rt.graph, response_text, node_type="wave_response",
                    topic="chat", confidence=0.7,
                    extras={"source": "wave_walk"},
                )
                # Phase-tag automatic via graph.phase_stamper (auto-stamp at
                # creation per § Unifying principle move 2).
            except Exception:
                response_nid = -1
        record_session_turn(rt, session_id, user_nid, response_nid)
        # Track response + chain refs for next-turn dialog RPE. wave_walk
        # already set _last_chain_snap_refs as a side effect.
        rt._track_response_for_dialog_rpe(response_text, rt._last_chain_snap_refs)
        # 5th element is wave_resonance_items everywhere (the walk `chain` is already
        # in response_text) — keep the «что отозвалось» channel consistent across modes.
        return (response_text, rt.state_snapshot(), response_nid,
                wave_resonance_lines, wave_resonance_items)

    # AUTO path — the verbal layer (LLM) ALWAYS speaks; the substrate's recall LEADS
    # in proportion to how strongly it resonates. That strength now EMERGES per-query
    # from the adaptive_resonance_threshold outlier filter in the wave-grounding (no
    # stashed scalar). Only the «не я сейчас» estrangement veto is stashed here.
    #
    # The LAST keyword-regex first-responder (wave_proxy) is gone (2026-06-10):
    # chronological «вчера» → the process channel (calendar wall_ts windows);
    # habitual «обычно по утрам» → the same channel's hour-windowing + wave
    # grounding (parse_time_filter already reads «утр»). Both now VERBALIZE
    # through the LLM grounded in the substrate's own recall instead of
    # returning a raw «🕰️ … 74% по фазе времени» card — the same subsumption
    # that earlier dissolved the «помнишь…» semantic regex into wave-grounding.
    rt._last_self_estranged = _self_estranged(rt)

    # LLM path. Pass runtime=rt для wave-overlay state prefix
    # (recent recall + today's consolidation) + A3 response budget.
    # System 2 — LLM chat round (expensive deliberate mode)
    rt._record_s2("chat:llm")
    _llm_kwargs = dict(runtime=rt, lang="ru", history=sess_history)
    if focus_thread:
        # Thread spotlight (Phase C, «нейромаршрутизация») — suppress the global
        # graph; the reply leans ONLY on the thread lineage (history). Posner-
        # style attention at the RETRIEVAL level — reversible per-reply, the
        # substrate's intrinsic dynamics are untouched (autonomy preserved).
        _llm_kwargs["rag_top_k"] = 0
        _llm_kwargs["suppress_wave"] = True
    # Noise gate: an alien-FORM input (key-mash / mojibake — typicality an
    # outlier-low under the substrate's OWN distribution) gets a reply but is NOT
    # remembered. The nodes are KEPT (chat thread stays intact) but flagged
    # `noise` → excluded from recall (retrieve_similar), and neither side enters
    # the wave. Same form-learnability signal that already gates DA + S2 escalation.
    _noise = False
    try:
        _noise = rt._form_learnability(text) < 0.5
    except Exception:
        swallowed()
    _u, response_nid, response = rt.llm_gateway.chat_and_record(
        text, rt.substrate, rt.loop.state,
        graph=rt.graph, text_encoder=rt.text_encoder, **_llm_kwargs,
    )
    if _noise:
        for _nid in (_u, response_nid):
            try:
                _n = rt.graph.get_node(_nid)
                if _n is not None:
                    _n.extras["noise"] = True
            except Exception:
                swallowed()
    # Phase signature universal — auto-stamp at add_node tagged user_nid +
    # response_nid с substrate context (per § Unifying principle move 2).
    # Chain this turn к the previous turn's last chat node
    rt.graph.link_chat_continuation(_u)
    record_session_turn(rt, session_id, _u, response_nid)
    # Wave learns THROUGH the LLM: the user's message enters phase_memory too (was
    # previously only on the wave-only path). Ingested AFTER the LLM's recall ran
    # above, so it can't echo into its own answer.
    if not _noise:
        try:
            ingest_text_to_wave(rt, text, source="user_message")
        except Exception:
            swallowed()
    if response:
        # «Вес к S1», measured: how much of what was just said came out of the substrate's own recall,
        # and how much the language organ filled in. Not a gate — the organ always speaks — but the
        # honest curve the phrase always meant (process/s1_weight).
        try:
            from process.s1_weight import s1_content_weight
            s1_content_weight(rt, response)
        except Exception:
            swallowed()
        try:
            rt.streaming_adapter.push_text(response)
        except Exception:
            swallowed()
        # Substrate hears its own response: sentence-level snapshots →
        # phase_memory с source="baddle_response". Future chats может
        # surface bоlее ранние свои фразы через resonance — continuity
        # самостоятельная, не привязанная к user input alone. Skipped on noise:
        # the reply to gibberish isn't a memory worth recalling.
        if not _noise:
            try:
                ingest_response_to_wave(rt, response)
            except Exception:
                swallowed()
    # Dialog RPE tracking: LLM path used _wave_resonance_lines (inside
    # llm_gateway.chat) which set _last_chain_snap_refs к the snaps that
    # entered the LLM's prompt context — LTP/LTD applies к those when the
    # next user message arrives. RAG-on-graph hits are tracked separately
    # via node.confidence Bayesian updates (process/goals._apply_substrate_delta).
    rt._track_response_for_dialog_rpe(response or "", rt._last_chain_snap_refs)
    return (response, rt.state_snapshot(), response_nid,
            wave_resonance_lines, wave_resonance_items)


def _branch_via_mode(rt: "Runtime", node_id: int, text: str, mode: str) -> dict:
    """Branch via a thinking mode (horizon / tournament / dispute) — records the
    question + the mode's answer as a threaded turn (both `branched_from`), so a
    deep-mode branch sits in the thread tree like a chat branch. rt.think runs
    the convergence engine with the mode; its own deep artifacts also land in the
    graph (visible in the thinking-stream)."""
    uid = rt.text_encoder.to_graph_node(
        rt.graph, text, node_type="user_message", topic="chat",
        extras={"parent_card_id": node_id, "mode": mode},
    )
    rt.graph.add_edge(node_id, uid, "branched_from")
    final = None
    think_node_id = -1
    try:
        think = rt.think(text, mode_id=mode) or {}
        final = think.get("final_text")
        think_node_id = think.get("final_node_id", -1)
    except Exception:
        final = None
    rid = -1
    if final and final.strip():
        rid = rt.text_encoder.to_graph_node(
            rt.graph, final.strip(), node_type="baddle_response", topic="chat",
        )
        rt.graph.add_edge(uid, rid, "branched_from")
    return {
        "branch_node_id": uid, "response": (final or None),
        "response_id": rid, "state": rt.state_snapshot(),
        "mode": mode, "think_node_id": think_node_id,
    }


def branch_from_card(rt: "Runtime", node_id: int, text: str,
                     prefer_chat: bool = True,
                     mode: str | None = None) -> Optional[dict]:
    """Card-as-branch-point — the user replies FROM a card (an emission or a
    prior turn). The substrate's reply is threaded from that node and a
    `branched_from` edge records the branch — clicking a resonant card and
    answering there spawns a graph branch from it. Returns the branch result,
    or None if the card node is missing / deleted.

    Reuses `rt.chat` (sentiment, session threading, save). The new user node it
    creates (at index = the node count captured before the call) becomes the
    branch child of the card.
    """
    card = rt.graph.get_node(node_id)
    if card is None or card.scope == "deleted":
        return None
    # Mode branch — continue via a thinking mode (deep dive) instead of a chat
    # reply. Records its own threaded question+answer turn.
    if mode:
        return _branch_via_mode(rt, node_id, text, mode)
    # Phase B — the reply sees the THREAD's own lineage (auto-collapsed when
    # long), not the main-channel history. Threads carry their own context.
    hist = thread_history(rt, node_id)
    before = len(rt.graph.nodes)
    response, state, response_id, resonance, items = rt.chat(
        text, prev_session_indices=[node_id], prefer_chat=prefer_chat,
        history_override=(hist or None),
        focus_thread=True,   # Phase C — spotlight on the thread, suppress the rest
    )
    branch_uid = None
    if before < len(rt.graph.nodes):
        node = rt.graph.get_node(before)
        if node is not None and node.type == "user_message":
            rt.graph.add_edge(node_id, before, "branched_from")
            node.extras["parent_card_id"] = node_id
            branch_uid = before
            # The substrate's reply continues the branch — keep it in the
            # thread tree (so a thread view shows the full side conversation).
            if isinstance(response_id, int) and response_id >= 0:
                rt.graph.add_edge(branch_uid, response_id, "branched_from")
    return {
        "branch_node_id": branch_uid,
        "response": response,
        "response_id": response_id,
        "state": state,
        "wave_resonance_items": items,
    }


def card_resonance(rt: "Runtime", node_id: int, top_k: int = 5) -> Optional[list]:
    """What resonates with a card — its resonant graph neighbourhood, for the
    «без reply → что срезонировало → продолжить» continuation. Phase-state
    resonance via the card's creation signature (paradigm-native «срезонировало»);
    semantic fallback (`retrieve_similar`) when the card carries no phase tag or
    nothing resonates. Excludes the card itself + signal markers. Returns None
    if the card node is missing/deleted, else a (possibly empty) list of
    {node_id, text, type, similarity}.
    """
    card = rt.graph.get_node(node_id)
    if card is None or card.scope == "deleted":
        return None
    items: list[dict] = []
    seen: set[int] = {int(node_id)}
    # Text-dedup — same-text nodes (e.g. user_message + its hypothesis twin)
    # collapse to one continuation offer. The card's own text is pre-seeded.
    seen_texts: set[str] = {str(card.text or "").strip().lower()}
    probe = (card.extras or {}).get("phases_at_creation")
    if probe:
        try:
            hits = rt.find_resonant(
                probe_phases=probe, sources=["graph"], top_k=top_k * 3,
            )
        except Exception:
            hits = []
        for h in hits:
            payload = h.get("payload") or {}
            nid = payload.get("node_id")
            text = str(h.get("text") or "").strip()
            if nid is None or int(nid) in seen or not text:
                continue
            if text.startswith("signal:") or text.lower() in seen_texts:
                continue
            seen.add(int(nid))
            seen_texts.add(text.lower())
            items.append({
                "node_id": int(nid), "text": text,
                "type": str(payload.get("node_type") or ""),
                "similarity": round(float(h.get("similarity") or 0.0), 4),
            })
            if len(items) >= top_k:
                break
    # Semantic fallback — no phase tag or nothing phase-resonant surfaced.
    if not items and card.embedding is not None:
        try:
            sims = rt.graph.retrieve_similar(
                card.embedding, top_k=top_k + 1, min_similarity=0.4,
                scope="graph",
            )
        except Exception:
            sims = []
        for nid, sim in sims:
            if int(nid) in seen:
                continue
            n = rt.graph.get_node(nid)
            if not (n and n.text and n.text.strip()):
                continue
            ntext = n.text.strip()
            if ntext.lower() in seen_texts:
                continue
            seen.add(int(nid))
            seen_texts.add(ntext.lower())
            items.append({
                "node_id": int(nid), "text": ntext,
                "type": n.type, "similarity": round(float(sim), 4),
            })
            if len(items) >= top_k:
                break
    return items


# ── Threads — graph navigation over the branch structure (Slack-style) ──────
# A thread = the branched_from subtree of conversational nodes (the side
# conversation that forked from a card). Built over edges that already exist;
# analogy bridges (branched_from edges whose child is an analogy_bridge node)
# are excluded — those are internal transfer, not conversation.

_THREAD_CHILD_TYPES = frozenset({"user_message", "baddle_response", "wave_response"})


def _thread_edges(rt: "Runtime") -> list:
    """branched_from edges that form conversational threads — child is a chat
    node (excludes bridge / analogy edges). Returns [(parent, child), …]."""
    out: list = []
    for (p, c) in rt.graph.get_edges("branched_from"):
        cn = rt.graph.get_node(c)
        if cn is not None and cn.scope != "deleted" and cn.type in _THREAD_CHILD_TYPES:
            out.append((int(p), int(c)))
    return out


def _node_role(n) -> str:
    if n.type == "user_message":
        return "user"
    if n.type in ("baddle_response", "wave_response"):
        return "baddle"
    return "node"


def card_thread(rt: "Runtime", node_id: int, max_nodes: int = 60) -> Optional[dict]:
    """The conversational thread containing `node_id` — walk branched_from up to
    the root, then collect the root's descendant subtree (depth-ordered). The
    «отдельный чат» view + «↑ к родителю» navigation read this. Returns
    {root_id, focal_id, nodes:[{id, role, text, ts, depth, parent_id}]} or None.
    """
    if rt.graph.get_node(int(node_id)) is None:
        return None
    edges = _thread_edges(rt)
    parent_of = {c: p for (p, c) in edges}
    children_of: dict = {}
    for (p, c) in edges:
        children_of.setdefault(p, []).append(c)

    root = int(node_id)
    guard = 0
    while root in parent_of and guard < 1000:
        root = parent_of[root]
        guard += 1

    nodes: list = []
    depth = {root: 0}
    queue = [root]
    visited = {root}
    while queue and len(nodes) < max_nodes:
        nid = queue.pop(0)
        n = rt.graph.get_node(nid)
        if n is not None and n.scope != "deleted" and (n.text or "").strip():
            nodes.append({
                "id": int(nid), "role": _node_role(n),
                "text": (n.text or "").strip()[:400],
                "ts": n.created_at, "depth": depth.get(nid, 0),
                "parent_id": parent_of.get(nid),
            })
        for c in sorted(children_of.get(nid, [])):
            if c not in visited:
                visited.add(c)
                depth[c] = depth.get(nid, 0) + 1
                queue.append(c)
    return {"root_id": root, "focal_id": int(node_id), "nodes": nodes}


# ── Thread-scoped LLM context (Phase B) — lineage + auto-collapse ────────────
# A reply within a thread should see the THREAD's own lineage (root → … →
# parent), not the main-channel history. When the lineage outgrows the budget,
# older turns collapse into a recap — the convergence half of the cone cycle
# applied to a thread (accumulate divergence in the branch → collapse to a gist).

_THREAD_CTX_MAX_CHARS = 6000   # ~token proxy; over this → auto-collapse
_THREAD_KEEP_RECENT = 6        # last N turns always kept verbatim


def thread_lineage(rt: "Runtime", node_id: int) -> list:
    """Ordered node ids from the thread root down to `node_id` (the ancestor
    chain via branched_from). [node_id] when it has no parent."""
    if rt.graph.get_node(int(node_id)) is None:
        return []
    parent_of = {c: p for (p, c) in _thread_edges(rt)}
    chain = [int(node_id)]
    cur = int(node_id)
    guard = 0
    while cur in parent_of and guard < 1000:
        cur = parent_of[cur]
        chain.append(cur)
        guard += 1
    chain.reverse()
    return chain


def _summarize_turns(rt: "Runtime", turns: list) -> str:
    """Collapse older thread turns into a short recap. LLM when available
    (clean summary — state prefix suppressed), truncation fallback offline."""
    flat = "\n".join(
        f"{'Ты' if m.get('role') == 'user' else 'Я'}: {m.get('content', '')}"
        for m in turns
    )
    if rt._llm_active():
        try:
            s = rt.llm_gateway.chat(
                flat, rt.substrate, rt.loop.state,
                graph=None, text_encoder=None, rag_top_k=0, runtime=rt, lang="ru",
                system_prompt_base=(
                    "Сожми эту переписку в 2-3 предложения сути — нить и факты, "
                    "без воды."
                ),
                suppress_state_prefix=True,
            )
            if s and s.strip():
                return s.strip()
        except Exception:
            swallowed()
    return (" · ".join((m.get("content") or "")[:80] for m in turns))[:600]


def thread_history(
    rt: "Runtime", node_id: int,
    char_budget: int = _THREAD_CTX_MAX_CHARS,
    keep_recent: int = _THREAD_KEEP_RECENT,
) -> list:
    """OpenAI-style history for a reply within a thread — the lineage as turns
    (emission/baddle → assistant, user → user), auto-collapsed when over budget
    (older turns → one recap message + the recent turns verbatim). [] for a
    non-thread / missing node."""
    lineage = thread_lineage(rt, node_id)
    if not lineage:
        return []
    msgs: list = []
    for nid in lineage:
        n = rt.graph.get_node(nid)
        if n is None or n.scope == "deleted" or not (n.text or "").strip():
            continue
        role = "user" if n.type == "user_message" else "assistant"
        msgs.append({"role": role, "content": n.text.strip()})
    if not msgs:
        return []
    total = sum(len(m["content"]) for m in msgs)
    if total <= char_budget or len(msgs) <= keep_recent:
        return msgs
    older, recent = msgs[:-keep_recent], msgs[-keep_recent:]
    recap = _summarize_turns(rt, older)
    return [{"role": "user", "content": f"[Контекст этого треда, кратко: {recap}]"}] + recent
