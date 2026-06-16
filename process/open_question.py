"""Open question — a GAP the substrate can't close on its own, held as an open loop
that SURFACES from the wave (not composed by the LLM).

#1 of the emergent-question cluster (planning/emergent-question.md). When the substrate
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

# A gap becomes a question only when the input STIRRED something (charged) AND the
# substrate found no resonant memory to resolve it — «непонятно И задело», not a
# trivial new fact. Charge separates «зачем ты записываешь?» from «сегодня вторник».
GAP_CHARGE_MIN = 0.2          # |re-evoked valence| below this = not charged → no question
QUESTION_COOLDOWN_S = 90.0    # don't pepper — a surfaced question every ~1.5 min at most
QUESTION_SURFACE_PROX = 0.45  # state-resonance bar for an open gap to «всплыть» now
MAX_ASKS = 3                  # after this many asks an unanswered gap is let go
ANSWER_RESONANCE_MIN = 0.40   # user reply this close (cosine) to the question's topic = answered


def note_gap(rt, text: str, valence=None, state_phases=None) -> int:
    """Store an unresolved gap as an `open_question` open loop. The text is what the
    substrate met and couldn't close (the user's utterance / action); the felt stamp
    lets it resurface by mood too. Returns the node id, or -1 on failure / empty text."""
    text = (text or "").strip()
    if not text:
        return -1
    extras = {
        "status": "open",
        "kind": "open_question",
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


def maybe_note_gap(rt, text: str, recall_lines) -> int:
    """Detect a question-worthy GAP in a chat turn and store it as an open loop.

    A gap = the substrate found NO resonant memory for this input (`recall_lines`
    empty — it can't resolve it from itself) AND the input STIRRED affect (re-evoked
    valence past GAP_CHARGE_MIN — it mattered). That's «непонятно и задело». A charged
    novelty with no answer becomes an open_question that can later surface and be asked.
    Returns the node id or -1. Best-effort — never breaks the chat turn."""
    try:
        text = (text or "").strip()
        if len(text) < 4:
            return -1
        if recall_lines:                       # had resonant recall → not an open gap
            return -1
        val = getattr(rt.loop, "_pending_felt_valence", None)
        if val is None or abs(float(val)) < GAP_CHARGE_MIN:
            return -1                          # not charged → a fact, not a question
        try:
            sp = [float(p) for p in rt._state_phase_signature()]
        except Exception:
            sp = None
        return note_gap(rt, text, valence=float(val), state_phases=sp)
    except Exception:
        return -1


def maybe_voice_question(rt, lang: str = "ru"):
    """Per-tick — when an open gap SURFACES (resonates with the current felt moment)
    and there's someone to ask, verbalize it as a question. The gap came from the WAVE
    (state-resonance picks WHICH one surfaces); the LLM only puts the surfaced gap into
    words, exactly as listen_reply verbalizes a resonance — it doesn't invent the
    question. Tracks it as a dialog-RPE prediction (#2). Best-effort, silent on failure."""
    import time as _t
    try:
        if _t.time() - float(getattr(rt, "_last_question_ts", 0.0)) < QUESTION_COOLDOWN_S:
            return None
        if not rt._user_present():             # no one to ask → hold the charge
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
        ex = getattr(best, "extras", {}) or {}
        asks = int(ex.get("ask_count", 0))
        if asks >= MAX_ASKS:
            close_question(rt, best.id, resolved=False)   # asked enough → «отпустил»
            return None
        if asks == 0:
            prompt = (
                f"Собеседник сказал/сделал вот это: «{best.text[:160]}». Тебя это зацепило, "
                "и ты не можешь понять это сам. Задай собеседнику ОДИН короткий живой вопрос "
                "ИМЕННО ПРО ЭТО — чтобы понять (например, зачем/почему). От первого лица, "
                "без кавычек и пояснений, только сам вопрос по этой теме."
            )
        else:
            # Re-ask — the gap is still open and surfaced again. Reformulate, don't repeat
            # (Igor: «переформулируешь, подходишь с другой стороны, gap остаётся»).
            prompt = (
                f"Ты уже спрашивал про это: «{best.text[:160]}», но так и не понял — и вопрос "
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
        rt._last_voiced_question = int(best.id)        # the next user turn may answer it (#2)
        ex["ask_count"] = asks + 1
        best.extras = ex
        # The voiced question IS a prediction — the user's next message is ground truth
        # (#2, reuses the dialog-RPE umbrella already tracking spontaneous/chat voice).
        try:
            rt._track_response_for_dialog_rpe(text, [])
        except Exception:
            pass
        try:
            rt._emit_event("question", {"text": text[:400], "node_id": int(best.id),
                                        "ask_count": ex["ask_count"]})
        except Exception:
            pass
        return text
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
        if float(u @ q) / denom >= ANSWER_RESONANCE_MIN:
            close_question(rt, qid, resolved=True)    # answered on-topic → discharge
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


def close_question(rt, qid: int, resolved: bool = True) -> None:
    """An answer arrived (or the substrate let it go) — DISCHARGE the loop with the
    terminal `LOOP_CLOSE_STRENGTH`, so its variance drops and the Zeigarnik tension
    releases (same mechanism a goal outcome uses). resolved=False = «отпустил» (dropped
    after too many asks / low assertiveness) — settles via the β side instead."""
    node = rt.graph.get_node(qid)
    if node is None:
        return
    ex = getattr(node, "extras", {}) or {}
    ex["status"] = "answered" if resolved else "dropped"
    try:
        from process.goals import LOOP_CLOSE_STRENGTH
        if resolved:
            node.alpha = float(node.alpha) + LOOP_CLOSE_STRENGTH
        else:
            node.beta = float(node.beta) + LOOP_CLOSE_STRENGTH
        node.confidence = round(node.alpha / (node.alpha + node.beta), 3)
    except Exception:
        pass
    node.extras = ex
