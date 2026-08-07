"""chat routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("chat", __name__)

@bp.route("/api/state")
def api_state():
    return jsonify(get_runtime().state_snapshot())


@bp.route("/api/tick", methods=["POST"])
def api_tick():
    data = request.get_json(silent=True) or {}
    n = max(1, min(500, int(data.get("n", 1))))
    rt = get_runtime()
    rt.tick(n)
    return jsonify(rt.state_snapshot())


@bp.route("/api/presence", methods=["POST"])
def api_presence():
    """Presence signal / UI toggle. JSON {state}:
      «here»  — the user is at the computer (bare POST default). After a real absence
                this arms a one-shot proactive greet — the substrate may speak FIRST.
      «away»  — nobody here: declare/simulate absence so neglect grows (lets the toggle
                test the greet without really leaving).
      «other» — someone's here, but NOT the user. The companion knows its own person —
                it registers the presence but doesn't greet and doesn't reset neglect.
    The client also posts «here» on visibilitychange→visible after an away-gap."""
    data = request.get_json(silent=True) or {}
    state = str(data.get("state") or "here").strip().lower()
    rt = get_runtime()
    if state == "away":
        rt.mark_user_away()
    elif state == "other":
        rt.mark_other_present()
    else:
        state = "here"
        rt.mark_user_arrived()
    return jsonify({"ok": True, "state": state})


# Chat → think escalation: deepen a novel query into a convergence run ONLY when
# the substrate has accumulated material to converge on (not a cold/near-empty
# store), and cap the iterations so one chat never monopolises the single LLM
# worker. Без этого холодный стор → каждый чат уходил в 30-итерационный think.
_CHAT_ESCALATE_MAX_ITER = 6
_CHAT_ESCALATE_MIN_NODES = 25


@bp.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    # Typing cadence (client-computed inter-keystroke stats) → identity channel.
    _cad = data.get("cadence")
    get_runtime()._pending_cadence = _cad if isinstance(_cad, dict) else None
    # Mark wall-clock user activity (Chunk 10c — welcome-back delta detector).
    # Snapshot BEFORE we update the marker so the LLM prompt sees the absence
    # gap; updated after prompt build via `rt._mark_user_activity()`.
    wave_only_kwarg = bool(data.get("wave_only", False))
    # Session threading — session_id groups chat turns; prev_session_indices
    # is the client-held resume handle (chat node ids от a prior session).
    session_id = (str(data.get("session_id") or "")).strip() or None
    prev_session_indices = data.get("prev_session_indices")
    if not isinstance(prev_session_indices, list):
        prev_session_indices = None
    rt = get_runtime()
    # Effective wave_only — kwarg OR server-side global flag
    effective_wave_only = wave_only_kwarg or bool(
        getattr(rt, "wave_only_global", False)
    )
    # Substrate-decided depth: if substrate (a) has bandwidth (FLOW
    # regime — не PROTECT/REST/CONFESS) AND (b) sees no familiar
    # context for this query (top graph similarity below the
    # curiosity threshold = «substrate doesn't have ready material»),
    # escalate к hybrid_think convergence. Otherwise single-shot.
    # No hardcoded trigger words — substrate's own resonance с the
    # topic decides depth. HALF_SATURATED novelty cutoff (1 − sim ≥ 0.6).
    convergence_meta: dict | None = None
    try:
        bandwidth_ok = (
            rt._current_sync_regime() == "FLOW"
            and not effective_wave_only
            and rt._llm_active()
            and not rt._llm_busy()
        )
        topic_novel = False
        if bandwidth_ok and rt.text_encoder is not None:
            from core.suppression_posterior import HALF_SATURATED
            emb = rt.text_encoder.encode(text)
            similar = rt.graph.retrieve_similar(emb, top_k=1, min_similarity=0.0)
            top_sim = float(similar[0][1]) if similar else 0.0
            novelty = 1.0 - top_sim
            _bc = getattr(rt.substrate, "belief_core", None)
            if _bc is not None:                                  # the wave knows this topic → not novel
                novelty = min(novelty, 1.0 - float(_bc.familiarity(emb)))
            topic_novel = novelty > HALF_SATURATED
        # Only deepen when there's actually material to converge on — a cold /
        # near-empty store does a fast single-shot chat instead of a slow think.
        store_has_material = len(rt.graph.nodes) >= _CHAT_ESCALATE_MIN_NODES
        # ...and the input's FORM must be learnable — key-mash noise reads as highly
        # novel (far from memory) but is unlearnable, so it must NOT pull S2 into a
        # deep-think (Kahneman: S1 rejects noise before System-2 spends on it; this is
        # what once let a random string breed 10 confabulated nodes). The substrate
        # still verbalizes via single-shot chat — it just doesn't deliberate on noise.
        form_ok = rt._form_learnability(text) >= 0.5
        # prefer_chat (the chat box always sends it) means «just talk» — the user
        # didn't ask to think; never surprise-run a convergence cycle then. Manual
        # modes / explicit /api/think bypass this (no prefer_chat). (Igor: «каждое
        # сообщение уходило в цикл мышления».)
        escalate = (
            bandwidth_ok and topic_novel and store_has_material and form_ok
            and not bool(data.get("prefer_chat", False))
        )
    except Exception:
        escalate = False

    try:
        if escalate:
            # Prompt inspector — a think run makes SEVERAL gateway calls; mark
            # where the funnel ring stood so the reply node maps to the WHOLE
            # chain («цепочка запросов» on the card).
            _p0 = len(rt.llm_gateway._prompt_ring)
            think = rt.think(text, max_iter=_CHAT_ESCALATE_MAX_ITER)
            response = think.get("final_text") or "...substrate сходится тих"
            state = rt.state_snapshot()
            response_id = think.get("final_node_id", -1) or -1
            resonance, resonance_items = [], []
            convergence_meta = {
                "iterations": think.get("iterations", 0),
                "stop_reason": think.get("stop_reason", ""),
                "avg_confidence": think.get("avg_confidence", 0.5),
            }
            _n_calls = len(rt.llm_gateway._prompt_ring) - _p0
            if _n_calls > 0:
                rt.llm_gateway.map_prompt_to_node(response_id, count=_n_calls)
        else:
            response, state, response_id, resonance, resonance_items = rt.chat(
                text, wave_only=wave_only_kwarg,
                session_id=session_id,
                prev_session_indices=prev_session_indices,
                prefer_chat=bool(data.get("prefer_chat", False)),
            )
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    # state→LLM «chat»-mode observations: surface what state WOULD have been injected, WITHOUT it
    # influencing the call (the «optics, not text» principle made visible — substrate.state_channels).
    # Appended to the reply text so it shows in plain chat; the reply NODE was already stored clean
    # inside execute, so storage stays untouched. (Igor 2026-06-18.)
    _obs = getattr(rt, "_state_channel_obs", None) or {}
    state_channels_obs = dict(_obs)
    if _obs:
        _lines = []
        if _obs.get("felt_cue"):
            _lines.append(str(_obs["felt_cue"]))
        if _obs.get("form_context"):
            _lines.append("форма · " + str(_obs["form_context"]).strip("[]"))
        if _obs.get("substrate_modulation"):
            _p = _obs["substrate_modulation"]
            _lines.append("оптика · " + ", ".join(
                f"{k}={_p[k]}" for k in ("temperature", "top_p", "top_k") if k in _p))
        if _lines:
            response = f"{response}\n\n⟦состояние · наблюдение (НЕ ушло в LLM)⟧\n" + "\n".join(_lines)
    # Intent router (Phase 3f) — classify + light side-effect
    # (task/observation → workspace draft, command → pick a tool). Runs
    # after a successful chat — a 503'd request stages nothing.
    intent_result = rt.route_chat_intent(text)
    # Persist after chat — user_message ingested к phase_memory (wave-only
    # mode) + baddle_response (LLM mode). Best-effort save so reload не
    # теряет recent dialog.
    try:
        rt.save()
    except Exception:
        swallowed()
    result = {
        "response": response,
        "state": state,
        "response_id": response_id,
        "wave_resonance": resonance,
        "wave_resonance_items": resonance_items,
        "wave_only": effective_wave_only,
        "state_channels_obs": state_channels_obs,
        # Intent prefilter result (Phase 3f) — intent + optional
        # staged_draft_id / picked_tool.
        **intent_result,
    }
    if convergence_meta is not None:
        result["convergence_meta"] = convergence_meta
    # Echo the session's accumulated turn ids so the client can persist
    # them and resume the thread later via prev_session_indices.
    if session_id:
        result["session_id"] = session_id
        result["session_indices"] = rt.session_indices(session_id)
    # Mark user activity AFTER chat builds — substrate's response includes
    # «absence delta» когда applicable (one-shot per gap).
    try:
        rt._mark_user_activity()
    except Exception:
        swallowed()
    return jsonify(result)


@bp.route("/api/chat/prompt/<int:node_id>")
def api_chat_prompt(node_id: int):
    """Prompt inspector — the FULL prompt(s) that produced a node: chat reply,
    scout seed, pump thought (the gateway funnel maps them all), and for a
    think-reply the whole chain of iteration prompts. Transient (last ~60
    nodes, not persisted) — older cards honestly report absence."""
    rt = get_runtime()
    prompts = rt.llm_gateway._prompt_by_node.get(int(node_id))
    if not prompts:
        return jsonify({"ok": False,
                        "error": "промпт не сохранён (старая карточка или рестарт)"}), 404
    return jsonify({"ok": True, "prompts": prompts})


