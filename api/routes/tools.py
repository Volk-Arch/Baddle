"""tools routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("tools", __name__)

@bp.route("/api/tools", methods=["GET"])
def api_tools_list():
    """Tool catalog (Phase 3f) — declarative tool descriptors."""
    from process.tools import list_tools
    return jsonify({"tools": list_tools()})


@bp.route("/api/tools/pick", methods=["POST"])
def api_tools_pick():
    """Probabilistic tool selection (keyword match + state-affinity).
    Body: {text}. Returns {picked} — the matched tool descriptor, or
    null когда neither keyword nor substrate state suggests one."""
    from process.tools import pick_tool
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    prox = rt._smoothed_named_state_proximities() if rt else None
    tool = pick_tool(text, proximities=prox)
    return jsonify({"picked": tool.to_dict() if tool else None})


@bp.route("/api/antenna", methods=["GET"])
def api_antenna():
    """Biological antenna — recent long-period observations (companion's
    outside view).

    Query params:
      - limit: int (default 20)

    Returns: {"items": [...], "buffer_size": N}.
    """
    rt = get_runtime()
    limit = int(request.args.get("limit", 20))
    return jsonify({
        "items": rt.long_period_observer.recent_observations(limit=limit),
        "buffer_size": rt.long_period_observer.buffer_size,
    })


@bp.route("/api/resonant", methods=["GET"])
def api_resonant():
    """Phase signature universal — cross-subsystem coherence query.

    Query params:
      - q: optional text — encoded → 8-d probe phases (default = current state)
      - top_k: int (default 10)
      - min_similarity: float (default 0.7)
      - sources: csv list (default = all registered: phase_memory + graph)

    Returns: {"items": [...]} с similarity / kind / text / source / payload.
    """
    rt = get_runtime()
    q = request.args.get("q", "").strip() or None
    top_k = int(request.args.get("top_k", 10))
    min_sim = float(request.args.get("min_similarity", 0.7))
    sources_param = request.args.get("sources", "").strip()
    sources = (
        [s.strip() for s in sources_param.split(",") if s.strip()]
        if sources_param else None
    )
    items = rt.find_resonant(
        query_text=q, top_k=top_k,
        sources=sources, min_similarity=min_sim,
    )
    return jsonify({"items": items, "sources": rt.wave_bridge.sources()})


@bp.route("/api/analogy", methods=["POST"])
def api_analogy():
    """Tuning fork — substrate explains a concept through the user's OWN
    well-known nodes (a structurally-isomorphic pattern of familiar
    oscillators that reproduces the target's phase portrait).

    Request: {target: str, top_k?: int, lang?: "ru"|"en"}
    Response: {ok, target, forks: [...], explanation?, reason}

    Degrades to forks-only when the LLM is offline, and to empty forks when
    the substrate doesn't yet hold enough of the user's world to bridge.
    """
    rt = get_runtime()
    d = request.get_json(force=True, silent=True) or {}
    target = (d.get("target") or "").strip()
    if not target:
        return jsonify({"ok": False, "error": "missing target"}), 400
    anchor = (d.get("anchor") or "").strip()  # manual domain; empty = auto
    rephrase = bool(d.get("rephrase", False))  # chat «объясни иначе» path
    top_k = max(1, min(8, int(d.get("top_k", 3))))
    lang = (d.get("lang") or "ru").strip()
    from process.analogy import explain_by_analogy
    result = explain_by_analogy(
        rt, target, anchor_text=anchor, top_k=top_k, lang=lang,
        rephrase=rephrase,
    )
    return jsonify({"ok": True, **result})


@bp.route("/api/debug/fire_wave_search", methods=["POST"])
def api_debug_fire_wave_search():
    """Diagnostic — synchronously invoke maybe_wave_search, return result.

    Useful для verifying gates pass + identifying silent exception в
    autonomic loop. Bypasses idle gate by faking user_activity_ts.
    """
    import time as _time
    from process.wave_search import maybe_wave_search
    rt = get_runtime()
    rt._last_user_activity_ts = _time.time() - 1000.0
    nodes_before = len(rt.graph.nodes)
    try:
        maybe_wave_search(rt)
        ok = True
        err = None
    except Exception as e:
        ok = False
        err = str(e)
    nodes_after = len(rt.graph.nodes)
    return jsonify({
        "ok": ok,
        "error": err,
        "nodes_before": nodes_before,
        "nodes_after": nodes_after,
        "new_nodes": nodes_after - nodes_before,
    })


@bp.route("/api/debug/fire_analogy_probe", methods=["POST"])
def api_debug_fire_analogy_probe():
    """Diagnostic — force-fire the analogy probe (bypasses cooldown / deficit
    gates) and report the deficit read + chosen tuning forks + posted text.
    Verifies the probe surfaces in the chat feed in the substrate's voice."""
    from process.analogy import detect_deficit, maybe_probe, tuning_fork_for_state
    rt = get_runtime()
    kind, level = detect_deficit(rt)
    forks = tuning_fork_for_state(rt, top_k=3)
    text = None
    try:
        text = maybe_probe(rt, force=True)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e),
                        "deficit": kind, "level": round(level, 3),
                        "forks": forks}), 500
    return jsonify({
        "ok": True,
        "fired": bool(text),
        "deficit": kind,
        "level": round(level, 3),
        "forks": forks,
        "text": text,
    })


@bp.route("/api/debug/fire_bridge", methods=["POST"])
def api_debug_fire_bridge():
    """Diagnostic — force-fire the internal analogy bridge. Optional `target`
    plants a recent autonomic thought so the bridge has something to ground.
    Confirms the analogy_bridge node + edges are created and that it stays
    internal (never a chat emission)."""
    from process.analogy import _recent_stuck_target, maybe_bridge
    rt = get_runtime()
    d = request.get_json(force=True, silent=True) or {}
    seed = (d.get("target") or "").strip()
    if seed:
        try:
            rt.text_encoder.to_graph_node(
                rt.graph, seed, node_type="scout_seed", topic="debug",
                confidence=0.5,
            )
        except Exception:
            swallowed()
    target_text, _tid = _recent_stuck_target(rt)
    try:
        nid = maybe_bridge(rt, force=True)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "target": target_text}), 500
    node = rt.graph.get_node(nid) if nid is not None else None
    edges_to_bridge = [
        e for e in rt.graph.get_edges("branched_from") if e[1] == nid
    ]
    return jsonify({
        "ok": True,
        "created": nid is not None,
        "node_id": nid,
        "target": target_text,
        "bridge_text": (node.text if node else None),
        "edges_to_bridge": edges_to_bridge,
    })


@bp.route("/api/debug/fire_capacity_forecast", methods=["POST"])
def api_debug_fire_capacity_forecast():
    """Diagnostic — run the capacity forecast over a (rising) contour history and
    report the early warning. Optional `cogload` = a list of samples; default is a
    synthetic rising series (current below threshold, heading over). Emits the
    `capacity_forecast` event so the observe-only surface can be checked."""
    from process.capacity_forecast import forecast_capacity
    rt = get_runtime()
    d = request.get_json(silent=True) or {}
    series = d.get("cogload") or [
        0.30, 0.33, 0.37, 0.41, 0.45, 0.49, 0.52, 0.55, 0.57, 0.58,
    ]
    history = [
        {"phys": 0.2, "affect": 0.2, "cogload": float(v)} for v in series
    ]
    warns = forecast_capacity(history)
    rt._capacity_forecast_latest = (warns[0] if warns else None)  # header reads this
    if warns:
        try:
            rt._emit_event("capacity_forecast", {
                **warns[0], "horizon": 30, "all": warns, "debug": True,
            })
        except Exception:
            swallowed()
    return jsonify({"ok": True, "fired": bool(warns), "warnings": warns})


@bp.route("/api/debug/last_llm_prompt", methods=["GET"])
def api_debug_last_llm_prompt():
    """Diagnostic — last LLM system prompt + RAG/wave-line counts.
    For verifying RAG injection efficacy during chat (Igor's audit:
    «substrate's reply не использует corpus»)."""
    rt = get_runtime()
    return jsonify({
        "system_prompt": getattr(rt, "_last_llm_system_prompt", None),
        "wave_lines_count": getattr(rt, "_last_llm_wave_lines_count", 0),
        "rag_lines_count": getattr(rt, "_last_llm_rag_lines_count", 0),
        "llm_params": getattr(rt, "_last_llm_params", None),
    })


@bp.route("/api/validate_resonance", methods=["GET"])
def api_validate_resonance():
    """Probe-set diagnostic — run canonical probes against substrate's
    accumulated memory, report per-probe hits + cross-probe stats.

    Quality eyeball check. Empty probes = substrate gap в that topic.
    Future char_encoder cutover gate will extend с ST-vs-char-encoder
    rank correlation.
    """
    from process.validate_resonance import probe_resonance
    rt = get_runtime()
    top_k = max(1, min(20, int(request.args.get("top_k", 5))))
    min_sim = float(request.args.get("min_similarity", 0.3))
    return jsonify(probe_resonance(rt, top_k=top_k, min_similarity=min_sim))


@bp.route("/api/resonant/time", methods=["GET"])
def api_resonant_time():
    """Time-keyed recall (Phase 3g) — graph nodes from a similar point in
    the circadian / weekly cycles («оценка динамики»).

    Query params:
      - day: int 0=Mon..6=Sun (optional)
      - hour: float 0..24 (optional)
      - both omitted → the current moment
      - top_k: int (default 10) · min_similarity: float (default 0.6)

    Returns {"items": [...]} ranked by weighted phase_proximity.
    """
    rt = get_runtime()
    day = request.args.get("day")
    hour = request.args.get("hour")
    week_secs = None
    if day is not None and hour is not None:
        try:
            week_secs = (int(day) % 7) * 86400.0 + float(hour) * 3600.0
        except (ValueError, TypeError):
            week_secs = None
    top_k = int(request.args.get("top_k", 10))
    min_sim = float(request.args.get("min_similarity", 0.6))
    items = rt.resonant_at_time(
        week_offset_seconds=week_secs, top_k=top_k, min_similarity=min_sim,
    )
    return jsonify({"items": items})
