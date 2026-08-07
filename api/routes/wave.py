"""wave routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("wave", __name__)

@bp.route("/api/wave-thoughts")
def api_wave_thoughts():
    """Recent autonomous-generated thoughts (scout/pump/consolidated) от graph."""
    rt = get_runtime()
    limit = int(request.args.get("limit", 30))
    thought_types = {"scout_seed", "pump_thought", "consolidated"}
    items = [
        {
            "id": n.id,
            "type": n.type,
            "text": n.text,
            "topic": n.topic,
            "extras": dict(n.extras),
            "ts": n.created_at,
        }
        for n in rt.graph.nodes
        if n.type in thought_types and n.scope != "deleted"
    ]
    items.sort(key=lambda m: m["id"], reverse=True)
    return jsonify({"thoughts": items[:limit]})


@bp.route("/api/trajectory")
def api_trajectory():
    limit = int(request.args.get("limit", 100))
    return jsonify({"trajectory": get_runtime().trajectory(limit=limit)})


@bp.route("/api/timeline")
def api_timeline():
    limit = int(request.args.get("limit", 50))
    return jsonify({"timeline": get_runtime().timeline(limit=limit)})


@bp.route("/api/chat-history")
def api_chat_history():
    """Recent chat messages из graph. Includes user_message + baddle_response
    (LLM path) + wave_response (wave-only path) — все три = canonical chat
    surface. Без wave_response чат-thread теряет реплики substrate'a в wave-
    only mode."""
    rt = get_runtime()
    limit = int(request.args.get("limit", 50))
    chat_types = {"user_message", "baddle_response", "wave_response"}
    msgs = [
        {
            "id": n.id,
            "role": "user" if n.type == "user_message" else "baddle",
            "text": n.text,
            "ts": n.created_at,
            "wave_only": n.type == "wave_response",
        }
        for n in rt.graph.nodes
        if n.type in chat_types and n.scope != "deleted"
    ]
    msgs.sort(key=lambda m: m["id"])
    return jsonify({"messages": msgs[-limit:]})


@bp.route("/api/card/branch", methods=["POST"])
def api_card_branch():
    """Card-as-branch-point — the user replies FROM a card (an emission or a
    prior turn). Threads the substrate's reply from that node and records a
    `branched_from` edge (clicking a resonant card + answering = a graph branch).

    Request: {node_id: int, text: str}
    Response: {ok, branch_node_id, response, response_id, state}
    """
    rt = get_runtime()
    d = request.get_json(silent=True) or {}
    text = (d.get("text") or "").strip()
    try:
        node_id = int(d.get("node_id", -1))
    except (TypeError, ValueError):
        node_id = -1
    if node_id < 0 or not text:
        return jsonify({"ok": False, "error": "missing node_id or text"}), 400
    # Optional thinking mode (horizon / tournament / dispute) — deep-dive branch.
    mode = (d.get("mode") or "").strip() or None
    if mode is not None:
        from process.modes import get_mode
        if get_mode(mode) is None:
            mode = None                          # unknown → plain chat branch
    from process.chat import branch_from_card
    try:
        result = branch_from_card(
            rt, node_id, text, prefer_chat=bool(d.get("prefer_chat", True)),
            mode=mode,
        )
    except RuntimeError as e:
        return jsonify({"ok": False, "error": str(e)}), 503
    if result is None:
        return jsonify({"ok": False, "error": "card node not found"}), 404
    try:
        rt.save()
    except Exception:
        swallowed()
    return jsonify({"ok": True, **result})


@bp.route("/api/card/resonance", methods=["POST"])
def api_card_resonance():
    """«Что срезонировало» — a card's resonant graph neighbourhood, for the
    «без reply → предложить продолжить» continuation. Phase-state resonance
    (semantic fallback). Each item is a node the user can branch FROM.

    Request: {node_id: int, top_k?: int}
    Response: {ok, node_id, items: [{node_id, text, type, similarity}]}
    """
    rt = get_runtime()
    d = request.get_json(silent=True) or {}
    try:
        node_id = int(d.get("node_id", -1))
    except (TypeError, ValueError):
        node_id = -1
    if node_id < 0:
        return jsonify({"ok": False, "error": "missing node_id"}), 400
    top_k = max(1, min(8, int(d.get("top_k", 5))))
    from process.chat import card_resonance
    items = card_resonance(rt, node_id, top_k=top_k)
    if items is None:
        return jsonify({"ok": False, "error": "card node not found"}), 404
    return jsonify({"ok": True, "node_id": node_id, "items": items})


@bp.route("/api/threads/edges", methods=["GET"])
def api_threads_edges():
    """Conversational branch edges (branched_from where the child is a chat
    node — excludes analogy bridges). The feed builds its 🧵 indicators from
    these: child-count per node + which nodes have a parent."""
    rt = get_runtime()
    from process.chat import _thread_edges
    return jsonify({"edges": _thread_edges(rt)})


@bp.route("/api/card/thread", methods=["POST"])
def api_card_thread():
    """The conversational thread containing a node — root + descendant subtree,
    depth-ordered. Powers the «отдельный чат» thread view + «↑ к родителю».

    Request: {node_id: int}
    Response: {ok, root_id, focal_id, nodes: [{id, role, text, ts, depth, parent_id}]}
    """
    rt = get_runtime()
    d = request.get_json(silent=True) or {}
    try:
        node_id = int(d.get("node_id", -1))
    except (TypeError, ValueError):
        node_id = -1
    if node_id < 0:
        return jsonify({"ok": False, "error": "missing node_id"}), 400
    from process.chat import card_thread
    t = card_thread(rt, node_id)
    if t is None:
        return jsonify({"ok": False, "error": "card node not found"}), 404
    return jsonify({"ok": True, **t})


@bp.route("/api/feedback", methods=["POST"])
def api_feedback():
    """Push manual sensor reading (для testing без real Polar).

    Body: {"source": str, "kind": str, "metrics": {sensor_name: value}}
    """
    from sensors.stream import SensorReading

    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    reading = SensorReading(
        ts=rt.loop.ts,
        source=str(data.get("source", "manual")),
        kind=str(data.get("kind", "checkin")),
        metrics={k: float(v) for k, v in (data.get("metrics") or {}).items()},
    )
    rt.sensor_stream.push(reading)
    return jsonify({"ok": True, "stream_size": len(rt.sensor_stream)})


