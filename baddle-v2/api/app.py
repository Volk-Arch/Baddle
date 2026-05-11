"""Flask app для baddle-v2 UI.

Routes:
- GET /              — UI page
- GET /api/state     — JSON snapshot
- POST /api/tick     — run N ticks
- POST /api/chat     — chat round (LLMGateway)
- POST /api/feedback — push manual sensor reading

Run: `python -m api.app` from baddle-v2/ directory.
"""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from .runtime import Runtime


app = Flask(__name__)
_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    return jsonify(get_runtime().state_snapshot())


@app.route("/api/tick", methods=["POST"])
def api_tick():
    data = request.get_json(silent=True) or {}
    n = max(1, min(500, int(data.get("n", 1))))
    rt = get_runtime()
    rt.tick(n)
    return jsonify(rt.state_snapshot())


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    rt = get_runtime()
    try:
        response, state, response_id = rt.chat(text)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({
        "response": response, "state": state, "response_id": response_id,
    })


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    """Get/set LLM config (api_url / api_key / model). Live runtime mutation."""
    rt = get_runtime()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if "api_url" in data:
            rt.llm_gateway.config.api_url = str(data["api_url"])
        if "api_key" in data:
            rt.llm_gateway.config.api_key = str(data["api_key"])
        if "model" in data:
            rt.llm_gateway.config.model = str(data["model"])
    return jsonify({
        "api_url": rt.llm_gateway.config.api_url,
        "api_key_set": bool(rt.llm_gateway.config.api_key),
        "model": rt.llm_gateway.config.model,
    })


@app.route("/api/scout", methods=["POST"])
def api_scout():
    """Trigger Scout — LLM generates adjacent thought, add к graph if novel."""
    rt = get_runtime()
    try:
        nid = rt.scout()
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    if nid is None:
        return jsonify({"ok": False, "reason": "no_novelty_or_no_candidates"})
    node = rt.graph.get_node(nid)
    return jsonify({
        "ok": True,
        "node_id": nid,
        "text": node.text if node else "",
        "novelty": (node.extras or {}).get("novelty"),
        "seed_node_id": (node.extras or {}).get("seed_node_id"),
    })


@app.route("/api/collapse", methods=["POST"])
def api_collapse():
    """Cluster similar nodes, LLM synthesize, archive originals."""
    data = request.get_json(silent=True) or {}
    threshold = float(data.get("threshold", 0.85))
    min_cluster_size = max(2, int(data.get("min_cluster_size", 2)))
    rt = get_runtime()
    try:
        new_ids = rt.collapse(threshold=threshold, min_cluster_size=min_cluster_size)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({
        "ok": True,
        "synthesized": new_ids,
        "texts": [rt.graph.get_node(nid).text for nid in new_ids if rt.graph.get_node(nid)],
    })


@app.route("/api/pump", methods=["POST"])
def api_pump():
    """Pump (iteratively elaborate) seed node. Body: {seed_node_id, depth}."""
    data = request.get_json(silent=True) or {}
    seed_id = data.get("seed_node_id")
    if seed_id is None:
        return jsonify({"error": "missing seed_node_id"}), 400
    depth = max(1, min(10, int(data.get("depth", 3))))
    rt = get_runtime()
    try:
        new_ids = rt.pump(int(seed_id), depth=depth)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({
        "ok": True,
        "new_node_ids": new_ids,
        "texts": [rt.graph.get_node(nid).text for nid in new_ids if rt.graph.get_node(nid)],
    })


@app.route("/api/hrv-sim", methods=["POST"])
def api_hrv_sim():
    """Toggle HRV simulator. Body: {action: 'start'|'stop'}."""
    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    action = data.get("action", "")
    if action == "start":
        rt.hrv_sim.start(rt.loop.ts)
    elif action == "stop":
        rt.hrv_sim.stop()
    return jsonify({"enabled": rt.hrv_sim.enabled})


@app.route("/api/wave-thoughts")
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


@app.route("/api/trajectory")
def api_trajectory():
    limit = int(request.args.get("limit", 100))
    return jsonify({"trajectory": get_runtime().trajectory(limit=limit)})


@app.route("/api/timeline")
def api_timeline():
    limit = int(request.args.get("limit", 50))
    return jsonify({"timeline": get_runtime().timeline(limit=limit)})


@app.route("/api/chat-history")
def api_chat_history():
    """Recent chat messages из graph (user_message + baddle_response)."""
    rt = get_runtime()
    limit = int(request.args.get("limit", 50))
    chat_types = {"user_message", "baddle_response"}
    msgs = [
        {
            "id": n.id,
            "role": "user" if n.type == "user_message" else "baddle",
            "text": n.text,
            "ts": n.created_at,
        }
        for n in rt.graph.nodes
        if n.type in chat_types and n.scope != "deleted"
    ]
    msgs.sort(key=lambda m: m["id"])
    return jsonify({"messages": msgs[-limit:]})


@app.route("/api/feedback", methods=["POST"])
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


@app.route("/api/imagine", methods=["POST"])
def api_imagine():
    """G6: sample N rollouts from current state. Body: {n_steps?, n_samples?, sigma?}."""
    data = request.get_json(silent=True) or {}
    n_steps = max(1, min(50, int(data.get("n_steps", 10))))
    n_samples = max(1, min(20, int(data.get("n_samples", 5))))
    sigma = max(0.0, min(1.0, float(data.get("sigma", 0.1))))
    rt = get_runtime()
    return jsonify(rt.imagine(
        n_steps=n_steps, n_samples=n_samples, sigma=sigma,
    ))


@app.route("/api/sync-error")
def api_sync_error():
    """Free energy F + recent PE trajectory + balance — substrate health metric."""
    return jsonify(get_runtime().sync_error())


@app.route("/api/chat/feedback", methods=["POST"])
def api_chat_feedback():
    """User feedback на baddle_response — updates node confidence + valence.

    Body: {"node_id": int, "rating": "positive"|"negative", "note": str?}
    """
    data = request.get_json(silent=True) or {}
    node_id = data.get("node_id")
    rating = data.get("rating", "positive")
    note = str(data.get("note", ""))
    if node_id is None:
        return jsonify({"error": "missing node_id"}), 400
    if rating not in ("positive", "negative"):
        return jsonify({"error": "rating must be 'positive' or 'negative'"}), 400
    rt = get_runtime()
    result = rt.submit_chat_feedback(int(node_id), rating, note)
    if not result.get("ok"):
        return jsonify({"error": result.get("error", "feedback failed")}), 400
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
