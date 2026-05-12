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


@app.route("/api/llm/models", methods=["POST"])
def api_llm_models():
    """Fetch available models от LLM server. Body: {api_url, api_key?}.

    Calls OpenAI-compatible GET /v1/models. Returns {ok, models: [...]} or
    {ok: False, error}. Lets settings UI populate dropdown without manual typing.
    """
    import json as _json
    import urllib.error
    import urllib.request

    data = request.get_json(silent=True) or {}
    api_url = (data.get("api_url") or "").strip()
    api_key = (data.get("api_key") or "").strip()
    if not api_url:
        return jsonify({"ok": False, "error": "api_url required"}), 400
    url = api_url.rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    url = url + "/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            d = _json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        return jsonify({"ok": False, "error": f"fetch failed: {e}"})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})
    items = d.get("data") or d.get("models") or []
    model_ids = sorted(
        m.get("id") if isinstance(m, dict) else str(m)
        for m in items
        if (isinstance(m, dict) and m.get("id")) or isinstance(m, str)
    )
    return jsonify({"ok": True, "models": model_ids})


# Suggested sentence-transformer embedding models. Не fetched live — HF Hub
# doesn't expose simple list endpoint. Keep curated.
EMBEDDING_PRESETS = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "paraphrase-multilingual-MiniLM-L12-v2",
    "paraphrase-multilingual-mpnet-base-v2",
    "intfloat/multilingual-e5-small",
    "intfloat/multilingual-e5-base",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-m3",
]


@app.route("/api/embedding/models", methods=["GET"])
def api_embedding_models():
    """Curated sentence-transformer presets для embedding settings."""
    return jsonify({"ok": True, "models": EMBEDDING_PRESETS})


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    """Get/set LLM + embedding config. Live runtime mutation."""
    rt = get_runtime()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if "api_url" in data:
            rt.llm_gateway.config.api_url = str(data["api_url"])
        if "api_key" in data:
            rt.llm_gateway.config.api_key = str(data["api_key"])
        if "model" in data:
            rt.llm_gateway.config.model = str(data["model"])
        if "embedding_model" in data:
            new_model = str(data["embedding_model"]).strip()
            if new_model and new_model != rt.text_encoder.model_name:
                from adapters.text import TextEncoder
                rt.text_encoder = TextEncoder(model_name=new_model)
    return jsonify({
        "api_url": rt.llm_gateway.config.api_url,
        "api_key_set": bool(rt.llm_gateway.config.api_key),
        "model": rt.llm_gateway.config.model,
        "embedding_model": rt.text_encoder.model_name,
    })


@app.route("/api/scout", methods=["POST"])
def api_scout():
    """Trigger Scout convergence — V1 «до сходимости»: keeps generating
    adjacent thoughts until LLM saturates. Returns list of new nodes."""
    rt = get_runtime()
    try:
        new_ids = rt.scout()
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    nodes = [rt.graph.get_node(nid) for nid in new_ids]
    return jsonify({
        "ok": bool(new_ids),
        "new_ids": new_ids,
        "thoughts": [
            {
                "id": n.id,
                "text": n.text,
                "novelty": (n.extras or {}).get("novelty"),
            }
            for n in nodes if n is not None
        ],
        "reason": None if new_ids else "no_novelty_or_no_candidates",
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


@app.route("/api/book/feed", methods=["POST"])
def api_book_feed():
    """Ingest long-form text → substrate. Body: {text, source?, max_sentences?}.
    Returns {ok, count, source} с new graph node ids."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    source = str(data.get("source", "book"))
    max_sentences = max(1, min(2000, int(data.get("max_sentences", 500))))
    rt = get_runtime()
    new_ids = rt.ingest_book(text, source=source, max_sentences=max_sentences)
    return jsonify({
        "ok": True,
        "count": len(new_ids),
        "source": source,
        "first_id": new_ids[0] if new_ids else None,
        "last_id": new_ids[-1] if new_ids else None,
    })


@app.route("/api/wave/thinking")
def api_wave_thinking():
    """Continuous resonance: what wave engine «hears» в PhaseMemory + recent
    events + active interventions. V1 had a Wave Thoughts sub-tab с this."""
    top_k = max(1, min(20, int(request.args.get("top_k", 5))))
    return jsonify(get_runtime().wave_thinking(top_k=top_k))


@app.route("/api/wave/spontaneous")
def api_wave_spontaneous():
    """V1 spontaneous emission — z-score outlier memory recall.
    Returns {emission: {...}} или {emission: null} если no outlier."""
    return jsonify({"emission": get_runtime().spontaneous()})


@app.route("/api/memory/timeline")
def api_memory_timeline():
    """V1 dashboard memory timeline — chronological list of text-bound
    PhaseMemory entries. Params:
      limit (1..500, default 80) — max entries returned (newest first)
      kind — filter by snap.context.kind (word/sentence/...)
      source — filter by snap.context.source

    Returns {total, entries: [{ts, age, text, source, kind}, ...]}.
    """
    rt = get_runtime()
    limit = max(1, min(500, int(request.args.get("limit", 80))))
    kind_filter = request.args.get("kind", "").strip()
    source_filter = request.args.get("source", "").strip()

    now = rt.loop.ts
    snaps = list(rt.substrate.phase_memory._snapshots)
    text_bound = []
    for snap in snaps:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text:
            continue
        if kind_filter and str(ctx.get("kind", "")) != kind_filter:
            continue
        if source_filter and str(ctx.get("source", "")) != source_filter:
            continue
        text_bound.append({
            "ts": float(snap.ts),
            "age_seconds": float(max(0.0, now - snap.ts)),
            "text": str(text)[:200],
            "source": str(ctx.get("source", "")),
            "kind": str(ctx.get("kind", "")),
        })
    # Newest first
    text_bound.sort(key=lambda e: e["ts"], reverse=True)
    return jsonify({
        "total": len(text_bound),
        "entries": text_bound[:limit],
    })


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


@app.route("/api/metrics")
def api_metrics():
    """Aggregate metrics for Metrics tab dashboard."""
    return jsonify(get_runtime().metrics())


@app.route("/api/couplings")
def api_couplings():
    """W coupling matrix (14x14) + K phase matrix (3x3) — substrate state."""
    rt = get_runtime()
    return jsonify({
        "w": [[float(v) for v in row] for row in rt.substrate.couplings.w],
        "K": [[float(v) for v in row] for row in rt.substrate.phase_dynamics.K],
    })


@app.route("/api/briefings", methods=["GET"])
def api_briefings_list():
    """Recent briefings. Query: ?kind=morning|evening&limit=N."""
    rt = get_runtime()
    kind = request.args.get("kind")
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else 10
    return jsonify({
        "briefings": rt.list_briefings(limit=limit, kind=kind),
    })


@app.route("/api/briefings/<kind>", methods=["POST"])
def api_briefings_trigger(kind: str):
    """Manual trigger: kind ∈ {morning, evening}."""
    if kind not in ("morning", "evening"):
        return jsonify({"error": "kind must be 'morning' or 'evening'"}), 400
    rt = get_runtime()
    try:
        nid = rt.briefing(kind=kind)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    if nid is None:
        return jsonify({"ok": False, "reason": "llm_failed_or_empty"})
    node = rt.graph.get_node(nid)
    return jsonify({
        "ok": True,
        "briefing": {
            "id": nid,
            "kind": kind,
            "text": node.text if node else "",
            "created_at": node.created_at if node else "",
        },
    })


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


# ── Goals/Tasks/TaskTracker (P7) ────────────────────────────────────────


def _goal_to_dict(g) -> dict:
    return {
        "id": g.id, "text": g.text, "type": g.type,
        "confidence": g.confidence,
        "created_at": g.created_at,
        **g.extras,
    }


def _task_to_dict(t) -> dict:
    return {
        "id": t.id, "text": t.text, "type": t.type,
        "confidence": t.confidence,
        "created_at": t.created_at,
        **t.extras,
    }


def _activity_to_dict(a) -> dict:
    return {
        "id": a.id, "text": a.text, "type": a.type,
        "created_at": a.created_at,
        **a.extras,
    }


@app.route("/api/goals", methods=["GET"])
def api_goals_list():
    from process.goals import list_goals
    rt = get_runtime()
    status = request.args.get("status")
    category = request.args.get("category")
    kind = request.args.get("kind")
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else None
    goals = list_goals(
        rt.graph, status=status, category=category, kind=kind, limit=limit,
    )
    return jsonify({"goals": [_goal_to_dict(g) for g in goals]})


@app.route("/api/goals", methods=["POST"])
def api_goals_add():
    from process.goals import add_goal
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    try:
        gid = add_goal(
            rt.graph, text,
            kind=data.get("kind", "oneshot"),
            priority=float(data.get("priority", 0.5)),
            deadline=data.get("deadline"),
            category=data.get("category"),
            schedule=data.get("schedule"),
            polarity=data.get("polarity"),
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "goal_id": gid})


@app.route("/api/goals/stats", methods=["GET"])
def api_goals_stats():
    from process.goals import goal_stats
    return jsonify(goal_stats(get_runtime().graph))


@app.route("/api/goals/<int:goal_id>/complete", methods=["POST"])
def api_goals_complete(goal_id: int):
    from process.goals import complete_goal
    reason = str((request.get_json(silent=True) or {}).get("reason", ""))
    ok = complete_goal(get_runtime().graph, goal_id, reason=reason)
    return jsonify({"ok": ok})


@app.route("/api/goals/<int:goal_id>/abandon", methods=["POST"])
def api_goals_abandon(goal_id: int):
    from process.goals import abandon_goal
    reason = str((request.get_json(silent=True) or {}).get("reason", ""))
    ok = abandon_goal(get_runtime().graph, goal_id, reason=reason)
    return jsonify({"ok": ok})


@app.route("/api/goals/<int:goal_id>/instance", methods=["POST"])
def api_goals_instance(goal_id: int):
    from process.goals import record_instance
    note = str((request.get_json(silent=True) or {}).get("note", ""))
    ok = record_instance(get_runtime().graph, goal_id, note=note)
    return jsonify({"ok": ok})


@app.route("/api/goals/<int:goal_id>/violation", methods=["POST"])
def api_goals_violation(goal_id: int):
    from process.goals import record_violation
    note = str((request.get_json(silent=True) or {}).get("note", ""))
    ok = record_violation(get_runtime().graph, goal_id, note=note)
    return jsonify({"ok": ok})


@app.route("/api/goals/<int:goal_id>", methods=["PATCH"])
def api_goals_update(goal_id: int):
    from process.goals import update_goal
    data = request.get_json(silent=True) or {}
    allowed = {"text", "priority", "deadline", "category", "schedule"}
    fields = {k: v for k, v in data.items() if k in allowed}
    ok = update_goal(get_runtime().graph, goal_id, **fields)
    return jsonify({"ok": ok})


@app.route("/api/tasks", methods=["GET"])
def api_tasks_list():
    from process.tasks import get_parent_goal_ids, list_tasks
    rt = get_runtime()
    status = request.args.get("status")
    category = request.args.get("category")
    deadline_before = request.args.get("deadline_before")
    deadline_before = float(deadline_before) if deadline_before else None
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else None
    tasks = list_tasks(
        rt.graph, status=status, category=category,
        deadline_before=deadline_before, limit=limit,
    )
    out = []
    for t in tasks:
        d = _task_to_dict(t)
        d["parent_goal_ids"] = get_parent_goal_ids(rt.graph, t.id)
        out.append(d)
    return jsonify({"tasks": out})


@app.route("/api/tasks", methods=["POST"])
def api_tasks_add():
    from process.tasks import add_task
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    tid = add_task(
        rt.graph, text,
        category=data.get("category"),
        deadline=data.get("deadline"),
        parent_goal_ids=data.get("parent_goal_ids") or None,
    )
    return jsonify({"ok": True, "task_id": tid})


@app.route("/api/tasks/<int:task_id>/schedule", methods=["POST"])
def api_tasks_schedule(task_id: int):
    from process.tasks import schedule_task
    data = request.get_json(silent=True) or {}
    scheduled_for = data.get("scheduled_for")
    ok = schedule_task(
        get_runtime().graph, task_id,
        scheduled_for=float(scheduled_for) if scheduled_for else None,
    )
    return jsonify({"ok": ok})


@app.route("/api/tasks/<int:task_id>/complete", methods=["POST"])
def api_tasks_complete(task_id: int):
    rt = get_runtime()
    ok = rt.complete_task_with_substrate_hook(task_id)
    return jsonify({"ok": ok})


@app.route("/api/tasks/<int:task_id>/defer", methods=["POST"])
def api_tasks_defer(task_id: int):
    from process.tasks import defer_task
    data = request.get_json(silent=True) or {}
    new_deadline = data.get("new_deadline")
    ok = defer_task(
        get_runtime().graph, task_id,
        new_deadline=float(new_deadline) if new_deadline else None,
    )
    return jsonify({"ok": ok})


@app.route("/api/tasks/<int:task_id>/abandon", methods=["POST"])
def api_tasks_abandon(task_id: int):
    from process.tasks import abandon_task
    reason = str((request.get_json(silent=True) or {}).get("reason", ""))
    ok = abandon_task(get_runtime().graph, task_id, reason=reason)
    return jsonify({"ok": ok})


@app.route("/api/tasks/<int:task_id>/touch", methods=["POST"])
def api_tasks_touch(task_id: int):
    from process.tasks import touch_task
    return jsonify({"ok": touch_task(get_runtime().graph, task_id)})


@app.route("/api/tasks/<int:task_id>/parent-goals", methods=["POST"])
def api_tasks_set_parents(task_id: int):
    from process.tasks import set_parent_goals
    data = request.get_json(silent=True) or {}
    goal_ids = data.get("goal_ids") or []
    ok = set_parent_goals(get_runtime().graph, task_id, [int(g) for g in goal_ids])
    return jsonify({"ok": ok})


@app.route("/api/tasks/next", methods=["GET"])
def api_tasks_next():
    """Pick next task без starting session (preview / scheduling tool)."""
    from process.activity import pick_next_task
    rt = get_runtime()
    n = pick_next_task(rt.graph)
    if n is None:
        return jsonify({"next": None})
    return jsonify({"next": _task_to_dict(n)})


@app.route("/api/activity/current", methods=["GET"])
def api_activity_current():
    from process.activity import current_session
    n = current_session(get_runtime().graph)
    if n is None:
        return jsonify({"current": None})
    return jsonify({"current": _activity_to_dict(n)})


@app.route("/api/activity/start", methods=["POST"])
def api_activity_start():
    from process.activity import start_session
    data = request.get_json(silent=True) or {}
    task_id = data.get("task_id")
    if task_id is None:
        return jsonify({"error": "task_id required"}), 400
    aid = start_session(get_runtime().graph, int(task_id))
    if aid is None:
        return jsonify({"ok": False, "error": "task invalid or terminal"}), 400
    return jsonify({"ok": True, "activity_id": aid})


@app.route("/api/activity/<int:activity_id>/end", methods=["POST"])
def api_activity_end(activity_id: int):
    from process.activity import end_session
    reason = str((request.get_json(silent=True) or {}).get("reason", "paused"))
    ok = end_session(get_runtime().graph, activity_id, reason=reason)
    return jsonify({"ok": ok})


@app.route("/api/activity/<int:activity_id>/advance", methods=["POST"])
def api_activity_advance(activity_id: int):
    """TaskTracker «Next» button — end current + start next available."""
    from process.activity import advance_to_next
    next_aid = advance_to_next(get_runtime().graph, activity_id, end_reason="next")
    if next_aid is None:
        return jsonify({"ok": True, "next_activity_id": None,
                        "reason": "no_next_task"})
    return jsonify({"ok": True, "next_activity_id": next_aid})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
