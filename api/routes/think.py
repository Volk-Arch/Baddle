"""think routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("think", __name__)

@bp.route("/api/scout", methods=["POST"])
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


@bp.route("/api/collapse", methods=["POST"])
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


@bp.route("/api/pump", methods=["POST"])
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


@bp.route("/api/think", methods=["POST"])
def api_think():
    """Cognitive Engine — run a query «пока не сойдётся». Body:
    {query, max_iter?, mode_id?, args?}. The per-iteration log streams
    live via /api/stream/events (`think_iteration` events); the converged
    thought — final_text, iterations, stop_reason, history, mode — is
    returned here.

    `mode_id` + `args` — V1-port mode dispatch (process/modes.py). When
    set, hybrid_think seeds the thought per the mode's `args_schema`
    (root + child nodes для AND/OR/XOR multi-input modes) and finalizes
    per the mode's strategy (compile / ordered / ranked / winner).

    When mode-driven, also creates user_message + baddle_response graph
    nodes so the chat-history surface picks up the exchange (parity с
    chat-routed mode firing in process/chat.py). UI form submissions
    flow through this path."""
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    mode_id = (data.get("mode_id") or "").strip() or None
    args = data.get("args") or {}
    if not query and not mode_id:
        return jsonify({"error": "empty query"}), 400
    max_iter = max(1, min(100, int(data.get("max_iter", 50))))
    rt = get_runtime()
    try:
        result = rt.think(query, max_iter=max_iter, mode_id=mode_id, args=args)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    # Persist as chat exchange (user_message + baddle_response) so that
    # UI-form-driven mode runs surface через chat-history. Build display
    # text от query / mode label + primary text + child list summary.
    if mode_id:
        try:
            from process.modes import get_mode
            mode = get_mode(mode_id)
            display = query
            if not display and mode is not None:
                primary = args.get(mode.primary_field) if isinstance(args, dict) else None
                list_items = args.get(mode.list_field) if (mode.list_field and isinstance(args, dict)) else None
                parts = [mode.label]
                if primary:
                    parts.append(str(primary))
                if list_items and isinstance(list_items, list):
                    parts.append("(" + ", ".join(str(x) for x in list_items[:5]) + ")")
                display = ": ".join(parts[:2]) + (" " + parts[2] if len(parts) > 2 else "")
            user_nid = rt.text_encoder.to_graph_node(
                rt.graph, display, node_type="user_message",
                topic=mode_id, confidence=1.0,
            )
            iters = result.get("iterations", 0)
            stop = result.get("stop_reason", "?")
            # Surface the FINAL node's confidence (winner's own conf для
            # tournament/race) — avg_confidence dilutes с neutral think
            # byproducts. Falls back к avg if final_confidence missing.
            conf = result.get("final_confidence", result.get("avg_confidence", 0.5))
            label = mode.label if mode is not None else mode_id
            response_text = (
                f"◊ {label} · {iters} iter · stop:{stop} · conf:{conf}\n\n"
                f"{result.get('final_text', '')}"
            )
            response_nid = rt.text_encoder.to_graph_node(
                rt.graph, response_text, node_type="baddle_response",
                topic=mode_id, confidence=float(conf or 0.5),
                extras={
                    "via": "api_think_mode",
                    "mode_id": mode_id,
                    "iterations": iters,
                    "stop_reason": stop,
                    "final_node_id": result.get("final_node_id"),
                },
            )
            try:
                rt.graph.add_edge(user_nid, response_nid, "followed_by")
            except Exception:
                swallowed()
            result["chat_user_node_id"] = user_nid
            result["chat_response_node_id"] = response_nid
        except Exception:
            swallowed()  # best-effort persistence — never break /api/think
    return jsonify(result)


@bp.route("/api/modes", methods=["GET"])
def api_modes():
    """List available thinking modes — id, label, args_schema, examples.
    UI uses this к render the mode selector + confirmation form."""
    from process.modes import list_modes
    return jsonify({"modes": list_modes()})


@bp.route("/api/intent", methods=["POST"])
def api_intent():
    """Classify chat input — return suggested mode + extracted args.

    Body: {text}. Returns {mode_id, label, args, args_schema} when a
    catalog mode matched; {mode_id: null} otherwise. UI uses this к
    pre-render a confirmation form before user fires `/api/think`."""
    from process.intent_router import pick_mode_with_args
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"mode_id": None})
    rt = get_runtime()
    proximities = rt._smoothed_named_state_proximities()
    tool, args = pick_mode_with_args(
        text, proximities=proximities, runtime=rt,
    )
    if tool is None or not tool.mode_id:
        return jsonify({"mode_id": None})
    from process.intent_router import missing_required_fields
    missing = missing_required_fields(tool, args)
    return jsonify({
        "mode_id": tool.mode_id,
        "label": tool.label,
        "intro": tool.intro,
        "args": args,
        "args_schema": [f.to_dict() for f in tool.args_schema],
        # Missing required fields — UI surfaces these so user fills them
        # via the form (substrate's «ask when uncertain» — refuses к fire
        # с insufficient input).
        "missing_required": missing,
    })


@bp.route("/api/idea", methods=["POST"])
def api_idea_cultivate():
    """Candidate J — drop a raw idea, develop it through hybrid_think, surface
    к workspace drafts. Body: {text, max_iter?}. The per-iteration log streams
    live via /api/stream/events (`think_iteration`); the cultivated thought —
    seed_id / draft_id / final_text / iterations — is returned here. Also
    emits a single `idea_cultivated` SSE event when done.
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty idea"}), 400
    max_iter = max(1, min(100, int(data.get("max_iter", 20))))
    rt = get_runtime()
    try:
        result = rt.cultivate_idea(text, max_iter=max_iter)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify(result)


@bp.route("/api/emissions", methods=["GET"])
def api_emissions():
    """§ Emission feed — substrate's outward voice (proactive surface).
    Composes antenna observations + spontaneous recall + scout/pump/REM/
    idea outputs + workspace drafts into one ranked list. Query params:

      - `since` — float epoch seconds; items returned have ts > since.
        Client's «last-seen» cursor (localStorage). Omit для full feed.
      - `limit` — max items (default 20, clamped к [1, 100]).
    """
    since_raw = request.args.get("since")
    try:
        since_ts = float(since_raw) if since_raw not in (None, "") else None
    except ValueError:
        since_ts = None
    try:
        limit = max(1, min(100, int(request.args.get("limit", 20))))
    except ValueError:
        limit = 20
    # Optional salience floor override — debug / «show everything» query.
    floor_raw = request.args.get("floor")
    try:
        salience_floor = float(floor_raw) if floor_raw not in (None, "") else None
    except ValueError:
        salience_floor = None
    rt = get_runtime()
    return jsonify({
        "emissions": rt.emissions(
            since_ts=since_ts, limit=limit, salience_floor=salience_floor,
        ),
        "now_ts": __import__("time").time(),
    })


@bp.route("/api/idea/pool", methods=["GET"])
def api_idea_pool():
    """Candidate J — list idea-pool seeds. Query param `pending=1` filters к
    seeds awaiting cultivation (e.g. for a future autonomous-loop picker)."""
    pending_only = request.args.get("pending") in ("1", "true", "yes")
    rt = get_runtime()
    return jsonify({"ideas": rt.idea_pool(pending_only=pending_only)})


@bp.route("/api/hrv-sim", methods=["POST"])
def api_hrv_sim():
    """Toggle HRV simulator + optionally drive a target rhythm (resonance test —
    «отклик к RR» without an H10). Body: {action: 'start'|'stop', breath_hz?,
    baseline_rr_ms?}. Setting breath_hz / baseline_rr_ms steers the synthetic RR
    so you can watch baddle's spectrum + resonance track the driver."""
    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    action = data.get("action", "")
    sim = rt.hrv_sim
    bhz = data.get("breath_hz")
    if bhz is not None:
        sim.breath_hz = max(0.05, min(0.5, float(bhz)))
    rr0 = data.get("baseline_rr_ms")
    if rr0 is not None:
        sim.baseline_rr_ms = max(300.0, min(1500.0, float(rr0)))
    if action == "start":
        sim.start(rt.loop.ts)
    elif action == "stop":
        sim.stop()
    return jsonify({
        "enabled": sim.enabled,
        "breath_hz": sim.breath_hz,
        "baseline_rr_ms": sim.baseline_rr_ms,
    })


