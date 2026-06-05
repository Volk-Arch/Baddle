"""persist routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime

bp = Blueprint("persist", __name__)

@bp.route("/api/sync-error")
def api_sync_error():
    """Free energy F + recent PE trajectory + balance — substrate health metric."""
    return jsonify(get_runtime().sync_error())


# ── Persistence ──────────────────────────────────────────────────────────


@bp.route("/api/persistence", methods=["GET"])
def api_persistence_status():
    """Save/load status: path, exists, last save age, bytes."""
    return jsonify(get_runtime().persistence_status())


@bp.route("/api/save", methods=["POST"])
def api_save():
    """Atomic dump of substrate + graph + loop snapshot. Body {path?}."""
    data = request.get_json(silent=True) or {}
    path = data.get("path")
    result = get_runtime().save(path=path)
    return jsonify(result), (200 if result.get("ok") else 500)


@bp.route("/api/load", methods=["POST"])
def api_load():
    """Hydrate substrate + graph + loop от saved bundle. Body {path?}."""
    data = request.get_json(silent=True) or {}
    path = data.get("path")
    result = get_runtime().load(path=path)
    return jsonify(result), (200 if result.get("ok") else 404)


@bp.route("/api/wave-mode", methods=["GET", "POST"])
def api_wave_mode():
    """Toggle pure wave dialog mode. POST {enabled: bool} sets server-side
    flag. When True: chat skips LLM entirely (always wave_walk), background
    autonomic triggers (DMN scout, REM emotional, G4 probe) blocked via
    _llm_active() returning False. GET returns current state.
    """
    rt = get_runtime()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        rt.wave_only_global = bool(data.get("enabled", False))
    return jsonify({"enabled": bool(rt.wave_only_global)})


@bp.route("/api/memory/clear", methods=["POST"])
def api_memory_clear():
    """Wipe phase_memory only — substrate keeps couplings/posteriors learned,
    но starts fresh resonance-wise. Faster than full /api/reset когда user
    just хочет «послушать substrate с чистого листа».
    """
    rt = get_runtime()
    n_before = len(rt.substrate.phase_memory)
    rt.substrate.phase_memory.clear()
    rt._spontaneous_last_signature = None
    return jsonify({"ok": True, "cleared": n_before})


@bp.route("/api/reset", methods=["POST"])
def api_reset():
    """Blow away learned state — fresh substrate + empty graph + zero clock.

    File on disk untouched. Caller must confirm by sending {confirm: true}.
    """
    data = request.get_json(silent=True) or {}
    if not data.get("confirm"):
        return jsonify({"ok": False, "error": "missing confirm=true"}), 400
    return jsonify(get_runtime().reset())


@bp.route("/api/metrics")
def api_metrics():
    """Aggregate metrics for Metrics tab dashboard."""
    return jsonify(get_runtime().metrics())


@bp.route("/api/couplings")
def api_couplings():
    """W coupling matrix (14x14) + K phase matrix (3x3) — substrate state."""
    rt = get_runtime()
    return jsonify({
        "w": [[float(v) for v in row] for row in rt.substrate.couplings.w],
        "K": [[float(v) for v in row] for row in rt.substrate.phase_dynamics.K],
    })


@bp.route("/api/chat/feedback", methods=["POST"])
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


# ── Workspace — draft/confirm staging ────────────────────────────────────


@bp.route("/api/workspace/pending", methods=["GET"])
def api_workspace_pending():
    """Drafts awaiting user review — staged observations not yet committed
    к the active graph. UI surfaces these as Confirm/Discard cards."""
    from memory.workspace import pending_json
    return jsonify({"drafts": pending_json(get_runtime().graph)})


@bp.route("/api/workspace/stage", methods=["POST"])
def api_workspace_stage():
    """Stage a draft. Body: {content, kind?, reason?, parent_id?}.
    Returns {ok, draft_id}. Draft stays out of RAG until committed."""
    data = request.get_json(silent=True) or {}
    content = (data.get("content") or "").strip()
    if not content:
        return jsonify({"error": "content required"}), 400
    rt = get_runtime()
    parent_id = data.get("parent_id")
    draft_id = rt.stage_draft(
        content,
        kind=str(data.get("kind", "observation_suggestion")),
        reason=str(data.get("reason", "")),
        parent_id=int(parent_id) if parent_id is not None else None,
    )
    return jsonify({"ok": True, "draft_id": draft_id})


@bp.route("/api/workspace/commit", methods=["POST"])
def api_workspace_commit():
    """Commit a draft → active graph node. Body: {draft_id, edits?}.
    edits={"text": ...} rewrites the draft before commit."""
    data = request.get_json(silent=True) or {}
    draft_id = data.get("draft_id")
    if draft_id is None:
        return jsonify({"error": "draft_id required"}), 400
    rt = get_runtime()
    node_id = rt.commit_draft(int(draft_id), edits=data.get("edits"))
    if node_id is None:
        return jsonify({"ok": False, "error": "not a pending draft"}), 404
    try:
        rt.save()
    except Exception:
        pass
    return jsonify({"ok": True, "node_id": node_id})


@bp.route("/api/workspace/discard", methods=["POST"])
def api_workspace_discard():
    """Discard a draft (soft-delete). Body: {draft_id}."""
    data = request.get_json(silent=True) or {}
    draft_id = data.get("draft_id")
    if draft_id is None:
        return jsonify({"error": "draft_id required"}), 400
    rt = get_runtime()
    from memory.workspace import discard
    if not discard(rt.graph, int(draft_id)):
        return jsonify({"ok": False, "error": "not a pending draft"}), 404
    try:
        rt.save()
    except Exception:
        pass
    return jsonify({"ok": True})


# ── Goals (predictive primitives) ────────────────────────────────────────


