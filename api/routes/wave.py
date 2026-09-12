"""wave routes — траектория такта и лента разговора."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .._core import get_runtime

bp = Blueprint("wave", __name__)


@bp.route("/api/trajectory")
def api_trajectory():
    limit = int(request.args.get("limit", 100))
    return jsonify({"trajectory": get_runtime().trajectory(limit=limit)})


@bp.route("/api/chat-history")
def api_chat_history():
    rt = get_runtime()
    limit = int(request.args.get("limit", 50))
    turns = rt._chat_turns
    start = max(0, len(turns) - limit)
    msgs = [{"id": i, "role": "user" if t.get("role") == "user" else "baddle", "text": str(t.get("text", "")),
             "ts": float(t.get("ts", 0.0)), "via": str(t.get("via", ""))}
            for i, t in enumerate(turns[start:], start)]
    return jsonify({"messages": msgs})
