"""wave routes — траектория такта и история разговора."""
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
    chat_types = {"user_message", "baddle_response"}
    msgs = [{"id": n.id, "role": "user" if n.type == "user_message" else "baddle", "text": n.text,
             "ts": n.created_at, "via": str((n.extras or {}).get("via", ""))}
            for n in rt.graph.nodes if n.type in chat_types and n.scope != "deleted"]
    msgs.sort(key=lambda m: m["id"])
    return jsonify({"messages": msgs[-limit:]})
