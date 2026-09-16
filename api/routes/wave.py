"""wave routes — лента разговора."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .._core import get_runtime

bp = Blueprint("wave", __name__)


@bp.route("/api/chat-history")
def api_chat_history():
    rt = get_runtime()
    limit = int(request.args.get("limit", 50))
    turns = rt._chat_turns
    start = max(0, len(turns) - limit)
    msgs = [{"id": i, "role": "user" if t["role"] == "user" else "baddle", "text": str(t["text"]),
             "ts": float(t["ts"]), "via": str(t["via"])}
            for i, t in enumerate(turns[start:], start)]
    return jsonify({"messages": msgs})
