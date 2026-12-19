"""chat routes — разговор."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .._core import get_runtime

bp = Blueprint("chat", __name__)


@bp.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    rt = get_runtime()
    try:
        from speech.conversation import execute
        response, _lines, mode, audio = execute(rt, text)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({"response": response, "speech_mode": mode, "audio": audio, "use_text_labels": bool(rt.use_text_labels)})


@bp.route("/api/chat-history")
def api_chat_history():
    rt = get_runtime()
    limit = int(request.args.get("limit", 50))
    turns = rt.talk.turns
    start = max(0, len(turns) - limit)
    msgs = [{"role": t["role"], "text": str(t["text"]), "ts": float(t["ts"]), "via": str(t["via"])}
            for t in turns[start:]]
    return jsonify({"messages": msgs})
