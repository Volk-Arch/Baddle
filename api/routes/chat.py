"""Chat routes — text -> Piper TTS WAV -> cochlea -> ZeroCore -> raw wave audio (no LLM)."""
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
        note, audio = rt.chat(text)
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    return jsonify({"response": note, "speech_mode": "wave", "audio": audio})


@bp.route("/api/chat-history")
def api_chat_history():
    rt = get_runtime()
    limit = int(request.args.get("limit", 50))
    turns = rt.turns[-limit:]
    msgs = [{"role": t["role"], "text": str(t["text"]), "ts": float(t["ts"]), "via": str(t["via"])} for t in turns]
    return jsonify({"messages": msgs})
