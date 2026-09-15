"""chat routes — разговор."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("chat", __name__)


@bp.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    session_id = (str(data.get("session_id") or "")).strip() or None
    prev_session_indices = data.get("prev_session_indices")
    if not isinstance(prev_session_indices, list):
        prev_session_indices = None
    rt = get_runtime()
    try:
        response, _rid, _lines = rt.chat(
            text, session_id=session_id, prev_session_indices=prev_session_indices)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    try:
        rt.save()
    except Exception:
        swallowed()
    result = {"response": response}
    if session_id:
        result["session_id"] = session_id
        result["session_indices"] = rt.session_indices(session_id)
    return jsonify(result)
