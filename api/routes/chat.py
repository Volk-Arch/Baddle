"""chat routes — состояние, такт, присутствие, разговор."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("chat", __name__)


@bp.route("/api/state")
def api_state():
    return jsonify(get_runtime().state_snapshot())


@bp.route("/api/tick", methods=["POST"])
def api_tick():
    data = request.get_json(silent=True) or {}
    n = max(1, min(500, int(data.get("n", 1))))
    rt = get_runtime()
    rt.tick(n)
    return jsonify(rt.state_snapshot())


@bp.route("/api/presence", methods=["POST"])
def api_presence():
    """Собеседник у экрана — метка присутствия (готовность слуха, пауза автономных голосов)."""
    get_runtime()._mark_user_activity()
    return jsonify({"ok": True})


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
        response, state, response_id, resonance, resonance_items = rt.chat(
            text, session_id=session_id, prev_session_indices=prev_session_indices)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    try:
        rt.save()
    except Exception:
        swallowed()
    result = {"response": response, "state": state, "response_id": response_id,
              "wave_resonance": resonance, "wave_resonance_items": resonance_items}
    if session_id:
        result["session_id"] = session_id
        result["session_indices"] = rt.session_indices(session_id)
    rt._mark_user_activity()
    return jsonify(result)


@bp.route("/api/chat/prompt/<int:node_id>")
def api_chat_prompt(node_id: int):
    """Что ушло в рот за этой карточкой — полный промпт (последние ~60 узлов, не сохраняется)."""
    rt = get_runtime()
    prompts = rt.llm_gateway._prompt_by_node.get(int(node_id))
    if not prompts:
        return jsonify({"ok": False, "error": "промпт не сохранён (старая карточка или рестарт)"}), 404
    return jsonify({"ok": True, "prompts": prompts})
