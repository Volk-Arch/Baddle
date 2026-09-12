"""persist routes — сохранить, загрузить, очистить память, сброс."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .._core import get_runtime

bp = Blueprint("persist", __name__)


@bp.route("/api/persistence", methods=["GET"])
def api_persistence_status():
    return jsonify(get_runtime().persistence_status())


@bp.route("/api/save", methods=["POST"])
def api_save():
    data = request.get_json(silent=True) or {}
    result = get_runtime().save(path=data.get("path"))
    return jsonify(result), (200 if result.get("ok") else 500)


@bp.route("/api/load", methods=["POST"])
def api_load():
    data = request.get_json(silent=True) or {}
    result = get_runtime().load(path=data.get("path"))
    return jsonify(result), (200 if result.get("ok") else 404)


@bp.route("/api/memory/clear", methods=["POST"])
def api_memory_clear():
    """Только гиппокамп: связи и постериоры остаются, резонанс начинается с чистого листа."""
    rt = get_runtime()
    n_before = len(rt.substrate.phase_memory)
    rt.substrate.phase_memory.clear()
    return jsonify({"ok": True, "cleared": n_before})


@bp.route("/api/reset", methods=["POST"])
def api_reset():
    data = request.get_json(silent=True) or {}
    if not data.get("confirm"):
        return jsonify({"ok": False, "error": "missing confirm=true"}), 400
    return jsonify(get_runtime().reset())
