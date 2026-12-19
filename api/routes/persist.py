"""persist routes — сохранить, загрузить, очистить память."""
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
    return jsonify(result), (200 if result["ok"] else 500)


@bp.route("/api/load", methods=["POST"])
def api_load():
    data = request.get_json(silent=True) or {}
    result = get_runtime().load(path=data.get("path"))
    return jsonify(result), (200 if result["ok"] else 404)


@bp.route("/api/memory/clear", methods=["POST"])
def api_memory_clear():
    """Только адреса речевых эпизодов и очередь их закрепления; целые и синапсы среды остаются."""
    get_runtime().forget_episodes()
    return jsonify({"ok": True})
