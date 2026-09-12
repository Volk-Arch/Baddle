"""config routes — рот (LLM) и имя субстрата."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("config", __name__)


def _openai_models(api_url: str, api_key: str = "") -> tuple[list[str], str | None]:
    """GET {api_url}/v1/models (OpenAI-совместимый). Возвращает (ids, error)."""
    import json as _json
    import urllib.error
    import urllib.request
    url = (api_url or "").rstrip("/")
    if not url:
        return [], "api_url required"
    if not url.endswith("/v1"):
        url = url + "/v1"
    url = url + "/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            d = _json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        return [], f"fetch failed: {e}"
    except Exception as e:
        return [], str(e)
    items = d.get("data") or d.get("models") or []
    ids = sorted(m.get("id") if isinstance(m, dict) else str(m) for m in items
                 if (isinstance(m, dict) and m.get("id")) or isinstance(m, str))
    return ids, None


@bp.route("/api/llm/models", methods=["POST"])
def api_llm_models():
    data = request.get_json(silent=True) or {}
    api_url = (data.get("api_url") or "").strip()
    api_key = (data.get("api_key") or "").strip()
    if not api_url:
        return jsonify({"ok": False, "error": "api_url required"}), 400
    models, err = _openai_models(api_url, api_key)
    if err:
        return jsonify({"ok": False, "error": err})
    return jsonify({"ok": True, "models": models})


@bp.route("/api/config", methods=["GET", "POST"])
def api_config():
    rt = get_runtime()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if "api_url" in data:
            rt.llm_gateway.config.api_url = str(data["api_url"])
        if "api_key" in data:
            rt.llm_gateway.config.api_key = str(data["api_key"])
        if data.get("model"):
            rt.llm_gateway.config.model = str(data["model"])
        if "max_tokens" in data:
            try:
                rt.llm_gateway.config.max_tokens = max(256, min(32000, int(data["max_tokens"])))
            except (TypeError, ValueError):
                swallowed()
        if "name" in data and str(data.get("name") or "").strip():
            rt.substrate.name = str(data["name"]).strip()[:40]
        if "self_concept" in data and str(data.get("self_concept") or "").strip():
            rt.substrate.self_concept = str(data["self_concept"]).strip()[:400]
        try:
            rt.persist_runtime_config()
        except Exception:
            swallowed()
    from process import piper_voice
    return jsonify({
        "api_url": rt.llm_gateway.config.api_url,
        "api_key_set": bool(rt.llm_gateway.config.api_key),
        "model": rt.llm_gateway.config.model,
        "max_tokens": int(rt.llm_gateway.config.max_tokens),
        "voice": piper_voice.voice_name() if piper_voice.available() else "",
        "name": str(rt.substrate.name),
        "self_concept": str(rt.substrate.self_concept),
    })
