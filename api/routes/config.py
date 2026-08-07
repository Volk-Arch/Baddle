"""config routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request
from adapters.text import CHAR_ENCODER_LABEL, CharTextEncoder, APIEmbedder

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("config", __name__)

def _openai_models(api_url: str, api_key: str = "") -> tuple[list[str], str | None]:
    """GET {api_url}/v1/models (OpenAI-compatible). Returns (model_ids, error).

    Shared by /api/llm/models (chat) and /api/embedding/models (embedders).
    """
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
    ids = sorted(
        m.get("id") if isinstance(m, dict) else str(m)
        for m in items
        if (isinstance(m, dict) and m.get("id")) or isinstance(m, str)
    )
    return ids, None


@bp.route("/api/llm/models", methods=["POST"])
def api_llm_models():
    """Fetch available models от LLM server. Body: {api_url, api_key?}.

    Calls OpenAI-compatible GET /v1/models. Returns {ok, models: [...]} or
    {ok: False, error}. Lets settings UI populate dropdown without manual typing.
    """
    data = request.get_json(silent=True) or {}
    api_url = (data.get("api_url") or "").strip()
    api_key = (data.get("api_key") or "").strip()
    if not api_url:
        return jsonify({"ok": False, "error": "api_url required"}), 400
    models, err = _openai_models(api_url, api_key)
    if err:
        return jsonify({"ok": False, "error": err})
    return jsonify({"ok": True, "models": models})


# Suggested sentence-transformer embedding models. Не fetched live — HF Hub
# doesn't expose simple list endpoint. Keep curated.
EMBEDDING_PRESETS = [
    CHAR_ENCODER_LABEL,
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "paraphrase-multilingual-MiniLM-L12-v2",
    "paraphrase-multilingual-mpnet-base-v2",
    "intfloat/multilingual-e5-small",
    "intfloat/multilingual-e5-base",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-m3",
]


@bp.route("/api/embedding/models", methods=["GET"])
def api_embedding_models():
    """char + ST presets, plus any LIVE embedding models from the configured
    OpenAI-compatible server (LM Studio etc.), filtered to ids containing
    'embed'. Lets the user pick their OWN running embedder, not just MiniLM."""
    models = list(EMBEDDING_PRESETS)
    try:
        cfg = get_runtime().llm_gateway.config
        live, _err = _openai_models(cfg.api_url, cfg.api_key)
        for m in live:
            if "embed" in m.lower() and m not in models:
                models.append(m)
    except Exception:
        swallowed()
    return jsonify({"ok": True, "models": models})


@bp.route("/api/config", methods=["GET", "POST"])
def api_config():
    """Get/set LLM + embedding config. Live runtime mutation."""
    rt = get_runtime()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if "api_url" in data:
            rt.llm_gateway.config.api_url = str(data["api_url"])
        if "api_key" in data:
            rt.llm_gateway.config.api_key = str(data["api_key"])
        # Keep an active API embedder pointed at the same server as chat.
        if ("api_url" in data or "api_key" in data) and isinstance(
            rt.text_encoder, APIEmbedder
        ):
            rt.text_encoder.api_url = rt.llm_gateway.config.api_url.rstrip("/")
            rt.text_encoder.api_key = rt.llm_gateway.config.api_key
        if data.get("model"):   # non-empty only — empty must not wipe the model
            rt.llm_gateway.config.model = str(data["model"])
        if "max_tokens" in data:
            try:
                rt.llm_gateway.config.max_tokens = max(
                    256, min(32000, int(data["max_tokens"])))
            except (TypeError, ValueError):
                swallowed()
        if "embedding_model" in data:
            new_model = str(data["embedding_model"]).strip()
            if new_model and new_model != rt.text_encoder.model_name:
                if new_model == CHAR_ENCODER_LABEL:
                    rt.text_encoder = CharTextEncoder(rt.char_encoder)
                elif new_model in EMBEDDING_PRESETS:
                    from adapters.text import TextEncoder
                    rt.text_encoder = TextEncoder(model_name=new_model)
                else:
                    # Not char, not an ST preset → a live LM Studio embedding
                    # model id; use the API embedder on the chat gateway's server.
                    rt.text_encoder = APIEmbedder(
                        api_url=rt.llm_gateway.config.api_url,
                        model=new_model,
                        api_key=rt.llm_gateway.config.api_key,
                    )
        if "assertiveness" in data:
            try:
                a = max(0.0, min(1.0, float(data["assertiveness"])))
                rt.substrate.assertiveness = a
            except (TypeError, ValueError):
                swallowed()
        if "surface_state_to_llm" in data:
            try:
                rt.substrate.surface_state_to_llm = bool(
                    data["surface_state_to_llm"]
                )
            except (TypeError, ValueError):
                swallowed()
        if "state_channels" in data:
            try:
                from core.soul import _clean_state_channels
                rt.substrate.state_channels = _clean_state_channels(data["state_channels"])
            except Exception:
                swallowed()
        if "learning_mode" in data:
            rt.learning_mode = bool(data["learning_mode"])
        if "s2_teaches" in data:
            rt.s2_teaches = bool(data["s2_teaches"])
        if "chat_push_mode" in data:
            rt.chat_push_mode = bool(data["chat_push_mode"])
        if "use_ventral" in data:
            rt.use_ventral = bool(data["use_ventral"])
        # Identity — the companion is the user's, so the name is theirs to set. Empty
        # name → keep «baddle» (a substrate must answer to something).
        if "name" in data:
            _nm = str(data.get("name") or "").strip()
            if _nm:
                rt.substrate.name = _nm[:40]
        if "self_concept" in data:
            _sc = str(data.get("self_concept") or "").strip()
            if _sc:
                rt.substrate.self_concept = _sc[:400]
        if "associativity" in data:
            try:
                rt.associativity = max(0.0, min(1.0, float(data["associativity"])))
            except (TypeError, ValueError):
                swallowed()
        if "proactive_cadence" in data:
            try:
                rt.proactive_cadence = max(0.0, min(1.0, float(data["proactive_cadence"])))
            except (TypeError, ValueError):
                swallowed()
        if "voice" in data:
            _v = str(data.get("voice") or "").strip()
            if _v in ("ruslan", "irina", "formant"):
                rt.voice = _v
        if "speak_inner_voice" in data:
            rt.speak_inner_voice = bool(data["speak_inner_voice"])
        if "speak_thoughts" in data:
            rt.speak_thoughts = bool(data["speak_thoughts"])
        # Persist чтобы выбор пережил рестарт (env-var still overrides at boot).
        try:
            rt.persist_runtime_config()
        except Exception:
            swallowed()
    # Resolved voice verdict — the server owns the assertiveness ladder
    # (process/self_goals.voice_level); JS reads the verdict instead of
    # mirroring the numeric floor (it used to drift in two static files).
    from process.self_goals import VOICE_ARGUE, VOICE_SPEAK, voice_level
    _lvl = voice_level(float(getattr(rt.substrate, "assertiveness", 0.5)))
    try:
        from process import piper_voice
        _voices = ["formant"] + [v for v in piper_voice.VOICES if piper_voice.available(v)]
    except Exception:
        _voices = ["formant"]
    return jsonify({
        "api_url": rt.llm_gateway.config.api_url,
        "api_key_set": bool(rt.llm_gateway.config.api_key),
        "model": rt.llm_gateway.config.model,
        "max_tokens": int(rt.llm_gateway.config.max_tokens),
        "embedding_model": rt.text_encoder.model_name,
        "embedding_backend": (
            "char" if isinstance(rt.text_encoder, CharTextEncoder)
            else "api" if isinstance(rt.text_encoder, APIEmbedder)
            else "st"
        ),
        "assertiveness": float(getattr(rt.substrate, "assertiveness", 0.5)),
        "voice_speaks": _lvl in (VOICE_SPEAK, VOICE_ARGUE),
        "surface_state_to_llm": bool(getattr(
            rt.substrate, "surface_state_to_llm", False,
        )),
        "state_channels": dict(getattr(rt.substrate, "state_channels", {}) or {}),
        "learning_mode": bool(getattr(rt, "learning_mode", False)),
        "s2_teaches": bool(getattr(rt, "s2_teaches", False)),
        "chat_push_mode": bool(getattr(rt, "chat_push_mode", False)),
        "use_ventral": bool(getattr(rt, "use_ventral", False)),
        "associativity": float(getattr(rt, "associativity", 0.5)),
        "proactive_cadence": float(getattr(rt, "proactive_cadence", 0.5)),
        "voice": str(getattr(rt, "voice", "ruslan")),
        "voices_available": _voices,
        "speak_inner_voice": bool(getattr(rt, "speak_inner_voice", False)),
        "speak_thoughts": bool(getattr(rt, "speak_thoughts", False)),
        "name": str(getattr(rt.substrate, "name", "baddle")),
        "self_concept": str(getattr(rt.substrate, "self_concept", "")),
    })


@bp.route("/api/personas", methods=["GET"])
def api_personas():
    """Starter-persona catalogue — id + label + blurb. The cold-start posture picker
    (core/persona.py). A persona seeds a gentle chem-lean, NOT fabricated experience."""
    from core.persona import list_personas
    return jsonify({"personas": list_personas()})


@bp.route("/api/identity/imprint", methods=["POST"])
def api_imprint_identity():
    """Warm the current identity (name + self_concept) INTO the wave — the substrate FEELS
    its name as a charged felt-bound memory, not just a prompt string. Body: {repetitions?}.
    Best on a cold / freshly-named substrate. Returns {ok, laid, name}."""
    data = request.get_json(silent=True) or {}
    try:
        reps = max(1, min(20, int(data.get("repetitions", 6))))
    except (TypeError, ValueError):
        reps = 6
    rt = get_runtime()
    laid = rt.imprint_identity(repetitions=reps)
    try:
        rt.save()
    except Exception:
        swallowed()
    return jsonify({"ok": True, "laid": int(laid),
                    "name": str(getattr(rt.substrate, "name", "baddle"))})


@bp.route("/api/persona", methods=["POST"])
def api_seed_persona():
    """Seed a starter posture onto the current substrate. Body: {id}. Best on a COLD
    substrate (fresh install) — on a warm one it only nudges (lived banks dominate), so
    the response reports whether the substrate was cold (episodic memory empty)."""
    from core.persona import seed_persona
    data = request.get_json(silent=True) or {}
    persona_id = str(data.get("id", "")).strip()
    rt = get_runtime()
    was_cold = len(rt.substrate.phase_memory) == 0
    ok = seed_persona(rt.substrate, persona_id)
    if not ok:
        return jsonify({"ok": False, "error": f"unknown persona '{persona_id}'"}), 400
    try:
        rt.save()
    except Exception:
        swallowed()
    return jsonify({"ok": True, "persona": persona_id, "was_cold": was_cold})


