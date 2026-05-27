"""Flask app для V2 UI.

Routes:
- GET /              — UI page
- GET /api/state     — JSON snapshot
- POST /api/tick     — run N ticks
- POST /api/chat     — chat round (LLMGateway)
- POST /api/feedback — push manual sensor reading

Run: `python run.py` from repo root.
"""

from __future__ import annotations

from flask import Flask, Response, jsonify, render_template, request
from flask_sock import Sock

from .runtime import Runtime
from adapters.text import CHAR_ENCODER_LABEL, CharTextEncoder, APIEmbedder


app = Flask(__name__)
sock = Sock(app)
_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        # auto_load=True so friend-opens-2nd-time hydrates от data/baddle.json
        # if it exists. Missing file → fresh substrate, never raises.
        # Env var override: BADDLE_AUTO_LOAD=0 disables (conftest sets для test
        # isolation чтобы accumulated persistence file не leaked в pytest).
        import os
        auto_load = os.environ.get("BADDLE_AUTO_LOAD", "1") != "0"
        _runtime = Runtime(auto_load=auto_load)
    return _runtime


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/api/state")
def api_state():
    return jsonify(get_runtime().state_snapshot())


@app.route("/api/tick", methods=["POST"])
def api_tick():
    data = request.get_json(silent=True) or {}
    n = max(1, min(500, int(data.get("n", 1))))
    rt = get_runtime()
    rt.tick(n)
    return jsonify(rt.state_snapshot())


# Chat → think escalation: deepen a novel query into a convergence run ONLY when
# the substrate has accumulated material to converge on (not a cold/near-empty
# store), and cap the iterations so one chat never monopolises the single LLM
# worker. Без этого холодный стор → каждый чат уходил в 30-итерационный think.
_CHAT_ESCALATE_MAX_ITER = 6
_CHAT_ESCALATE_MIN_NODES = 25


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    # Typing cadence (client-computed inter-keystroke stats) → identity channel.
    _cad = data.get("cadence")
    get_runtime()._pending_cadence = _cad if isinstance(_cad, dict) else None
    # Mark wall-clock user activity (Chunk 10c — welcome-back delta detector).
    # Snapshot BEFORE we update the marker so the LLM prompt sees the absence
    # gap; updated after prompt build via `rt._mark_user_activity()`.
    wave_only_kwarg = bool(data.get("wave_only", False))
    # Session threading — session_id groups chat turns; prev_session_indices
    # is the client-held resume handle (chat node ids от a prior session).
    session_id = (str(data.get("session_id") or "")).strip() or None
    prev_session_indices = data.get("prev_session_indices")
    if not isinstance(prev_session_indices, list):
        prev_session_indices = None
    rt = get_runtime()
    # Effective wave_only — kwarg OR server-side global flag
    effective_wave_only = wave_only_kwarg or bool(
        getattr(rt, "wave_only_global", False)
    )
    # Substrate-decided depth: if substrate (a) has bandwidth (FLOW
    # regime — не PROTECT/REST/CONFESS) AND (b) sees no familiar
    # context for this query (top graph similarity below the
    # curiosity threshold = «substrate doesn't have ready material»),
    # escalate к hybrid_think convergence. Otherwise single-shot.
    # No hardcoded trigger words — substrate's own resonance с the
    # topic decides depth (per «1 точка входа» principle). Thresholds
    # come от existing Runtime.curiosity_threshold; nothing new.
    convergence_meta: dict | None = None
    try:
        bandwidth_ok = (
            getattr(rt, "_last_sync_regime", "FLOW") == "FLOW"
            and not effective_wave_only
            and rt._llm_active()
            and not rt.cognition_load.should_defer_llm(
                rt.loop.ts, energy=rt.substrate.energy,
            )
        )
        topic_novel = False
        if bandwidth_ok and rt.text_encoder is not None:
            emb = rt.text_encoder.encode(text)
            similar = rt.graph.retrieve_similar(emb, top_k=1, min_similarity=0.0)
            top_sim = float(similar[0][1]) if similar else 0.0
            topic_novel = (1.0 - top_sim) > getattr(rt, "curiosity_threshold", 0.6)
        # Only deepen when there's actually material to converge on — a cold /
        # near-empty store does a fast single-shot chat instead of a slow think.
        store_has_material = len(rt.graph.nodes) >= _CHAT_ESCALATE_MIN_NODES
        escalate = bandwidth_ok and topic_novel and store_has_material
    except Exception:
        escalate = False

    try:
        if escalate:
            think = rt.think(text, max_iter=_CHAT_ESCALATE_MAX_ITER)
            response = think.get("final_text") or "...substrate сходится тих"
            state = rt.state_snapshot()
            response_id = think.get("final_node_id", -1) or -1
            resonance, resonance_items = [], []
            convergence_meta = {
                "iterations": think.get("iterations", 0),
                "stop_reason": think.get("stop_reason", ""),
                "avg_confidence": think.get("avg_confidence", 0.5),
            }
        else:
            response, state, response_id, resonance, resonance_items = rt.chat(
                text, wave_only=wave_only_kwarg,
                session_id=session_id,
                prev_session_indices=prev_session_indices,
                prefer_chat=bool(data.get("prefer_chat", False)),
            )
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    # Intent router (Phase 3f) — classify + light side-effect
    # (task/observation → workspace draft, command → pick a tool). Runs
    # after a successful chat — a 503'd request stages nothing.
    intent_result = rt.route_chat_intent(text)
    # Persist after chat — user_message ingested к phase_memory (wave-only
    # mode) + baddle_response (LLM mode). Best-effort save so reload не
    # теряет recent dialog.
    try:
        rt.save()
    except Exception:
        pass
    result = {
        "response": response,
        "state": state,
        "response_id": response_id,
        "wave_resonance": resonance,
        "wave_resonance_items": resonance_items,
        "wave_only": effective_wave_only,
        # Intent prefilter result (Phase 3f) — intent + optional
        # staged_draft_id / picked_tool.
        **intent_result,
    }
    if convergence_meta is not None:
        result["convergence_meta"] = convergence_meta
    # Echo the session's accumulated turn ids so the client can persist
    # them and resume the thread later via prev_session_indices.
    if session_id:
        result["session_id"] = session_id
        result["session_indices"] = rt.session_indices(session_id)
    # Mark user activity AFTER chat builds — substrate's response includes
    # «absence delta» когда applicable (one-shot per gap).
    try:
        rt._mark_user_activity()
    except Exception:
        pass
    return jsonify(result)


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


@app.route("/api/llm/models", methods=["POST"])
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


@app.route("/api/embedding/models", methods=["GET"])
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
        pass
    return jsonify({"ok": True, "models": models})


@app.route("/api/config", methods=["GET", "POST"])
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
        if "model" in data:
            rt.llm_gateway.config.model = str(data["model"])
        if "max_tokens" in data:
            try:
                rt.llm_gateway.config.max_tokens = max(
                    256, min(32000, int(data["max_tokens"])))
            except (TypeError, ValueError):
                pass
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
                pass
        # Persist чтобы выбор пережил рестарт (env-var still overrides at boot).
        try:
            rt.persist_runtime_config()
        except Exception:
            pass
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
    })


@app.route("/api/scout", methods=["POST"])
def api_scout():
    """Trigger Scout convergence — V1 «до сходимости»: keeps generating
    adjacent thoughts until LLM saturates. Returns list of new nodes."""
    rt = get_runtime()
    try:
        new_ids = rt.scout()
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    nodes = [rt.graph.get_node(nid) for nid in new_ids]
    return jsonify({
        "ok": bool(new_ids),
        "new_ids": new_ids,
        "thoughts": [
            {
                "id": n.id,
                "text": n.text,
                "novelty": (n.extras or {}).get("novelty"),
            }
            for n in nodes if n is not None
        ],
        "reason": None if new_ids else "no_novelty_or_no_candidates",
    })


@app.route("/api/collapse", methods=["POST"])
def api_collapse():
    """Cluster similar nodes, LLM synthesize, archive originals."""
    data = request.get_json(silent=True) or {}
    threshold = float(data.get("threshold", 0.85))
    min_cluster_size = max(2, int(data.get("min_cluster_size", 2)))
    rt = get_runtime()
    try:
        new_ids = rt.collapse(threshold=threshold, min_cluster_size=min_cluster_size)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({
        "ok": True,
        "synthesized": new_ids,
        "texts": [rt.graph.get_node(nid).text for nid in new_ids if rt.graph.get_node(nid)],
    })


@app.route("/api/pump", methods=["POST"])
def api_pump():
    """Pump (iteratively elaborate) seed node. Body: {seed_node_id, depth}."""
    data = request.get_json(silent=True) or {}
    seed_id = data.get("seed_node_id")
    if seed_id is None:
        return jsonify({"error": "missing seed_node_id"}), 400
    depth = max(1, min(10, int(data.get("depth", 3))))
    rt = get_runtime()
    try:
        new_ids = rt.pump(int(seed_id), depth=depth)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({
        "ok": True,
        "new_node_ids": new_ids,
        "texts": [rt.graph.get_node(nid).text for nid in new_ids if rt.graph.get_node(nid)],
    })


@app.route("/api/think", methods=["POST"])
def api_think():
    """Cognitive Engine — run a query «пока не сойдётся». Body:
    {query, max_iter?, mode_id?, args?}. The per-iteration log streams
    live via /api/stream/events (`think_iteration` events); the converged
    thought — final_text, iterations, stop_reason, history, mode — is
    returned here.

    `mode_id` + `args` — V1-port mode dispatch (process/modes.py). When
    set, hybrid_think seeds the thought per the mode's `args_schema`
    (root + child nodes для AND/OR/XOR multi-input modes) and finalizes
    per the mode's strategy (compile / ordered / ranked / winner).

    When mode-driven, also creates user_message + baddle_response graph
    nodes so the chat-history surface picks up the exchange (parity с
    chat-routed mode firing in process/chat.py). UI form submissions
    flow through this path."""
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    mode_id = (data.get("mode_id") or "").strip() or None
    args = data.get("args") or {}
    if not query and not mode_id:
        return jsonify({"error": "empty query"}), 400
    max_iter = max(1, min(100, int(data.get("max_iter", 50))))
    rt = get_runtime()
    try:
        result = rt.think(query, max_iter=max_iter, mode_id=mode_id, args=args)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    # Persist as chat exchange (user_message + baddle_response) so that
    # UI-form-driven mode runs surface через chat-history. Build display
    # text от query / mode label + primary text + child list summary.
    if mode_id:
        try:
            from process.modes import get_mode
            mode = get_mode(mode_id)
            display = query
            if not display and mode is not None:
                primary = args.get(mode.primary_field) if isinstance(args, dict) else None
                list_items = args.get(mode.list_field) if (mode.list_field and isinstance(args, dict)) else None
                parts = [mode.label]
                if primary:
                    parts.append(str(primary))
                if list_items and isinstance(list_items, list):
                    parts.append("(" + ", ".join(str(x) for x in list_items[:5]) + ")")
                display = ": ".join(parts[:2]) + (" " + parts[2] if len(parts) > 2 else "")
            user_nid = rt.text_encoder.to_graph_node(
                rt.graph, display, node_type="user_message",
                topic=mode_id, confidence=1.0,
            )
            iters = result.get("iterations", 0)
            stop = result.get("stop_reason", "?")
            # Surface the FINAL node's confidence (winner's own conf для
            # tournament/race) — avg_confidence dilutes с neutral think
            # byproducts. Falls back к avg if final_confidence missing.
            conf = result.get("final_confidence", result.get("avg_confidence", 0.5))
            label = mode.label if mode is not None else mode_id
            response_text = (
                f"◊ {label} · {iters} iter · stop:{stop} · conf:{conf}\n\n"
                f"{result.get('final_text', '')}"
            )
            response_nid = rt.text_encoder.to_graph_node(
                rt.graph, response_text, node_type="baddle_response",
                topic=mode_id, confidence=float(conf or 0.5),
                extras={
                    "via": "api_think_mode",
                    "mode_id": mode_id,
                    "iterations": iters,
                    "stop_reason": stop,
                    "final_node_id": result.get("final_node_id"),
                },
            )
            try:
                rt.graph.add_edge(user_nid, response_nid, "followed_by")
            except Exception:
                pass
            result["chat_user_node_id"] = user_nid
            result["chat_response_node_id"] = response_nid
        except Exception:
            pass  # best-effort persistence — never break /api/think
    return jsonify(result)


@app.route("/api/modes", methods=["GET"])
def api_modes():
    """List available thinking modes — id, label, args_schema, examples.
    UI uses this к render the mode selector + confirmation form."""
    from process.modes import list_modes
    return jsonify({"modes": list_modes()})


@app.route("/api/intent", methods=["POST"])
def api_intent():
    """Classify chat input — return suggested mode + extracted args.

    Body: {text}. Returns {mode_id, label, args, args_schema} when a
    catalog mode matched; {mode_id: null} otherwise. UI uses this к
    pre-render a confirmation form before user fires `/api/think`."""
    from process.intent_router import pick_mode_with_args
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"mode_id": None})
    rt = get_runtime()
    loop_activations = getattr(rt, "_last_loop_activations", None)
    tool, args = pick_mode_with_args(
        text, loop_activations=loop_activations, runtime=rt,
    )
    if tool is None or not tool.mode_id:
        return jsonify({"mode_id": None})
    from process.intent_router import missing_required_fields
    missing = missing_required_fields(tool, args)
    return jsonify({
        "mode_id": tool.mode_id,
        "label": tool.label,
        "intro": tool.intro,
        "args": args,
        "args_schema": [f.to_dict() for f in tool.args_schema],
        # Missing required fields — UI surfaces these so user fills them
        # via the form (substrate's «ask when uncertain» — refuses к fire
        # с insufficient input).
        "missing_required": missing,
    })


@app.route("/api/idea", methods=["POST"])
def api_idea_cultivate():
    """Candidate J — drop a raw idea, develop it through hybrid_think, surface
    к workspace drafts. Body: {text, max_iter?}. The per-iteration log streams
    live via /api/stream/events (`think_iteration`); the cultivated thought —
    seed_id / draft_id / final_text / iterations — is returned here. Also
    emits a single `idea_cultivated` SSE event when done.
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty idea"}), 400
    max_iter = max(1, min(100, int(data.get("max_iter", 20))))
    rt = get_runtime()
    try:
        result = rt.cultivate_idea(text, max_iter=max_iter)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify(result)


@app.route("/api/emissions", methods=["GET"])
def api_emissions():
    """§ Emission feed — substrate's outward voice (proactive surface).
    Composes antenna observations + spontaneous recall + scout/pump/REM/
    idea outputs + workspace drafts into one ranked list. Query params:

      - `since` — float epoch seconds; items returned have ts > since.
        Client's «last-seen» cursor (localStorage). Omit для full feed.
      - `limit` — max items (default 20, clamped к [1, 100]).
    """
    since_raw = request.args.get("since")
    try:
        since_ts = float(since_raw) if since_raw not in (None, "") else None
    except ValueError:
        since_ts = None
    try:
        limit = max(1, min(100, int(request.args.get("limit", 20))))
    except ValueError:
        limit = 20
    # Optional salience floor override — debug / «show everything» query.
    floor_raw = request.args.get("floor")
    try:
        salience_floor = float(floor_raw) if floor_raw not in (None, "") else None
    except ValueError:
        salience_floor = None
    rt = get_runtime()
    return jsonify({
        "emissions": rt.emissions(
            since_ts=since_ts, limit=limit, salience_floor=salience_floor,
        ),
        "now_ts": __import__("time").time(),
    })


@app.route("/api/idea/pool", methods=["GET"])
def api_idea_pool():
    """Candidate J — list idea-pool seeds. Query param `pending=1` filters к
    seeds awaiting cultivation (e.g. for a future autonomous-loop picker)."""
    pending_only = request.args.get("pending") in ("1", "true", "yes")
    rt = get_runtime()
    return jsonify({"ideas": rt.idea_pool(pending_only=pending_only)})


@app.route("/api/hrv-sim", methods=["POST"])
def api_hrv_sim():
    """Toggle HRV simulator + optionally drive a target rhythm (resonance test —
    «отклик к RR» without an H10). Body: {action: 'start'|'stop', breath_hz?,
    baseline_rr_ms?}. Setting breath_hz / baseline_rr_ms steers the synthetic RR
    so you can watch baddle's spectrum + resonance track the driver."""
    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    action = data.get("action", "")
    sim = rt.hrv_sim
    bhz = data.get("breath_hz")
    if bhz is not None:
        sim.breath_hz = max(0.05, min(0.5, float(bhz)))
    rr0 = data.get("baseline_rr_ms")
    if rr0 is not None:
        sim.baseline_rr_ms = max(300.0, min(1500.0, float(rr0)))
    if action == "start":
        sim.start(rt.loop.ts)
    elif action == "stop":
        sim.stop()
    return jsonify({
        "enabled": sim.enabled,
        "breath_hz": sim.breath_hz,
        "baseline_rr_ms": sim.baseline_rr_ms,
    })


@app.route("/api/wave-thoughts")
def api_wave_thoughts():
    """Recent autonomous-generated thoughts (scout/pump/consolidated) от graph."""
    rt = get_runtime()
    limit = int(request.args.get("limit", 30))
    thought_types = {"scout_seed", "pump_thought", "consolidated"}
    items = [
        {
            "id": n.id,
            "type": n.type,
            "text": n.text,
            "topic": n.topic,
            "extras": dict(n.extras),
            "ts": n.created_at,
        }
        for n in rt.graph.nodes
        if n.type in thought_types and n.scope != "deleted"
    ]
    items.sort(key=lambda m: m["id"], reverse=True)
    return jsonify({"thoughts": items[:limit]})


@app.route("/api/trajectory")
def api_trajectory():
    limit = int(request.args.get("limit", 100))
    return jsonify({"trajectory": get_runtime().trajectory(limit=limit)})


@app.route("/api/timeline")
def api_timeline():
    limit = int(request.args.get("limit", 50))
    return jsonify({"timeline": get_runtime().timeline(limit=limit)})


@app.route("/api/chat-history")
def api_chat_history():
    """Recent chat messages из graph. Includes user_message + baddle_response
    (LLM path) + wave_response (wave-only path) — все три = canonical chat
    surface. Без wave_response чат-thread теряет реплики substrate'a в wave-
    only mode."""
    rt = get_runtime()
    limit = int(request.args.get("limit", 50))
    chat_types = {"user_message", "baddle_response", "wave_response"}
    msgs = [
        {
            "id": n.id,
            "role": "user" if n.type == "user_message" else "baddle",
            "text": n.text,
            "ts": n.created_at,
            "wave_only": n.type == "wave_response",
        }
        for n in rt.graph.nodes
        if n.type in chat_types and n.scope != "deleted"
    ]
    msgs.sort(key=lambda m: m["id"])
    return jsonify({"messages": msgs[-limit:]})


@app.route("/api/card/branch", methods=["POST"])
def api_card_branch():
    """Card-as-branch-point — the user replies FROM a card (an emission or a
    prior turn). Threads the substrate's reply from that node and records a
    `branched_from` edge (clicking a resonant card + answering = a graph branch).

    Request: {node_id: int, text: str}
    Response: {ok, branch_node_id, response, response_id, state}
    """
    rt = get_runtime()
    d = request.get_json(silent=True) or {}
    text = (d.get("text") or "").strip()
    try:
        node_id = int(d.get("node_id", -1))
    except (TypeError, ValueError):
        node_id = -1
    if node_id < 0 or not text:
        return jsonify({"ok": False, "error": "missing node_id or text"}), 400
    # Optional thinking mode (horizon / tournament / dispute) — deep-dive branch.
    mode = (d.get("mode") or "").strip() or None
    if mode is not None:
        from process.modes import get_mode
        if get_mode(mode) is None:
            mode = None                          # unknown → plain chat branch
    from process.chat import branch_from_card
    try:
        result = branch_from_card(
            rt, node_id, text, prefer_chat=bool(d.get("prefer_chat", True)),
            mode=mode,
        )
    except RuntimeError as e:
        return jsonify({"ok": False, "error": str(e)}), 503
    if result is None:
        return jsonify({"ok": False, "error": "card node not found"}), 404
    try:
        rt.save()
    except Exception:
        pass
    return jsonify({"ok": True, **result})


@app.route("/api/card/resonance", methods=["POST"])
def api_card_resonance():
    """«Что срезонировало» — a card's resonant graph neighbourhood, for the
    «без reply → предложить продолжить» continuation. Phase-state resonance
    (semantic fallback). Each item is a node the user can branch FROM.

    Request: {node_id: int, top_k?: int}
    Response: {ok, node_id, items: [{node_id, text, type, similarity}]}
    """
    rt = get_runtime()
    d = request.get_json(silent=True) or {}
    try:
        node_id = int(d.get("node_id", -1))
    except (TypeError, ValueError):
        node_id = -1
    if node_id < 0:
        return jsonify({"ok": False, "error": "missing node_id"}), 400
    top_k = max(1, min(8, int(d.get("top_k", 5))))
    from process.chat import card_resonance
    items = card_resonance(rt, node_id, top_k=top_k)
    if items is None:
        return jsonify({"ok": False, "error": "card node not found"}), 404
    return jsonify({"ok": True, "node_id": node_id, "items": items})


@app.route("/api/threads/edges", methods=["GET"])
def api_threads_edges():
    """Conversational branch edges (branched_from where the child is a chat
    node — excludes analogy bridges). The feed builds its 🧵 indicators from
    these: child-count per node + which nodes have a parent."""
    rt = get_runtime()
    from process.chat import _thread_edges
    return jsonify({"edges": _thread_edges(rt)})


@app.route("/api/card/thread", methods=["POST"])
def api_card_thread():
    """The conversational thread containing a node — root + descendant subtree,
    depth-ordered. Powers the «отдельный чат» thread view + «↑ к родителю».

    Request: {node_id: int}
    Response: {ok, root_id, focal_id, nodes: [{id, role, text, ts, depth, parent_id}]}
    """
    rt = get_runtime()
    d = request.get_json(silent=True) or {}
    try:
        node_id = int(d.get("node_id", -1))
    except (TypeError, ValueError):
        node_id = -1
    if node_id < 0:
        return jsonify({"ok": False, "error": "missing node_id"}), 400
    from process.chat import card_thread
    t = card_thread(rt, node_id)
    if t is None:
        return jsonify({"ok": False, "error": "card node not found"}), 404
    return jsonify({"ok": True, **t})


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    """Push manual sensor reading (для testing без real Polar).

    Body: {"source": str, "kind": str, "metrics": {sensor_name: value}}
    """
    from sensors.stream import SensorReading

    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    reading = SensorReading(
        ts=rt.loop.ts,
        source=str(data.get("source", "manual")),
        kind=str(data.get("kind", "checkin")),
        metrics={k: float(v) for k, v in (data.get("metrics") or {}).items()},
    )
    rt.sensor_stream.push(reading)
    return jsonify({"ok": True, "stream_size": len(rt.sensor_stream)})


@app.route("/api/input/live", methods=["POST"])
def api_input_live():
    """Continuous input — the current (uncommitted) chat buffer colours the
    cortical text slot live via the char encoder. TRANSIENT (no phase_memory) — the
    text is committed to memory only on send, so it never self-surfaces in RAG.
    Body: {buffer: str}. См. Runtime.feed_live_text."""
    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    return jsonify(rt.feed_live_text(str(data.get("buffer", ""))))


@app.route("/api/sensor/keystroke", methods=["POST"])
def api_sensor_keystroke():
    """Push batched keystroke events → body[2] typing_rate phase.

    Body: {"events": [{"char": "a"}, ...]} OR {"n": 5, "chars": "hello"}

    Each request stored as one SensorReading(kind="keystroke") с aggregated
    `n` + concatenated `chars`. typing_phase adapter reads `n` from recent
    readings; future char-level encoder reads `chars`. Reading.ts stamped
    с current runtime time (frontend clock skew avoided).
    """
    from sensors.stream import SensorReading

    data = request.get_json(silent=True) or {}
    rt = get_runtime()

    events = data.get("events")
    if isinstance(events, list) and events:
        chars = "".join(
            str(e.get("char", ""))[:1] for e in events if isinstance(e, dict)
        )
        n = len(events)
    else:
        chars = str(data.get("chars", ""))
        n = int(data.get("n", len(chars) or 0))

    if n <= 0:
        return jsonify({"ok": False, "reason": "no_events"}), 400

    reading = SensorReading(
        ts=rt.loop.ts,
        source="user_keystroke",
        kind="keystroke",
        metrics={"n": n, "chars": chars},
        confidence=1.0,
    )
    rt.sensor_stream.push(reading)
    return jsonify({"ok": True, "n": n, "stream_size": len(rt.sensor_stream)})


# ── Polar H10 — real HR/HRV → the same sensor_stream the simulator feeds.
# The user's heart wave influences the substrate ORGANICALLY (no formula): Path A
# (RR → body[0]/body[1] breath/hr phase → Kuramoto + coherence) + Path B (HRV →
# posteriors → chem). The adapter runs its own asyncio loop in a daemon thread;
# BLE deps (bleak/bleakheart) are the adapter's lazy import. См. adapters/polar.py.
@app.route("/api/sensor/polar/connect", methods=["POST"])
def api_polar_connect():
    """Start the Polar H10 BLE adapter (scan + connect + stream) in the background."""
    import asyncio
    import threading
    import sys
    rt = get_runtime()
    existing = getattr(rt, "_polar_adapter", None)
    if existing is not None and existing.is_connected:
        return jsonify({"ok": True, "already_connected": True,
                        "battery": existing.battery_level})
    # Stop any stale adapter/thread before starting a fresh one.
    if existing is not None:
        prev_loop = getattr(rt, "_polar_loop", None)
        try:
            if prev_loop is not None:
                prev_loop.call_soon_threadsafe(existing.request_stop)
            else:
                existing.request_stop()
        except Exception:
            pass
    try:
        from adapters.polar import PolarH10Adapter
    except Exception as e:
        return jsonify({"ok": False, "error": f"polar import failed: {e}"}), 500
    adapter = PolarH10Adapter(rt.sensor_stream)
    rt._polar_adapter = adapter

    def _runner():
        # bleak's BLE backend on Windows needs the Proactor loop (V1 HRVManager
        # did the same) — without it the connect silently fails on Windows.
        if sys.platform.startswith("win") and hasattr(asyncio, "ProactorEventLoop"):
            loop = asyncio.ProactorEventLoop()
        else:
            loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        rt._polar_loop = loop
        try:
            if loop.run_until_complete(adapter.connect()):
                loop.run_until_complete(adapter.run())
        except Exception:
            pass
        finally:
            try:
                loop.run_until_complete(adapter.disconnect())
            except Exception:
                pass
            loop.close()
            rt._polar_loop = None

    t = threading.Thread(target=_runner, name="polar-h10", daemon=True)
    rt._polar_thread = t
    t.start()
    # connect() scans up to ~10s asynchronously — return now; client polls /status.
    return jsonify({"ok": True, "connecting": True})


@app.route("/api/sensor/polar/disconnect", methods=["POST"])
def api_polar_disconnect():
    """Signal the Polar adapter to stop (thread-safe) + BLE disconnect."""
    rt = get_runtime()
    adapter = getattr(rt, "_polar_adapter", None)
    loop = getattr(rt, "_polar_loop", None)
    if adapter is not None:
        if loop is not None:
            loop.call_soon_threadsafe(adapter.request_stop)
        else:
            adapter.request_stop()
    return jsonify({"ok": True})


@app.route("/api/sensor/polar/status", methods=["GET"])
def api_polar_status():
    """Polar connection + live HR / coherence (UI status + entrainment readout)."""
    rt = get_runtime()
    adapter = getattr(rt, "_polar_adapter", None)
    hrv = rt._latest_hrv()
    return jsonify({
        "connected": bool(adapter is not None and adapter.is_connected),
        "battery": getattr(adapter, "battery_level", None) if adapter else None,
        "rr_buffer": len(adapter.rr_buffer) if adapter is not None else 0,
        "hr": hrv.get("heart_rate"),
        "coherence": hrv.get("hrv_coherence"),
        "rmssd": hrv.get("hrv_rmssd"),
    })


@app.route("/api/stream/events")
def api_stream_events():
    """SSE — push substrate events к client as they fire. Used by frontend
    eventBus к surface spontaneous emissions + wave events + interventions
    в real time (replaces polling).

    Heartbeat 15s. Auto-reconnects via retry hint.
    """
    import json as _json
    import queue as _queue
    rt = get_runtime()
    q: _queue.Queue = _queue.Queue(maxsize=200)
    rt._event_subscribers.append(q)

    def stream():
        try:
            yield "retry: 3000\n\n"
            yield ": connected\n\n"
            while True:
                try:
                    evt = q.get(timeout=15.0)
                except _queue.Empty:
                    yield ": ping\n\n"
                    continue
                yield f"data: {_json.dumps(evt, ensure_ascii=False)}\n\n"
        finally:
            try:
                rt._event_subscribers.remove(q)
            except ValueError:
                pass

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@sock.route("/ws/audio")
def ws_audio(ws):
    """WebSocket — continuous mic stream. Frontend sends Float32 samples
    binary каждые ~100ms. Backend feeds к cortical_audio_adapter slot [11,19)
    + body blend per chunk. Replaces /api/sensor/audio POST loop с persistent
    streaming connection — substrate hears spectral evolution real-time.

    Wire protocol:
      Client → server: binary Float32Array buffer (256-512 samples typical).
      Server → client: optional JSON {ok, slot_phases} after encode (skip
                       для bandwidth, client doesn't need feedback).
    """
    import numpy as _np
    rt = get_runtime()
    try:
        while True:
            msg = ws.receive()
            if msg is None:
                break
            if isinstance(msg, (bytes, bytearray)):
                try:
                    samples = _np.frombuffer(msg, dtype=_np.float32)
                    if samples.size > 0:
                        rt.feed_audio(samples, store_memory=False)
                except Exception:
                    pass
            # Text messages ignored (could carry control commands later)
    except Exception:
        pass


@app.route("/api/voice/say", methods=["POST"])
def api_voice_say():
    """Substrate's own voice — text → formant-synthesised WAV.

    Symmetry: substrate hears AND speaks through the same phoneme path.
    Microphone audio → CochlearPhaseAdapter → cortex; cortex's textual
    output → phoneme_synthesizer.text_to_audio → audible waveform → user's
    ears. Same function in both directions.

    Body: {"text": "..."}  — typically substrate's reply / a one-shot phrase.
    Returns: audio/wav stream (16-bit mono, 22050 Hz).

    NOT TTS quality — it's a perceptual stand-in: substrate's actual
    formant synthesis, not a neural voice model. Same coarse robot-cousin
    sound the cochlear path hears.
    """
    import io as _io
    from scipy.io import wavfile as _wavfile
    from core.phoneme_synthesizer import text_to_audio, SR
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    try:
        wave = text_to_audio(text)
    except Exception as e:
        return jsonify({"ok": False, "error": f"synthesis failed: {e}"}), 500
    if wave.size == 0:
        return jsonify({"ok": False, "error": "empty waveform"}), 500
    import numpy as _np
    peak = float(_np.max(_np.abs(wave))) or 1.0
    pcm = (wave / peak * 0.85 * 32767).astype(_np.int16)
    buf = _io.BytesIO()
    _wavfile.write(buf, SR, pcm)
    buf.seek(0)
    return app.response_class(buf.read(), mimetype="audio/wav")


@app.route("/api/sensor/audio", methods=["POST"])
def api_sensor_audio():
    """Push audio waveform → cortical resonator slot [0, 21) (phonemic input).

    Body: {"waveform": [float, ...]}  — typically 256-2048 samples от
    getUserMedia + AnalyserNode downsampled.

    Returns: {ok, slot_start, slot_end, phases: 21 values}. Substrate hears
    audio prosody on next tick через CochlearPhaseAdapter (same function
    text takes — text/audio share one path).
    """
    import numpy as _np

    data = request.get_json(silent=True) or {}
    waveform = data.get("waveform")
    if waveform is None or not isinstance(waveform, list) or len(waveform) == 0:
        return jsonify({"ok": False, "error": "waveform array required"}), 400
    try:
        wf = _np.asarray(waveform, dtype=float)
    except Exception as e:
        return jsonify({"ok": False, "error": f"invalid waveform: {e}"}), 400
    store_memory = bool(data.get("store_memory", False))
    rt = get_runtime()
    result = rt.feed_audio(wf, store_memory=store_memory)
    return jsonify({"ok": True, **result})


@app.route("/api/book/feed", methods=["POST"])
def api_book_feed():
    """Ingest long-form text → substrate. Body: {text, source?, max_sentences?}.
    Returns {ok, count, source} с new graph node ids."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    source = str(data.get("source", "book"))
    # node_type: "book_text" (default, a known fork-source) or the self-physics
    # corpus type (analogy.SELF_CORPUS_NODE_TYPE) → kept out of the analogy forks.
    node_type = str(data.get("node_type", "book_text"))
    max_sentences = max(1, min(2000, int(data.get("max_sentences", 500))))
    rt = get_runtime()
    new_ids = rt.ingest_book(
        text, source=source, max_sentences=max_sentences, node_type=node_type)
    # Char encoder absorbs book text — large corpus feed accelerates basis growth
    try:
        rt.char_encoder.absorb(text)
    except Exception:
        pass
    try:
        rt.save()
    except Exception:
        pass
    return jsonify({
        "ok": True,
        "count": len(new_ids),
        "source": source,
        "first_id": new_ids[0] if new_ids else None,
        "last_id": new_ids[-1] if new_ids else None,
    })


@app.route("/api/memory/state-resonance", methods=["GET"])
def api_memory_state_resonance():
    """«What surfaces when I feel like NOW» — dialogue memories whose stored felt-stamp
    is closest to the substrate's CURRENT felt state (matches mood/moment, not topic).
    Returns {ok, memories: [{text, distance, felt}]}."""
    from process.search_memory import state_resonant_memories
    rt = get_runtime()
    top_k = max(1, min(10, int(request.args.get("top_k", 3))))
    return jsonify({"ok": True, "memories": state_resonant_memories(rt, top_k=top_k)})


@app.route("/api/wave/thinking")
def api_wave_thinking():
    """Continuous resonance: what wave engine «hears» в PhaseMemory + recent
    events + active interventions. V1 had a Wave Thoughts sub-tab с this."""
    top_k = max(1, min(20, int(request.args.get("top_k", 5))))
    return jsonify(get_runtime().wave_thinking(top_k=top_k))


@app.route("/api/phase_space/history")
def api_phase_space_history():
    """Historical chem trajectory для phase-space replay slider.

    Query:
      seconds: window duration в seconds (default 60, max 1800 ≈ 30 min).
      end_offset: seconds back от now к place window end (default 0 = live).

    Returns:
      points: [[ts, x, y], ...] — projected к 2D using same basis
      now_ts: wall-clock now (для slider reference)
      buffer_seconds: total span available в buffer
    """
    from core.phase_space import project
    import time as _time_wc

    rt = get_runtime()
    seconds = max(1, min(1800, int(request.args.get("seconds", 60))))
    end_offset = max(0, int(request.args.get("end_offset", 0)))
    now_ts = _time_wc.time()
    end_ts = now_ts - end_offset
    start_ts = end_ts - seconds

    points = []
    for ts, chem in rt._chem_trajectory:
        if ts < start_ts or ts > end_ts:
            continue
        x, y = project(chem)
        points.append([float(ts), float(x), float(y)])

    # Buffer total span (currently filled) + max capacity (deque maxlen
    # × tick interval). UI uses capacity к scale replay slider exponent.
    buf_span = 0.0
    if rt._chem_trajectory:
        first_ts = rt._chem_trajectory[0][0]
        last_ts = rt._chem_trajectory[-1][0]
        buf_span = float(last_ts - first_ts)
    maxlen = rt._chem_trajectory.maxlen or 0
    capacity_seconds = float(maxlen) * float(rt.tick_interval_seconds)

    return jsonify({
        "points": points,
        "now_ts": float(now_ts),
        "buffer_seconds": buf_span,
        "buffer_size": len(rt._chem_trajectory),
        "capacity_seconds": capacity_seconds,
    })


@app.route("/api/phase_space")
def api_phase_space():
    """Substrate phase-space data — 5D chem projected к 2D via fixed PCA basis.

    Returns layers for UI rendering:
      - `basis` (5, 2): projection matrix
      - `extents`: {x, y} bounding box of [0,1]^5 chem cube projected
      - `anchors`: {name: [x, y]} — fixed named-state semantic positions
      - `current`: [x, y] — substrate's current chem projected
      - `current_label`: substrate's current `named_state`
      - `kernels`: per-axis kernel banks с projected centres (where inhibition
        wells sit в 2D); shape varies с substrate's accumulated experience
      - `gradient_field`: list of [x, y, dx, dy] — sample drift direction
        в (gain, aperture) plane (other axes held at current substrate)

    UI polls 1Hz typically; trajectory accumulates client-side от /api/state.
    """
    from core.phase_space import (
        PROJECTION_BASIS, axis_extents, gradient_at, project,
        project_anchors, project_kernel, sample_gradient_grid,
        sample_state_grid,
    )
    from core.projections import named_state
    from core.state_vector import CHEM_AXES

    rt = get_runtime()
    state = rt.loop.state
    chem = state.chem

    # Project current substrate position
    cur_x, cur_y = project(chem)

    # Project all kernel banks per-axis. Each (centre, weight) → (x, y)
    # using current chem with axis replaced. Kernels с very low weight
    # filtered к keep UI clean.
    kernels_out = []
    for i, axis_name in enumerate(CHEM_AXES):
        post = rt.substrate.posteriors.get(axis_name)
        if post is None or post.kernel_centres.size == 0:
            continue
        proj = [
            list(project_kernel(float(c), i, chem))
            for c in post.kernel_centres
        ]
        kernels_out.append({
            "axis": axis_name,
            "centres": [float(c) for c in post.kernel_centres],
            "weights": [float(w) for w in post.kernel_weights],
            "projected_centres": proj,
            "width": float(post.kernel_width),
        })

    # Gradient field в (gain, aperture) plane, other axes held at current.
    # Use substrate's actual gamma — drift visualization matches runtime SDE.
    grid = sample_gradient_grid(
        rt.substrate.posteriors, chem, n=7, gamma=float(rt.loop.gamma),
    )
    gradient_field = [[float(x), float(y), float(dx), float(dy)] for x, y, dx, dy in grid]

    # Region topology — coarse 15×15 grid showing «which named_state would
    # dominate at this 2D position» (toggleable heatmap layer)
    topo = sample_state_grid(chem, n=15)
    region_topology = [[float(x), float(y), name] for x, y, name in topo]

    (xmin, xmax), (ymin, ymax) = axis_extents()

    return jsonify({
        "basis": PROJECTION_BASIS.tolist(),
        "extents": {"x": [xmin, xmax], "y": [ymin, ymax]},
        "anchors": {name: list(xy) for name, xy in project_anchors().items()},
        "current": [cur_x, cur_y],
        "current_label": named_state(state),
        "kernels": kernels_out,
        "gradient_field": gradient_field,
        "region_topology": region_topology,
    })


@app.route("/api/wave/spontaneous")
def api_wave_spontaneous():
    """V1 spontaneous emission — z-score outlier memory recall.
    Returns {emission: {...}} или {emission: null} если no outlier."""
    return jsonify({"emission": get_runtime().spontaneous()})


@app.route("/api/memory/constellation")
def api_memory_constellation():
    """2D constellation projection of text-bound phase_memory entries.

    Pipeline:
      1. Collect 8-d text-encoded snapshots (skip voice/empty/short/polluted)
      2. Lift к 16-d via [cos(phases), sin(phases)] — respects 2π wrap
      3. PCA project к 2D (top 2 principal components via SVD)
      4. Normalize coordinates к [-1, 1] viewport
      5. Return per-entry {x, y, text, source, weight, age_seconds, kind}

    Substrate's semantic landscape visible — клusters by topic, point size
    by weight (reinforcement count), color by source.
    """
    import numpy as _np
    import re as _re
    rt = get_runtime()
    snaps = list(rt.substrate.phase_memory._snapshots)
    polluted_pat = _re.compile(r'^\s*\(\d+(\.\d+)?\)')
    entries = []
    phase_rows = []
    now = rt.loop.ts
    for snap in snaps:
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if not text or len(text) < 3 or polluted_pat.match(text):
            continue
        src = str(ctx.get("source", ""))
        if src == "voice":
            continue
        ph = _np.asarray(snap.phases, dtype=float)
        if ph.shape[0] != 8:
            continue
        entries.append({
            "text": text[:200],
            "source": src,
            "weight": float(snap.weight),
            "age_seconds": float(max(0.0, now - snap.ts)),
            "kind": str(ctx.get("kind", "")),
        })
        phase_rows.append(ph)

    if len(phase_rows) < 2:
        return jsonify({"ok": True, "points": [], "count": len(phase_rows)})

    M = _np.asarray(phase_rows)  # (N, 8) phases
    # Lift к 16-d cos/sin для circular geometry
    lifted = _np.hstack([_np.cos(M), _np.sin(M)])  # (N, 16)
    centered = lifted - lifted.mean(axis=0)

    # PCA via SVD — top 2 principal components
    try:
        _, _S, Vt = _np.linalg.svd(centered, full_matrices=False)
        components = Vt[:2]  # (2, 16)
        projected = centered @ components.T  # (N, 2)
    except _np.linalg.LinAlgError:
        return jsonify({"ok": False, "reason": "SVD failed"})

    # Normalize к [-1, 1] viewport
    pmax = _np.abs(projected).max() or 1.0
    projected = projected / pmax

    points = [
        {**e, "x": float(projected[i, 0]), "y": float(projected[i, 1])}
        for i, e in enumerate(entries)
    ]
    return jsonify({
        "ok": True,
        "count": len(points),
        "points": points,
    })


@app.route("/api/memory/timeline")
def api_memory_timeline():
    """V1 dashboard memory timeline — chronological list of text-bound
    PhaseMemory entries. Params:
      limit (1..500, default 80) — max entries returned (newest first)
      kind — filter by snap.context.kind (word/sentence/...)
      source — filter by snap.context.source

    Returns {total, entries: [{ts, age, text, source, kind}, ...]}.
    """
    rt = get_runtime()
    limit = max(1, min(500, int(request.args.get("limit", 80))))
    kind_filter = request.args.get("kind", "").strip()
    source_filter = request.args.get("source", "").strip()

    now = rt.loop.ts
    snaps = list(rt.substrate.phase_memory._snapshots)
    text_bound = []
    for snap in snaps:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text:
            continue
        if kind_filter and str(ctx.get("kind", "")) != kind_filter:
            continue
        if source_filter and str(ctx.get("source", "")) != source_filter:
            continue
        text_bound.append({
            "ts": float(snap.ts),
            "age_seconds": float(max(0.0, now - snap.ts)),
            "text": str(text)[:200],
            "source": str(ctx.get("source", "")),
            "kind": str(ctx.get("kind", "")),
            "weight": float(getattr(snap, "weight", 1.0)),
        })
    # Newest first
    text_bound.sort(key=lambda e: e["ts"], reverse=True)
    return jsonify({
        "total": len(text_bound),
        "entries": text_bound[:limit],
    })


@app.route("/api/posteriors/history", methods=["GET"])
def api_posteriors_history():
    """Sparse posterior convergence trail per axis.

    Returns {ticks, axes: {axis_name: {means, variances, evidences}}}
    where means/variances/evidences are aligned arrays sorted by tick.

    Source: Runtime._posterior_history (sampled every N ticks via tick()).
    Visualizes substrate's Bayesian learning — variance shrinks as
    evidence accumulates → convergence visible.
    """
    rt = get_runtime()
    history = list(rt._posterior_history)
    if not history:
        return jsonify({"ticks": [], "axes": {}})

    ticks = [h["tick"] for h in history]
    timestamps = [h["ts"] for h in history]

    # Bucket per axis
    axes_out: dict = {}
    sample_axes = list(history[0]["axes"].keys())
    for axis in sample_axes:
        means = [h["axes"].get(axis, {}).get("mean", 0.5) for h in history]
        variances = [h["axes"].get(axis, {}).get("variance", 0.0) for h in history]
        evidences = [h["axes"].get(axis, {}).get("evidence", 0) for h in history]
        axes_out[axis] = {
            "means": means,
            "variances": variances,
            "evidences": evidences,
        }

    return jsonify({
        "ticks": ticks,
        "timestamps": timestamps,
        "axes": axes_out,
    })


@app.route("/api/cortical/snapshot", methods=["GET"])
def api_cortical_snapshot():
    """Raw cortical_resonator state — phases + activation per unit.

    For real-time visualization: 64 dots placed at phase angles на circle,
    activation maps к opacity + size. Excitatory vs inhibitory differs
    color (E cyan, I coral) — Dale's law colored.
    """
    rt = get_runtime()
    cr = rt.substrate.cortical_resonator
    return jsonify({
        "n_units": int(cr.n_units),
        "subtractive": bool(cr.subtractive),
        "phases": cr.phases.tolist(),
        "activation": cr.activation.tolist(),
        "is_excitatory": cr.is_excitatory.tolist(),
        "coherence": float(cr.coherence()),
        "active_units": int(cr.active_unit_count()),
        "active_coherence": float(cr.active_coherence()),
    })


@app.route("/api/thinking-stream", methods=["GET"])
def api_thinking_stream():
    """Aggregate substrate's continuous mental activity.

    Returns chronological list (newest first) of «thoughts» from:
    - Wave events (focus/dissonance/recall) с text если recall surfaced
    - Spontaneous z-score recall emissions (current state-resonance)
    - Recent autonomous scout/pump graph nodes (curiosity-driven)
    - REM cycle summary (replay + emotional + creative outcomes)
    - Goal lifecycle events (completed/missed) с substrate delta

    Query: ?since=<unix_ts> (default 0 — full window)
    Returns: {now, stream: [{ts, kind, text, icon}, ...]}.
    """
    import datetime as _dt
    import time as _time
    rt = get_runtime()
    since_raw = request.args.get("since", "0")
    try:
        since = float(since_raw)
    except ValueError:
        since = 0.0

    now_ts = rt.loop.ts
    # Wall-clock anchor for converting loop-time events к real time.
    # event_wall = now_wall - (now_loop - event_loop).
    now_wall = _time.time()

    def _loop_to_wall(loop_ts: float) -> float:
        return now_wall - (now_ts - loop_ts)

    items: list[dict] = []

    # 1. Wave events (loop ts based)
    for evt in rt._recent_events:
        ts = float(evt.get("ts", 0.0))
        if ts < since:
            continue
        kind = str(evt.get("kind", ""))
        text = (evt.get("text") or "").strip()
        coh = float(evt.get("coherence", 0.0))
        if kind == "recall" and text:
            label = f"вспомнилось: «{text[:120]}»"
        elif kind == "focus":
            label = f"фокус (R={coh:.2f})"
        elif kind == "dissonance":
            label = f"диссонанс (R={coh:.2f})"
        else:
            label = f"{kind} (R={coh:.2f})"
        icon = {"recall": "◯", "focus": "🌊", "dissonance": "⚡"}.get(kind, "•")
        items.append({
            "ts": ts, "wall_ts": _loop_to_wall(ts),
            "kind": kind, "text": label, "icon": icon,
        })

    # 2. Spontaneous z-score emission (current — surface if active)
    try:
        sp = rt.spontaneous()
        if sp and sp.get("text"):
            items.append({
                "ts": now_ts, "wall_ts": now_wall,
                "kind": "spontaneous",
                "text": f"спонтанно: «{str(sp['text'])[:120]}» (z={sp.get('z', 0):.1f})",
                "icon": "💭",
            })
    except Exception:
        pass

    # 3. Autonomous scout/pump graph nodes (last 30 nodes scanned)
    for node in rt.graph.nodes[-30:]:
        if node.scope == "deleted":
            continue
        if node.type not in ("scout_thought", "pump_node", "hypothesis"):
            continue
        try:
            ts_n = _dt.datetime.fromisoformat(
                node.created_at.replace("Z", "+00:00"),
            ).timestamp()
            # Translate wall-clock к loop ts (approx — last_collapse_ts as anchor)
            # Simpler: include только if reasonably recent by wall-clock too.
            if ts_n < since and since > 0:
                continue
            text = (node.text or "").strip()[:150]
            label = {
                "scout_thought": f"исследую: «{text}»",
                "pump_node": f"расширяю: «{text}»",
                "hypothesis": f"гипотеза: «{text}»",
            }.get(node.type, text)
            icon = {"scout_thought": "🔍", "pump_node": "🌱",
                     "hypothesis": "💡"}.get(node.type, "•")
            items.append({
                "ts": ts_n, "wall_ts": ts_n,  # already epoch seconds
                "kind": node.type, "text": label, "icon": icon,
            })
        except Exception:
            continue

    # 4. REM cycle summary (if recently fired)
    last_rem = getattr(rt, "_last_rem_run_ts", -float("inf"))
    if last_rem > since:
        summary = getattr(rt, "_last_rem_summary", {}) or {}
        wr = summary.get("wave_replay", {})
        em = summary.get("emotional", {})
        cr = summary.get("creative", {})
        parts = []
        if isinstance(wr, dict) and wr.get("replays"):
            parts.append(f"реплеи {wr['replays']}")
        if isinstance(em, dict) and em.get("pumped"):
            parts.append(f"пампы {em['pumped']}")
        if isinstance(cr, dict) and cr.get("merged"):
            parts.append(f"creative-links {cr['merged']}")
        meta = " · ".join(parts) if parts else "ночной цикл"
        items.append({
            "ts": last_rem, "wall_ts": _loop_to_wall(last_rem),
            "kind": "rem", "text": f"REM: {meta}", "icon": "🌙",
        })

    # 5. Generator interventions (counter_wave + novelty signals)
    for itv in rt._recent_interventions:
        ts = float(itv.get("ts", 0.0))
        if ts < since:
            continue
        kind = str(itv.get("kind", "")) or "intervention"
        urgency = float(itv.get("urgency", 0))
        icon = {"counter_wave": "🌀", "novelty": "✨", "converge": "🎯"}.get(kind, "•")
        label = {
            "counter_wave": f"коррекция (urgency {urgency:.2f})",
            "novelty": f"новизна — встряхиваю K + химию (urgency {urgency:.2f})",
            "converge": "застрял в неопределённости — стягиваю конус (converge K)",
        }.get(kind, f"{kind} urgency {urgency:.2f}")
        items.append({
            "ts": ts, "wall_ts": _loop_to_wall(ts),
            "kind": kind, "text": label, "icon": icon,
        })

    # 6. Book ingest — recent text-bound phase_memory entries (last 15)
    try:
        snaps = list(rt.substrate.phase_memory._snapshots)[-25:]
        book_seen: set[str] = set()
        for snap in reversed(snaps):
            ctx = snap.context or {}
            src = str(ctx.get("source", ""))
            if src in ("", "stream"):
                continue  # streaming words too noisy
            text = (ctx.get("text") or "").strip()
            if not text or text in book_seen:
                continue
            book_seen.add(text)
            ts = float(snap.ts)
            if ts < since:
                continue
            items.append({
                "ts": ts, "wall_ts": _loop_to_wall(ts),
                "kind": "ingest",
                "text": f"усвоил [{src}]: «{text[:100]}»",
                "icon": "📖",
            })
            if len(book_seen) >= 6:
                break
    except Exception:
        pass

    # 7. Biological antenna — week-scale companion observations
    try:
        REGIME_TR_ICON = {"FLOW": "🌊", "REST": "💤", "PROTECT": "🛡", "CONFESS": "🙏"}
        for obs in rt.long_period_observer.recent_observations(limit=8):
            ts = float(obs.get("ts", 0.0))
            if ts < since:
                continue
            items.append({
                "ts": ts, "wall_ts": _loop_to_wall(ts),
                "kind": "antenna",
                "text": str(obs.get("text", "")),
                "icon": "👁",
            })

        # 8. R-C sync_regime transitions
        for tr in list(rt._recent_regime_changes):
            ts = float(tr.get("ts", 0.0))
            if ts < since:
                continue
            to_regime = str(tr.get("to", "FLOW"))
            from_regime = str(tr.get("from", "FLOW"))
            icon = REGIME_TR_ICON.get(to_regime, "•")
            items.append({
                "ts": ts, "wall_ts": _loop_to_wall(ts),
                "kind": "regime",
                "text": f"режим {from_regime} → {to_regime}",
                "icon": icon,
            })
    except Exception:
        pass

    # Sort by wall_ts (epoch seconds) — uniform comparison. Items mix loop-ts
    # vs epoch in raw form, so sorting by "ts" would always float epoch к top.
    items.sort(key=lambda x: float(x.get("wall_ts") or 0.0), reverse=True)

    return jsonify({
        "now": float(now_ts),
        "stream": items[:100],
    })


@app.route("/api/imagine", methods=["POST"])
def api_imagine():
    """G6: sample N rollouts from current state. Body: {n_steps?, n_samples?, sigma?}."""
    data = request.get_json(silent=True) or {}
    n_steps = max(1, min(50, int(data.get("n_steps", 10))))
    n_samples = max(1, min(20, int(data.get("n_samples", 5))))
    sigma = max(0.0, min(1.0, float(data.get("sigma", 0.1))))
    rt = get_runtime()
    return jsonify(rt.imagine(
        n_steps=n_steps, n_samples=n_samples, sigma=sigma,
    ))


@app.route("/api/sync-error")
def api_sync_error():
    """Free energy F + recent PE trajectory + balance — substrate health metric."""
    return jsonify(get_runtime().sync_error())


# ── Persistence ──────────────────────────────────────────────────────────


@app.route("/api/persistence", methods=["GET"])
def api_persistence_status():
    """Save/load status: path, exists, last save age, bytes."""
    return jsonify(get_runtime().persistence_status())


@app.route("/api/save", methods=["POST"])
def api_save():
    """Atomic dump of substrate + graph + loop snapshot. Body {path?}."""
    data = request.get_json(silent=True) or {}
    path = data.get("path")
    result = get_runtime().save(path=path)
    return jsonify(result), (200 if result.get("ok") else 500)


@app.route("/api/load", methods=["POST"])
def api_load():
    """Hydrate substrate + graph + loop от saved bundle. Body {path?}."""
    data = request.get_json(silent=True) or {}
    path = data.get("path")
    result = get_runtime().load(path=path)
    return jsonify(result), (200 if result.get("ok") else 404)


@app.route("/api/wave-mode", methods=["GET", "POST"])
def api_wave_mode():
    """Toggle pure wave dialog mode. POST {enabled: bool} sets server-side
    flag. When True: chat skips LLM entirely (always wave_walk), background
    autonomic triggers (DMN scout, REM emotional, G4 probe) blocked via
    _llm_active() returning False. GET returns current state.
    """
    rt = get_runtime()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        rt.wave_only_global = bool(data.get("enabled", False))
    return jsonify({"enabled": bool(rt.wave_only_global)})


@app.route("/api/memory/clear", methods=["POST"])
def api_memory_clear():
    """Wipe phase_memory only — substrate keeps couplings/posteriors learned,
    но starts fresh resonance-wise. Faster than full /api/reset когда user
    just хочет «послушать substrate с чистого листа».
    """
    rt = get_runtime()
    n_before = len(rt.substrate.phase_memory)
    rt.substrate.phase_memory.clear()
    rt._spontaneous_last_signature = None
    return jsonify({"ok": True, "cleared": n_before})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    """Blow away learned state — fresh substrate + empty graph + zero clock.

    File on disk untouched. Caller must confirm by sending {confirm: true}.
    """
    data = request.get_json(silent=True) or {}
    if not data.get("confirm"):
        return jsonify({"ok": False, "error": "missing confirm=true"}), 400
    return jsonify(get_runtime().reset())


@app.route("/api/metrics")
def api_metrics():
    """Aggregate metrics for Metrics tab dashboard."""
    return jsonify(get_runtime().metrics())


@app.route("/api/couplings")
def api_couplings():
    """W coupling matrix (14x14) + K phase matrix (3x3) — substrate state."""
    rt = get_runtime()
    return jsonify({
        "w": [[float(v) for v in row] for row in rt.substrate.couplings.w],
        "K": [[float(v) for v in row] for row in rt.substrate.phase_dynamics.K],
    })


@app.route("/api/chat/feedback", methods=["POST"])
def api_chat_feedback():
    """User feedback на baddle_response — updates node confidence + valence.

    Body: {"node_id": int, "rating": "positive"|"negative", "note": str?}
    """
    data = request.get_json(silent=True) or {}
    node_id = data.get("node_id")
    rating = data.get("rating", "positive")
    note = str(data.get("note", ""))
    if node_id is None:
        return jsonify({"error": "missing node_id"}), 400
    if rating not in ("positive", "negative"):
        return jsonify({"error": "rating must be 'positive' or 'negative'"}), 400
    rt = get_runtime()
    result = rt.submit_chat_feedback(int(node_id), rating, note)
    if not result.get("ok"):
        return jsonify({"error": result.get("error", "feedback failed")}), 400
    return jsonify(result)


# ── Workspace — draft/confirm staging ────────────────────────────────────


@app.route("/api/workspace/pending", methods=["GET"])
def api_workspace_pending():
    """Drafts awaiting user review — staged observations not yet committed
    к the active graph. UI surfaces these as Confirm/Discard cards."""
    from memory.workspace import pending_json
    return jsonify({"drafts": pending_json(get_runtime().graph)})


@app.route("/api/workspace/stage", methods=["POST"])
def api_workspace_stage():
    """Stage a draft. Body: {content, kind?, reason?, parent_id?}.
    Returns {ok, draft_id}. Draft stays out of RAG until committed."""
    data = request.get_json(silent=True) or {}
    content = (data.get("content") or "").strip()
    if not content:
        return jsonify({"error": "content required"}), 400
    rt = get_runtime()
    parent_id = data.get("parent_id")
    draft_id = rt.stage_draft(
        content,
        kind=str(data.get("kind", "observation_suggestion")),
        reason=str(data.get("reason", "")),
        parent_id=int(parent_id) if parent_id is not None else None,
    )
    return jsonify({"ok": True, "draft_id": draft_id})


@app.route("/api/workspace/commit", methods=["POST"])
def api_workspace_commit():
    """Commit a draft → active graph node. Body: {draft_id, edits?}.
    edits={"text": ...} rewrites the draft before commit."""
    data = request.get_json(silent=True) or {}
    draft_id = data.get("draft_id")
    if draft_id is None:
        return jsonify({"error": "draft_id required"}), 400
    rt = get_runtime()
    node_id = rt.commit_draft(int(draft_id), edits=data.get("edits"))
    if node_id is None:
        return jsonify({"ok": False, "error": "not a pending draft"}), 404
    try:
        rt.save()
    except Exception:
        pass
    return jsonify({"ok": True, "node_id": node_id})


@app.route("/api/workspace/discard", methods=["POST"])
def api_workspace_discard():
    """Discard a draft (soft-delete). Body: {draft_id}."""
    data = request.get_json(silent=True) or {}
    draft_id = data.get("draft_id")
    if draft_id is None:
        return jsonify({"error": "draft_id required"}), 400
    rt = get_runtime()
    from memory.workspace import discard
    if not discard(rt.graph, int(draft_id)):
        return jsonify({"ok": False, "error": "not a pending draft"}), 404
    try:
        rt.save()
    except Exception:
        pass
    return jsonify({"ok": True})


# ── Goals (predictive primitives) ────────────────────────────────────────


def _goal_to_dict(g) -> dict:
    from process.goals import goal_belief
    from process.task_power import estimate_task_cost
    return {
        "id": g.id, "text": g.text, "type": g.type,
        "created_at": g.created_at,
        "belief": goal_belief(g),
        # Static per-contour Power cost (Phase 3e). V/U/interest/contours +
        # realized_cost ride along via **g.extras.
        "cost": estimate_task_cost(g),
        **g.extras,
    }


@app.route("/api/goals", methods=["GET"])
def api_goals_list():
    from process.goals import list_goals
    rt = get_runtime()
    status = request.args.get("status")
    kind = request.args.get("kind")
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else None
    goals = list_goals(rt.graph, status=status, limit=limit, kind=kind)
    out = []
    for g in goals:
        d = _goal_to_dict(g)
        # Active goals carry a live capacity verdict (Phase 3e) — the
        # static cost gated against current per-contour pressure + regime.
        if g.extras.get("status") == "active":
            d["capacity"] = rt.task_capacity_check(g.id)
        out.append(d)
    return jsonify({"goals": out})


@app.route("/api/goals", methods=["POST"])
def api_goals_add():
    from process.goals import add_goal
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    deadline_ts = data.get("deadline_ts")
    if deadline_ts is not None:
        deadline_ts = float(deadline_ts)
    completion_delta = data.get("completion_delta")
    # Power vector (Phase 3e) — optional; add_goal seeds defaults.
    power_kw: dict = {}
    for key in ("v", "u", "interest"):
        if data.get(key) is not None:
            power_kw[key] = float(data[key])
    if data.get("contours") is not None:
        power_kw["contours"] = data["contours"]
    gid = add_goal(
        rt.graph, text,
        deadline_ts=deadline_ts,
        completion_delta=completion_delta,
        kind=data.get("kind", "oneshot"),
        schedule=data.get("schedule"),
        polarity=data.get("polarity"),
        category=data.get("category"),
        **power_kw,
    )
    return jsonify({"ok": True, "goal_id": gid})


@app.route("/api/goals/<int:goal_id>/instance", methods=["POST"])
def api_goals_instance(goal_id: int):
    """Recurring goal — record one kept instance («сделал привычку»)."""
    return jsonify({"ok": get_runtime().record_goal_instance(goal_id)})


@app.route("/api/goals/<int:goal_id>/violation", methods=["POST"])
def api_goals_violation(goal_id: int):
    """Constraint goal — record one violation («нарушил границу»)."""
    return jsonify({"ok": get_runtime().record_goal_violation(goal_id)})


@app.route("/api/goals/stats", methods=["GET"])
def api_goals_stats():
    from process.goals import goal_stats
    return jsonify(goal_stats(get_runtime().graph))


@app.route("/api/goals/<int:goal_id>/complete", methods=["POST"])
def api_goals_complete(goal_id: int):
    # Layer 4 wrapper: outcome Hebbian + SSE emit
    return jsonify({"ok": get_runtime().complete_goal(goal_id)})


@app.route("/api/goals/<int:goal_id>/miss", methods=["POST"])
def api_goals_miss(goal_id: int):
    """Manual miss trigger (auto-miss fires from tick check_deadlines)."""
    # Layer 4 wrapper: force-disrupt + SSE emit
    return jsonify({"ok": get_runtime().miss_goal(goal_id)})


# ── Tasks (V1 goal/task port — Chunk 3) ───────────────────────────────────


_HISTORICAL_4F_MIN_SIMILARITY = 0.7


def _task_to_dict(t, rt: Any | None = None) -> dict:
    from process.task_power import estimate_task_cost
    out = {
        "id": t.id,
        "text": t.text,
        "type": t.type,
        "created_at": t.created_at,
        **t.extras,
    }
    # Static cost present once Power inputs estimated (V present).
    if "V" in t.extras:
        out["cost"] = estimate_task_cost(t)
    # Per-category calibration hint (Chunk 7b) — surface ratio_mean +
    # effective_minutes when the category has enough completions. Cheap
    # dict lookup — caller passes rt; without it, skip enrichment.
    if rt is not None:
        cat = t.extras.get("category")
        cal = getattr(rt, "category_calibration", None)
        if cal is not None and cat is not None:
            stats = cal.estimation_ratio_stats(cat)
            if stats is not None and stats["count"] > 0:
                ratio = float(stats["mean_ratio"])
                out["category_ratio_mean"] = ratio
                out["category_ratio_count"] = stats["count"]
                base_min = t.extras.get("base_minutes")
                if base_min is not None:
                    try:
                        out["effective_minutes_est"] = int(
                            round(float(base_min) * ratio)
                        )
                    except (TypeError, ValueError):
                        pass
        # Per-category readiness chip (decision #4) — substrate's «am I
        # в right chem state для this cat?». Canonical-cats only.
        readiness_obj = getattr(rt, "category_readiness", None)
        if readiness_obj is not None and cat is not None:
            try:
                from core.category_readiness import CANONICAL_CATEGORIES
                if cat in CANONICAL_CATEGORIES:
                    out["category_readiness"] = readiness_obj.readiness(
                        cat, rt.loop.state.chem,
                    )
            except Exception:
                pass
        # Historical 4F tag (Chunk 8e) — if а 4f_* action_log entry has
        # similar phase signature к this task's phases_at_creation, surface
        # «substrate помнит freeze в похожем состоянии». Circular similarity
        # over phase signatures — paradigm-pure (already the universal
        # address space).
        phases = t.extras.get("phases_at_creation")
        if phases:
            try:
                results = rt.action_log.query_similar(
                    phases, k=10, metric="circular",
                    min_similarity=_HISTORICAL_4F_MIN_SIMILARITY,
                )
            except Exception:
                results = []
            # Filter only к 4f_* entries; pick best.
            for _idx, sim, entry in results:
                if entry.action.startswith("4f_"):
                    out["historical_4f"] = {
                        "label": entry.action[3:],
                        "similarity": round(float(sim), 3),
                        "tick": entry.tick,
                    }
                    break
    return out


@app.route("/api/tasks", methods=["GET"])
def api_tasks_list():
    """Query: status, category, origin (default user), deadline_before_ts,
    limit. Returns {tasks: [...]}."""
    from process.tasks import ORIGIN_USER, list_tasks
    rt = get_runtime()
    status = request.args.get("status") or None
    category = request.args.get("category") or None
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None
    dl_raw = request.args.get("deadline_before_ts")
    deadline_before_ts = float(dl_raw) if dl_raw else None
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else None
    items = list_tasks(
        rt.graph, status=status, category=category, origin=origin,
        deadline_before_ts=deadline_before_ts, limit=limit,
    )
    return jsonify({"tasks": [_task_to_dict(t, rt) for t in items]})


def _maybe_plan_task(rt, tid: int) -> dict | None:
    """Auto day-plan a freshly-added task if it's too big for one peak day —
    baddle proposes a multi-day split (the debut behaviour of its voice).
    Stores the plan in extras["day_plan"]; announces it at a volume gated by
    substrate.assertiveness. Returns the plan (or None if no split needed)."""
    from process import task_planning
    from process.self_goals import VOICE_SILENT, voice_level
    node = rt.graph.get_node(tid)
    if node is None:
        return None
    bm = node.extras.get("base_minutes")
    try:
        bm = float(bm) if bm is not None else None
    except (TypeError, ValueError):
        bm = None
    if not bm or bm <= task_planning.PEAK_DAY_FOCUS_MIN:
        return None  # fits in a single peak day — no split needed
    plan = task_planning.plan_task_across_days(
        bm, deadline_ts=node.extras.get("deadline_ts"),
        weekend_ok=bool(node.extras.get("weekend_ok")),
    )
    node.extras["day_plan"] = plan
    lvl = voice_level(getattr(rt.substrate, "assertiveness", 0.5))
    if lvl != VOICE_SILENT:
        first = plan["sessions"][0] if plan["sessions"] else None
        today_part = f"сегодня {first['minutes']}м" if first else ""
        head = ("за день не закрыть и к сроку не успеть даже разбив"
                if not plan["fits"] else "за день не закрыть")
        try:
            rt._emit_event("plan_proposed", {
                "task_id": tid, "days": plan["days"], "fits": plan["fits"],
                "level": lvl,
                "text": f"{head} — раскидал на {plan['days']} дн ({today_part}).",
            })
        except Exception:
            pass
    return plan


@app.route("/api/tasks", methods=["POST"])
def api_tasks_add():
    """Body: {text, category?, complexity?, base_minutes?, deadline_ts?,
    parent_goal_ids?, v?, u?, interest?, contours?, origin?}."""
    from process.tasks import ORIGIN_USER, add_task
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    try:
        tid = add_task(
            rt.graph, text,
            category=data.get("category"),
            complexity=data.get("complexity"),
            base_minutes=data.get("base_minutes"),
            deadline_ts=data.get("deadline_ts"),
            parent_goal_ids=data.get("parent_goal_ids"),
            v=data.get("v") if data.get("v") is not None else data.get("V"),
            u=data.get("u") if data.get("u") is not None else data.get("U"),
            interest=data.get("interest"),
            contours=data.get("contours"),
            origin=data.get("origin") or ORIGIN_USER,
            weekend_ok=bool(data.get("weekend_ok")),
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    day_plan = _maybe_plan_task(rt, tid)
    return jsonify({"ok": True, "task_id": tid, "day_plan": day_plan})


@app.route("/api/tasks/active", methods=["GET"])
def api_tasks_active():
    """Current in_progress task + server-computed elapsed_seconds — powers
    the task-runner live timer без client clock skew. Returns {task: null}
    when nothing running, else {task: {...}, elapsed_seconds}.

    elapsed = accumulated_seconds + (now − last_start_ts). If multiple
    in_progress (shouldn't happen), returns the most recently started.
    """
    import time as _time
    from process.tasks import ORIGIN_USER, STATUS_IN_PROGRESS, list_tasks
    rt = get_runtime()
    running = list_tasks(rt.graph, status=STATUS_IN_PROGRESS, origin=ORIGIN_USER)
    if not running:
        return jsonify({"task": None})
    # Most recently started wins.
    running.sort(
        key=lambda n: float(n.extras.get("last_start_ts") or 0.0), reverse=True,
    )
    node = running[0]
    accum = float(node.extras.get("accumulated_seconds") or 0.0)
    last_start = node.extras.get("last_start_ts")
    elapsed = accum
    if last_start is not None:
        try:
            elapsed = accum + max(0.0, _time.time() - float(last_start))
        except (TypeError, ValueError):
            elapsed = accum
    return jsonify({
        "task": _task_to_dict(node, rt),
        "elapsed_seconds": round(elapsed, 1),
    })


@app.route("/api/tasks/stats", methods=["GET"])
def api_tasks_stats():
    from process.tasks import task_stats
    rt = get_runtime()
    origin = request.args.get("origin")
    if origin == "all":
        origin = None
    return jsonify(task_stats(rt.graph, origin=origin))


@app.route("/api/tasks/backlog-for-day", methods=["GET"])
def api_tasks_backlog():
    """Query: date (YYYY-MM-DD), origin. Returns priority-sorted backlog."""
    from process.tasks import ORIGIN_USER, list_backlog_for_day
    rt = get_runtime()
    target_date = request.args.get("date") or None
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None
    items = list_backlog_for_day(
        rt.graph, target_date=target_date, origin=origin,
    )
    return jsonify({"tasks": [_task_to_dict(t, rt) for t in items]})


@app.route("/api/tasks/select-for-day", methods=["GET"])
def api_tasks_select_for_day():
    """Capacity-aware daily pick. Query: date, max_count, origin."""
    from process.capacity_policy import get_policy
    from process.tasks import ORIGIN_USER, select_tasks_for_day
    rt = get_runtime()
    target_date = request.args.get("date") or None
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None
    max_count_raw = request.args.get("max_count")
    max_count = int(max_count_raw) if max_count_raw else None
    pressure = rt._smoothed_capacity_pressure()
    headroom = float(get_policy(rt.loop.state)["headroom_factor"])
    bias = rt._task_complexity_bias()
    items = select_tasks_for_day(
        rt.graph, pressure, headroom_factor=headroom,
        max_count=max_count, target_date=target_date, origin=origin,
        complexity_bias=bias,
    )
    return jsonify({
        "tasks": [_task_to_dict(t, rt) for t in items],
        "pressure": pressure,
        "sync_regime": rt._last_sync_regime,
        "complexity_bias": bias,
    })


@app.route("/api/tasks/portfolio", methods=["GET"])
def api_tasks_portfolio():
    """Multi-day schedule across ALL active user tasks — a rhythm-shaped daily
    focus budget allocated across competing tasks. Concentrate-vs-spread comes
    от the substrate regime (FLOW → deep-focus one; else spread)."""
    from process.task_planning import plan_portfolio
    from process.tasks import LIVE_STATUSES, ORIGIN_USER, list_tasks
    rt = get_runtime()
    regime = rt._last_sync_regime
    concentrate = (regime == "FLOW")
    tasks = []
    for n in list_tasks(rt.graph, origin=ORIGIN_USER):
        if n.extras.get("status") not in LIVE_STATUSES:
            continue
        bm = n.extras.get("base_minutes")
        if not bm:
            continue
        accum_min = float(n.extras.get("accumulated_seconds") or 0.0) / 60.0
        remaining = max(0.0, float(bm) - accum_min)
        if remaining <= 0:
            continue
        tasks.append({
            "id": n.id, "text": n.text, "remaining_minutes": remaining,
            "deadline_ts": n.extras.get("deadline_ts"),
            "interest": float(n.extras.get("interest") or 0.5),
            "weekend_ok": bool(n.extras.get("weekend_ok")),
        })
    plan = plan_portfolio(tasks, concentrate=concentrate)
    plan["sync_regime"] = regime
    plan["concentrate_reason"] = (
        "FLOW → глубокий фокус на одной задаче" if concentrate
        else f"{regime} → распределяю по нескольким"
    )
    plan["task_count"] = len(tasks)
    return jsonify(plan)


@app.route("/api/tasks/<int:tid>/plan", methods=["POST"])
def api_task_plan_edit(tid: int):
    """Edit or regenerate a task's day_plan. Body:
    {action:"set", sessions:[{date, minutes}]} → user-adjusted plan
    (adjust / remove / move days); {action:"replan"} → fresh auto plan."""
    from process import task_planning
    rt = get_runtime()
    node = rt.graph.get_node(tid)
    if node is None or node.type != "task":
        return jsonify({"error": "task not found"}), 404
    data = request.get_json(silent=True) or {}
    if data.get("action") == "replan":
        bm = node.extras.get("base_minutes")
        plan = None
        if bm:
            plan = task_planning.plan_task_across_days(
                float(bm), deadline_ts=node.extras.get("deadline_ts"),
                weekend_ok=bool(node.extras.get("weekend_ok")),
            )
        node.extras["day_plan"] = plan
        node.extras.pop("plan_user_adjusted", None)
        return jsonify({"ok": True, "day_plan": plan})
    plan = task_planning.rebuild_plan(
        data.get("sessions") or [],
        total_minutes=node.extras.get("base_minutes") or 0,
    )
    node.extras["day_plan"] = plan
    node.extras["plan_user_adjusted"] = True
    return jsonify({"ok": True, "day_plan": plan})


@app.route("/api/tasks/suggest-power", methods=["POST"])
def api_tasks_suggest_power():
    """Body: {text, category?}. LLM-classified V/U + goal coverage."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    return jsonify(rt.suggest_task_power(text, category=data.get("category")))


@app.route("/api/tasks/reset-touched", methods=["POST"])
def api_tasks_reset_touched():
    """Clear touched_today flag on all live tasks. Manual / cron trigger."""
    from process.tasks import reset_touched_flags
    rt = get_runtime()
    return jsonify({"ok": True, "cleared": reset_touched_flags(rt.graph)})


@app.route("/api/tasks/<int:task_id>", methods=["GET"])
def api_tasks_get(task_id: int):
    from process.tasks import get_task
    rt = get_runtime()
    t = get_task(rt.graph, task_id)
    if t is None:
        return jsonify({"error": "task not found"}), 404
    return jsonify({"task": _task_to_dict(t, rt)})


@app.route("/api/tasks/<int:task_id>/schedule", methods=["POST"])
def api_tasks_schedule(task_id: int):
    """Body: {for_date?: 'YYYY-MM-DD'} (default today)."""
    from process.tasks import schedule_task
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    if not schedule_task(rt.graph, task_id, for_date=data.get("for_date")):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/start", methods=["POST"])
def api_tasks_start(task_id: int):
    from process.tasks import start_task
    rt = get_runtime()
    if not start_task(rt.graph, task_id):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/stop", methods=["POST"])
def api_tasks_stop(task_id: int):
    from process.tasks import stop_task
    rt = get_runtime()
    if not stop_task(rt.graph, task_id):
        return jsonify({"error": "task not in_progress"}), 409
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/touch", methods=["POST"])
def api_tasks_touch(task_id: int):
    """Pause without finishing (V1 «switch» semantics) — sets touched_today.
    Second touch без progress + substrate stress → 4F freeze attribution."""
    rt = get_runtime()
    if not rt.touch_task(task_id):
        return jsonify({"error": "task not in_progress"}), 409
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/complete", methods=["POST"])
def api_tasks_complete(task_id: int):
    rt = get_runtime()
    if not rt.complete_task(task_id):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/defer", methods=["POST"])
def api_tasks_defer(task_id: int):
    """Body: {new_deadline_ts?: float}."""
    from process.tasks import defer_task
    data = request.get_json(silent=True) or {}
    new_dl = data.get("new_deadline_ts")
    rt = get_runtime()
    if not defer_task(
        rt.graph, task_id,
        new_deadline_ts=float(new_dl) if new_dl is not None else None,
    ):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/abandon", methods=["POST"])
def api_tasks_abandon(task_id: int):
    """Body: {reason?: str}."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    if not rt.abandon_task(task_id, reason=data.get("reason")):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/goals", methods=["POST"])
def api_tasks_set_goals(task_id: int):
    """Body: {goal_ids: list[int]}. Replace parent_goal_ids."""
    from process.tasks import set_task_goals
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    if not set_task_goals(rt.graph, task_id, data.get("goal_ids") or []):
        return jsonify({"error": "task not found"}), 404
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/estimates", methods=["POST"])
def api_tasks_estimates(task_id: int):
    """Body: {v?, u?, interest?, complexity?, contours?, base_minutes?}."""
    from process.tasks import update_task_estimates
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    if not update_task_estimates(
        rt.graph, task_id,
        v=data.get("v") if data.get("v") is not None else data.get("V"),
        u=data.get("u") if data.get("u") is not None else data.get("U"),
        interest=data.get("interest"),
        complexity=data.get("complexity"),
        contours=data.get("contours"),
        base_minutes=data.get("base_minutes"),
    ):
        return jsonify({"error": "task not found or no valid fields"}), 400
    return jsonify({"ok": True})


@app.route("/api/tasks/<int:task_id>/capacity", methods=["GET"])
def api_tasks_capacity(task_id: int):
    """Capacity verdict for a task — Phase 3e gate, task version."""
    rt = get_runtime()
    return jsonify(rt.task_capacity_check_for_task(task_id))


@app.route("/api/substrate/search-days", methods=["GET"])
def api_substrate_search_days():
    """«Search by state» — find days matching а named_state OR chem-axis
    range filter (closes H. Daily summary). Derives each day's dominant
    named_state от DailyChemLog chem_means via the same fuzzy formulas
    used live (`core.projections._named_state_memberships`).

    Query (одно из):
      ?named_state=flow      — days где derived dominant state == flow
      ?axis=valence&min=0.3  — days где that mean ≥ min (axis ∈ valence /
                                energy / balance / da / 5ht / ne / ach / gaba)
      ?axis=balance&max=0.5  — days где that mean ≤ max
    Plus ?days=<1..60> (default 30) window.

    Returns {matches: [{date, named_state, chem_means, energy_mean,
    valence_mean, balance_mean, completed_count}], filter: {...}, scanned}.
    """
    import numpy as _np
    from core.projections import _named_state_memberships
    rt = get_runtime()
    days_raw = request.args.get("days", "30")
    try:
        days = max(1, min(60, int(days_raw)))
    except ValueError:
        days = 30
    want_state = (request.args.get("named_state") or "").strip().lower() or None
    axis = (request.args.get("axis") or "").strip().lower() or None
    min_v = request.args.get("min")
    max_v = request.args.get("max")
    try:
        min_v = float(min_v) if min_v is not None else None
    except ValueError:
        min_v = None
    try:
        max_v = float(max_v) if max_v is not None else None
    except ValueError:
        max_v = None

    # Axis name → which daily field / chem index.
    _CHEM_IDX = {"da": 0, "5ht": 1, "ne": 2, "ach": 3, "gaba": 4}

    def _derive_state(chem_means):
        try:
            memb = _named_state_memberships(_np.asarray(chem_means, dtype=float))
            return max(memb.items(), key=lambda kv: float(kv[1]))[0]
        except Exception:
            return None

    def _axis_value(entry, chem_means):
        if axis in ("valence", "energy", "balance"):
            return entry.get(f"{axis}_mean")
        if axis in _CHEM_IDX:
            idx = _CHEM_IDX[axis]
            if len(chem_means) > idx:
                return float(chem_means[idx])
        return None

    entries = rt.daily_chem_log.recent(days=days)
    matches = []
    for e in entries:
        chem_means = e.get("chem_means") or [0.0] * 5
        state = _derive_state(chem_means)
        ok = True
        if want_state is not None:
            ok = (state == want_state)
        elif axis is not None:
            val = _axis_value(e, chem_means)
            if val is None:
                ok = False
            else:
                if min_v is not None and val < min_v:
                    ok = False
                if max_v is not None and val > max_v:
                    ok = False
        if ok:
            matches.append({
                "date": e.get("date"),
                "named_state": state,
                "chem_means": chem_means,
                "energy_mean": e.get("energy_mean"),
                "valence_mean": e.get("valence_mean"),
                "balance_mean": e.get("balance_mean"),
                "completed_count": e.get("completed_count"),
            })
    return jsonify({
        "matches": matches,
        "filter": {
            "named_state": want_state, "axis": axis,
            "min": min_v, "max": max_v, "days": days,
        },
        "scanned": len(entries),
    })


@app.route("/api/events/history", methods=["GET"])
def api_events_history():
    """Compressed daily event summaries — substrate's «week+ event history»
    (event_compressor cold tier). Hot _recent_events buffer caps ~100, this
    surfaces the folded older history.

    Query: ?days=<1..60> (default 7).
    Returns {days: <window>, entries: [{date, events_total, events_by_kind,
    coherence_mean, interventions_total, interventions_by_reason,
    notable: [...]}, ...]}.
    """
    rt = get_runtime()
    days_raw = request.args.get("days", "7")
    try:
        days = max(1, min(60, int(days_raw)))
    except ValueError:
        days = 7
    entries = rt.event_compressor.recent_days(days=days)
    return jsonify({"days": days, "entries": entries})


@app.route("/api/goals/changelog", methods=["GET"])
def api_goals_changelog():
    """baddle's recent volitional life — own goals set/closed, plans proposed,
    actions taken in the user's world — as a read-only, newest-first change-log
    (the Goals tab's quiet record). Query: ?limit=<1..100> (default 30)."""
    rt = get_runtime()
    try:
        limit = max(1, min(100, int(request.args.get("limit", "30"))))
    except ValueError:
        limit = 30
    from process.self_goals import lifecycle_log
    return jsonify({"entries": lifecycle_log(rt, limit=limit)})


@app.route("/api/substrate/daily-trends", methods=["GET"])
def api_substrate_daily_trends():
    """Substrate's chem-axis trajectory over days (Chunk 12). Walks
    rt.daily_chem_log finalized + live entries within window. Empty days
    NOT filled here — client renders gaps от date arithmetic.

    Query: ?days=<1..60> (default 7).
    Returns {days: <window>, entries: [{date, chem_means, energy_mean,
    valence_mean, balance_mean, sample_count, completed_count}, ...]}.
    """
    rt = get_runtime()
    days_raw = request.args.get("days", "7")
    try:
        days = max(1, min(60, int(days_raw)))
    except ValueError:
        days = 7
    entries = rt.daily_chem_log.recent(days=days)
    return jsonify({
        "days": days,
        "entries": entries,
    })


@app.route("/api/tasks/day-planning", methods=["GET"])
def api_tasks_day_planning():
    """Distribute today's selected tasks across утро/день/вечер blocks
    by preferred contour (Chunk 11). Substrate-aware: cogload-heavy
    tasks land morning (peak focus), phys midday, affect evening.

    Query: ?date=YYYY-MM-DD, ?origin=user|all.
    Returns {blocks: [{name, label_ru, hour_range, preferred_contour,
    tasks: [task_dict, ...], count}], total_selected, pressure, sync_regime}.
    """
    from process.capacity_policy import get_policy
    from process.tasks import ORIGIN_USER, plan_day_blocks
    rt = get_runtime()
    target_date = request.args.get("date") or None
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None
    pressure = rt._smoothed_capacity_pressure()
    headroom = float(get_policy(rt.loop.state)["headroom_factor"])
    bias = rt._task_complexity_bias()
    plan = plan_day_blocks(
        rt.graph, pressure, headroom_factor=headroom,
        target_date=target_date, origin=origin,
        complexity_bias=bias,
    )
    # Convert task nodes к dicts (enriched с calibration).
    for block in plan["blocks"]:
        block["tasks"] = [_task_to_dict(t, rt) for t in block["tasks"]]
    return jsonify({
        **plan,
        "pressure": pressure,
        "sync_regime": regime,
    })


@app.route("/api/tasks/timeline", methods=["GET"])
def api_tasks_timeline():
    """Daily activity timeline — что делал вечером / за неделю (Chunk 9a).

    Walks completed / abandoned / touched / still-in-progress tasks within
    the lookback window, groups by local date, computes day-level totals
    (completed_count · abandoned_count · total_minutes · category breakdown).

    Query: ?days=<int> — lookback window in days (default 7, max 30).
           ?origin=user (default) | substrate | all.

    Returns {days: [{date, events: [...], totals: {...}}, ...]}.
    """
    import datetime as _dt
    from process.tasks import ORIGIN_USER
    rt = get_runtime()
    days_raw = request.args.get("days", "7")
    try:
        days = max(1, min(30, int(days_raw)))
    except ValueError:
        days = 7
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None

    today = _dt.date.today()
    earliest = today - _dt.timedelta(days=days - 1)

    def _parse_iso(s):
        if not s:
            return None
        try:
            return _dt.datetime.fromisoformat(s)
        except (TypeError, ValueError):
            return None

    def _local_date(dt):
        if dt is None:
            return None
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt.date()

    # Collect events per-task. One task can contribute multiple events
    # (created, touched, completed) but most relevant is the terminal one.
    by_day: dict[str, dict] = {}

    def _day_bucket(date_obj):
        key = date_obj.isoformat()
        b = by_day.setdefault(key, {
            "date": key,
            "events": [],
            "totals": {
                "completed_count": 0, "abandoned_count": 0,
                "deferred_count": 0, "touched_count": 0,
                "in_progress_count": 0,
                "total_minutes": 0.0,
                "by_category": {},
            },
        })
        return b

    for n in rt.graph.nodes:
        if n.type != "task" or n.scope != "graph":
            continue
        if origin is not None and n.extras.get("origin", ORIGIN_USER) != origin:
            continue

        status = n.extras.get("status")
        cat = n.extras.get("category") or "_none"
        accum_min = float(n.extras.get("accumulated_seconds") or 0.0) / 60.0

        # Pick the event timestamp by status (terminal preferred).
        event_dt = None
        event_kind = None
        if status == "done":
            event_dt = _parse_iso(n.extras.get("done_ts"))
            event_kind = "completed"
        elif status == "abandoned":
            event_dt = _parse_iso(n.extras.get("abandoned_ts"))
            event_kind = "abandoned"
        elif status == "deferred":
            event_dt = _parse_iso(n.extras.get("deferred_ts"))
            event_kind = "deferred"
        elif status == "in_progress":
            ls = n.extras.get("last_start_ts")
            if ls is not None:
                try:
                    event_dt = _dt.datetime.fromtimestamp(float(ls))
                except (TypeError, ValueError, OSError):
                    event_dt = None
            event_kind = "in_progress"
        else:
            # backlog / scheduled — surface если touched_today fired.
            tt = n.extras.get("last_touched_ts")
            if tt:
                event_dt = _parse_iso(tt)
                event_kind = "touched"

        d = _local_date(event_dt)
        if d is None or d < earliest or d > today:
            continue

        bucket = _day_bucket(d)
        bucket["events"].append({
            "task_id": n.id,
            "text": n.text,
            "category": n.extras.get("category"),
            "kind": event_kind,
            "ts": event_dt.isoformat() if event_dt else None,
            "minutes": round(accum_min, 1),
            "base_minutes": n.extras.get("base_minutes"),
            "abandon_reason": n.extras.get("abandon_reason"),
        })

        t = bucket["totals"]
        if event_kind == "completed":
            t["completed_count"] += 1
        elif event_kind == "abandoned":
            t["abandoned_count"] += 1
        elif event_kind == "deferred":
            t["deferred_count"] += 1
        elif event_kind == "touched":
            t["touched_count"] += 1
        elif event_kind == "in_progress":
            t["in_progress_count"] += 1
        t["total_minutes"] += accum_min
        cat_bucket = t["by_category"].setdefault(cat, {
            "count": 0, "minutes": 0.0,
        })
        cat_bucket["count"] += 1
        cat_bucket["minutes"] += accum_min

    # Build response — descending by date, gaps included as empty days.
    days_list = []
    for i in range(days):
        d = today - _dt.timedelta(days=i)
        key = d.isoformat()
        bucket = by_day.get(key)
        if bucket is None:
            days_list.append({
                "date": key,
                "events": [],
                "totals": {
                    "completed_count": 0, "abandoned_count": 0,
                    "deferred_count": 0, "touched_count": 0,
                    "in_progress_count": 0,
                    "total_minutes": 0.0,
                    "by_category": {},
                },
            })
        else:
            # Sort events within day by timestamp (most recent first).
            bucket["events"].sort(
                key=lambda e: e.get("ts") or "", reverse=True,
            )
            bucket["totals"]["total_minutes"] = round(
                bucket["totals"]["total_minutes"], 1,
            )
            for cat_b in bucket["totals"]["by_category"].values():
                cat_b["minutes"] = round(cat_b["minutes"], 1)
            days_list.append(bucket)

    return jsonify({"days": days_list, "window_days": days})


@app.route("/api/activity", methods=["POST"])
def api_activity():
    """Activity intent router — free-form text «делаю X / закончил X / пауза»
    → task lifecycle action. Auto-creates new task if no fuzzy match on start.

    Body: {text, intent?, category?, base_minutes?}.
      intent ∈ {"start", "pause", "done"} — auto-detected if omitted.

    Returns {ok, action, task_id, matched, created, task_text}.
    """
    from process.activity import route_activity
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    result = route_activity(
        rt, text,
        intent=data.get("intent"),
        category=data.get("category"),
        base_minutes=data.get("base_minutes"),
    )
    try:
        rt._mark_user_activity()
    except Exception:
        pass
    return jsonify(result)


@app.route("/api/calibration/insights", methods=["GET"])
def api_calibration_insights():
    """Substrate's per-category learned priors + 4F daily counts (Chunk 7a).

    Surfaces what CategoryCalibration has accumulated — per-cat estimation
    ratio (Welford log-space) + contour distribution (EMA) + overrun rates
    keyed by bucket. Plus daily counts of 4F attributions (fight / flight /
    freeze) over the last N days from action_log.

    Companion paradigm: substrate notes the pattern, surfaces когда
    user looks. Не диагностика — just substrate's own learned-stats reading.
    """
    import datetime as _dt
    import time as _time
    rt = get_runtime()
    cal = rt.category_calibration

    # Per-category insights table.
    categories: dict[str, dict] = {}
    all_cats: set[str] = set()
    all_cats.update(cal.estimation_ratio.keys())
    all_cats.update(cal.contours.keys())
    for (cat, _bucket) in cal.overrun.keys():
        all_cats.add(cat)
    # Also include all canonical-readiness cats so substrate shows its
    # «work-ready / social-ready» surface даже без completion data.
    from core.category_readiness import CANONICAL_CATEGORIES
    readiness = getattr(rt, "category_readiness", None)
    if readiness is not None:
        all_cats.update(CANONICAL_CATEGORIES)
    current_chem = rt.loop.state.chem
    for cat in sorted(all_cats):
        entry: dict[str, Any] = {"category": cat}
        stats = cal.estimation_ratio_stats(cat)
        if stats is not None:
            entry["count"] = stats["count"]
            entry["ratio_mean"] = stats["mean_ratio"]
            entry["stdev_log"] = stats["stdev_log"]
        if cat in cal.contours:
            entry["contours"] = dict(cal.contours[cat])
        overrun_by_bucket: dict[str, float] = {}
        for (c, b), rate in cal.overrun.items():
            if c == cat:
                overrun_by_bucket[b] = float(rate)
        if overrun_by_bucket:
            entry["overrun_by_bucket"] = overrun_by_bucket
        # Substrate's readiness ∈ [0, 1] at current chem state (canonical
        # cats only — formula must exist).
        if readiness is not None and cat in CANONICAL_CATEGORIES:
            try:
                entry["readiness"] = readiness.readiness(cat, current_chem)
                entry["readiness_obs_count"] = readiness.observation_count(cat)
            except Exception:
                pass
        categories[cat] = entry

    # 4F counts + timeline. Returns up к 50 most recent 4F entries с phase
    # signature so client can re-sort by similarity к current substrate
    # state (Chunk 8c).
    by_day: dict[str, dict[str, int]] = {}
    recent: list[dict] = []
    now_wall = _time.time()
    for entry in rt.action_log.recent(500):  # cap scan size
        action = entry.action or ""
        if not action.startswith("4f_"):
            continue
        label = action[3:]  # fight / flight / freeze
        day_key = _dt.date.today().isoformat()  # snapshot ALL (sim time)
        day_bucket = by_day.setdefault(day_key, {
            "fight": 0, "flight": 0, "freeze": 0,
        })
        day_bucket[label] = day_bucket.get(label, 0) + 1
        if len(recent) < 50:
            recent.append({
                "label": label,
                "ts": entry.ts,
                "tick": entry.tick,
                "sync_regime": entry.sync_regime,
                "pattern_health": entry.pattern_health,
                "phase_signature": entry.phase_signature,
            })
    # totals across captured entries.
    totals = {"fight": 0, "flight": 0, "freeze": 0}
    for day_counts in by_day.values():
        for lbl, n in day_counts.items():
            totals[lbl] = totals.get(lbl, 0) + n

    # Substrate's 4F narrative — recent meta_reflection nodes (via=4f_journal).
    # Companion paradigm: substrate говорит ОТ себя что замечает за собой
    # после периодического `maybe_reflect_on_4f_patterns` (process/introspection.py).
    narrative: list[dict] = []
    for n in reversed(rt.graph.nodes):  # newest-first
        if n.type != "meta_reflection" or n.scope != "graph":
            continue
        if n.extras.get("via") != "4f_journal":
            continue
        narrative.append({
            "node_id": n.id,
            "text": n.text,
            "created_at": n.created_at,
            "counts": n.extras.get("counts"),
            "regime_tally": n.extras.get("regime_tally"),
            "events_n": n.extras.get("events_n"),
        })
        if len(narrative) >= 5:
            break

    # Substrate's evening diary — meta_reflection nodes (via=evening_briefing)
    # от `maybe_evening_briefing`. The day's recap, surfaced когда user looks
    # (also posted to chat that evening). Companion paradigm: lives its life.
    day_narrative: list[dict] = []
    for n in reversed(rt.graph.nodes):  # newest-first
        if n.type != "meta_reflection" or n.scope != "graph":
            continue
        if n.extras.get("via") != "evening_briefing":
            continue
        day_narrative.append({
            "node_id": n.id,
            "text": n.text,
            "created_at": n.created_at,
            "date": n.extras.get("date"),
            "named_state": n.extras.get("named_state"),
            "valence_mean": n.extras.get("valence_mean"),
            "completed_count": n.extras.get("completed_count"),
        })
        if len(day_narrative) >= 7:
            break

    # Current substrate phase signature — client uses for similarity sort.
    current_phases: list = []
    try:
        if hasattr(rt.substrate, "timewaves"):
            tw_phases = rt.substrate.timewaves.phases()
            current_phases = list(tw_phases) if tw_phases is not None else []
    except Exception:
        pass

    return jsonify({
        "categories": list(categories.values()),
        "fourf": {
            "totals": totals,
            "by_day": by_day,
            "recent": recent,
            "current_phases": current_phases,
        },
        "narrative": narrative,
        "day_narrative": day_narrative,
    })


@app.route("/api/briefing/morning", methods=["GET"])
def api_briefing_morning():
    """Regime-driven morning briefing (Phase 3f) — which active goals to
    surface, shaped by the substrate's current state. REST → skip;
    FLOW → ambitious; PROTECT/CONFESS → gentle + decompose hints."""
    return jsonify(get_runtime().morning_briefing())


@app.route("/api/briefing/evening", methods=["GET"])
def api_briefing_evening():
    """On-demand evening recap — composes the day's reflection via the LLM from
    today's lived trajectory. Manual call BYPASSES the autonomic time/once/
    sample gates (the hook posts it once per evening); LLM is still required.
    Returns {text, ...meta} or {skip: reason}."""
    import datetime as _dt

    from process.introspection import _evening_recap
    rt = get_runtime()
    try:
        if not rt._llm_active():
            return jsonify({"skip": "llm_inactive"})
    except Exception:
        return jsonify({"skip": "llm_inactive"})
    today_iso = _dt.datetime.now().date().isoformat()
    try:
        days = rt.daily_chem_log.recent(days=1)
    except Exception:
        return jsonify({"skip": "no_day_yet"})
    today = next((d for d in days if d.get("date") == today_iso), None)
    if today is None:
        return jsonify({"skip": "no_day_yet"})
    recap = _evening_recap(rt, today)
    if recap is None:
        return jsonify({"skip": "compose_failed"})
    text, meta = recap
    return jsonify({"text": text, **meta})


@app.route("/api/tools", methods=["GET"])
def api_tools_list():
    """Tool catalog (Phase 3f) — declarative tool descriptors."""
    from process.tools import list_tools
    return jsonify({"tools": list_tools()})


@app.route("/api/tools/pick", methods=["POST"])
def api_tools_pick():
    """Probabilistic tool selection (keyword match + state-affinity).
    Body: {text}. Returns {picked} — the matched tool descriptor, or
    null когда neither keyword nor substrate state suggests one."""
    from process.tools import pick_tool
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    loop_acts = getattr(rt, "_loop_activations", None) if rt else None
    tool = pick_tool(text, loop_activations=loop_acts)
    return jsonify({"picked": tool.to_dict() if tool else None})


@app.route("/api/antenna", methods=["GET"])
def api_antenna():
    """Biological antenna — recent long-period observations (companion's
    outside view).

    Query params:
      - limit: int (default 20)

    Returns: {"items": [...], "buffer_size": N}.
    """
    rt = get_runtime()
    limit = int(request.args.get("limit", 20))
    return jsonify({
        "items": rt.long_period_observer.recent_observations(limit=limit),
        "buffer_size": rt.long_period_observer.buffer_size,
    })


@app.route("/api/resonant", methods=["GET"])
def api_resonant():
    """Phase signature universal — cross-subsystem coherence query.

    Query params:
      - q: optional text — encoded → 8-d probe phases (default = current state)
      - top_k: int (default 10)
      - min_similarity: float (default 0.7)
      - sources: csv list (default = all registered: phase_memory + graph)

    Returns: {"items": [...]} с similarity / kind / text / source / payload.
    """
    rt = get_runtime()
    q = request.args.get("q", "").strip() or None
    top_k = int(request.args.get("top_k", 10))
    min_sim = float(request.args.get("min_similarity", 0.7))
    sources_param = request.args.get("sources", "").strip()
    sources = (
        [s.strip() for s in sources_param.split(",") if s.strip()]
        if sources_param else None
    )
    # signal-event узлы исключены из резонанса у источника
    # (core/wave_bridge.query_action_graph пропускает type=="signal").
    items = rt.find_resonant(
        query_text=q, top_k=top_k,
        sources=sources, min_similarity=min_sim,
    )
    return jsonify({"items": items, "sources": rt.wave_bridge.sources()})


@app.route("/api/analogy", methods=["POST"])
def api_analogy():
    """Tuning fork — substrate explains a concept through the user's OWN
    well-known nodes (a structurally-isomorphic pattern of familiar
    oscillators that reproduces the target's phase portrait).

    Request: {target: str, top_k?: int, lang?: "ru"|"en"}
    Response: {ok, target, forks: [...], explanation?, reason}

    Degrades to forks-only when the LLM is offline, and to empty forks when
    the substrate doesn't yet hold enough of the user's world to bridge.
    """
    rt = get_runtime()
    d = request.get_json(force=True, silent=True) or {}
    target = (d.get("target") or "").strip()
    if not target:
        return jsonify({"ok": False, "error": "missing target"}), 400
    anchor = (d.get("anchor") or "").strip()  # manual domain; empty = auto
    rephrase = bool(d.get("rephrase", False))  # chat «объясни иначе» path
    top_k = max(1, min(8, int(d.get("top_k", 3))))
    lang = (d.get("lang") or "ru").strip()
    from process.analogy import explain_by_analogy
    result = explain_by_analogy(
        rt, target, anchor_text=anchor, top_k=top_k, lang=lang,
        rephrase=rephrase,
    )
    return jsonify({"ok": True, **result})


@app.route("/api/debug/fire_wave_search", methods=["POST"])
def api_debug_fire_wave_search():
    """Diagnostic — synchronously invoke maybe_wave_search, return result.

    Useful для verifying gates pass + identifying silent exception в
    autonomic loop. Bypasses idle gate by faking user_activity_ts.
    """
    from process.wave_search import maybe_wave_search
    rt = get_runtime()
    rt.curiosity.last_user_activity_ts = rt.loop.ts - 1000.0
    nodes_before = len(rt.graph.nodes)
    try:
        maybe_wave_search(rt)
        ok = True
        err = None
    except Exception as e:
        ok = False
        err = str(e)
    nodes_after = len(rt.graph.nodes)
    return jsonify({
        "ok": ok,
        "error": err,
        "nodes_before": nodes_before,
        "nodes_after": nodes_after,
        "new_nodes": nodes_after - nodes_before,
    })


@app.route("/api/debug/fire_analogy_probe", methods=["POST"])
def api_debug_fire_analogy_probe():
    """Diagnostic — force-fire the analogy probe (bypasses cooldown / deficit
    gates) and report the deficit read + chosen tuning forks + posted text.
    Verifies the probe surfaces in the chat feed in the substrate's voice."""
    from process.analogy import detect_deficit, maybe_probe, tuning_fork_for_state
    rt = get_runtime()
    kind, level = detect_deficit(rt)
    forks = tuning_fork_for_state(rt, top_k=3)
    text = None
    try:
        text = maybe_probe(rt, force=True)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e),
                        "deficit": kind, "level": round(level, 3),
                        "forks": forks}), 500
    return jsonify({
        "ok": True,
        "fired": bool(text),
        "deficit": kind,
        "level": round(level, 3),
        "forks": forks,
        "text": text,
    })


@app.route("/api/debug/fire_bridge", methods=["POST"])
def api_debug_fire_bridge():
    """Diagnostic — force-fire the internal analogy bridge. Optional `target`
    plants a recent autonomic thought so the bridge has something to ground.
    Confirms the analogy_bridge node + edges are created and that it stays
    internal (never a chat emission)."""
    from process.analogy import _recent_stuck_target, maybe_bridge
    rt = get_runtime()
    d = request.get_json(force=True, silent=True) or {}
    seed = (d.get("target") or "").strip()
    if seed:
        try:
            rt.text_encoder.to_graph_node(
                rt.graph, seed, node_type="scout_seed", topic="debug",
                confidence=0.5,
            )
        except Exception:
            pass
    target_text, _tid = _recent_stuck_target(rt)
    try:
        nid = maybe_bridge(rt, force=True)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "target": target_text}), 500
    node = rt.graph.get_node(nid) if nid is not None else None
    edges_to_bridge = [
        e for e in rt.graph.get_edges("branched_from") if e[1] == nid
    ]
    return jsonify({
        "ok": True,
        "created": nid is not None,
        "node_id": nid,
        "target": target_text,
        "bridge_text": (node.text if node else None),
        "edges_to_bridge": edges_to_bridge,
    })


@app.route("/api/debug/fire_capacity_forecast", methods=["POST"])
def api_debug_fire_capacity_forecast():
    """Diagnostic — run the capacity forecast over a (rising) contour history and
    report the early warning. Optional `cogload` = a list of samples; default is a
    synthetic rising series (current below threshold, heading over). Emits the
    `capacity_forecast` event so the observe-only surface can be checked."""
    from process.capacity_forecast import forecast_capacity
    rt = get_runtime()
    d = request.get_json(silent=True) or {}
    series = d.get("cogload") or [
        0.30, 0.33, 0.37, 0.41, 0.45, 0.49, 0.52, 0.55, 0.57, 0.58,
    ]
    history = [
        {"phys": 0.2, "affect": 0.2, "cogload": float(v)} for v in series
    ]
    warns = forecast_capacity(history)
    rt._capacity_forecast_latest = (warns[0] if warns else None)  # header reads this
    if warns:
        try:
            rt._emit_event("capacity_forecast", {
                **warns[0], "horizon": 30, "all": warns, "debug": True,
            })
        except Exception:
            pass
    return jsonify({"ok": True, "fired": bool(warns), "warnings": warns})


@app.route("/api/debug/last_llm_prompt", methods=["GET"])
def api_debug_last_llm_prompt():
    """Diagnostic — last LLM system prompt + RAG/wave-line counts.
    For verifying RAG injection efficacy during chat (Igor's audit:
    «substrate's reply не использует corpus»)."""
    rt = get_runtime()
    return jsonify({
        "system_prompt": getattr(rt, "_last_llm_system_prompt", None),
        "wave_lines_count": getattr(rt, "_last_llm_wave_lines_count", 0),
        "rag_lines_count": getattr(rt, "_last_llm_rag_lines_count", 0),
        "llm_params": getattr(rt, "_last_llm_params", None),
    })


@app.route("/api/validate_resonance", methods=["GET"])
def api_validate_resonance():
    """Probe-set diagnostic — run canonical probes against substrate's
    accumulated memory, report per-probe hits + cross-probe stats.

    Quality eyeball check. Empty probes = substrate gap в that topic.
    Future char_encoder cutover gate will extend с ST-vs-char-encoder
    rank correlation.
    """
    from process.validate_resonance import probe_resonance
    rt = get_runtime()
    top_k = max(1, min(20, int(request.args.get("top_k", 5))))
    min_sim = float(request.args.get("min_similarity", 0.3))
    return jsonify(probe_resonance(rt, top_k=top_k, min_similarity=min_sim))


@app.route("/api/resonant/time", methods=["GET"])
def api_resonant_time():
    """Time-keyed recall (Phase 3g) — graph nodes from a similar point in
    the circadian / weekly cycles («оценка динамики»).

    Query params:
      - day: int 0=Mon..6=Sun (optional)
      - hour: float 0..24 (optional)
      - both omitted → the current moment
      - top_k: int (default 10) · min_similarity: float (default 0.6)

    Returns {"items": [...]} ranked by weighted phase_proximity.
    """
    rt = get_runtime()
    day = request.args.get("day")
    hour = request.args.get("hour")
    week_secs = None
    if day is not None and hour is not None:
        try:
            week_secs = (int(day) % 7) * 86400.0 + float(hour) * 3600.0
        except (ValueError, TypeError):
            week_secs = None
    top_k = int(request.args.get("top_k", 10))
    min_sim = float(request.args.get("min_similarity", 0.6))
    items = rt.resonant_at_time(
        week_offset_seconds=week_secs, top_k=top_k, min_similarity=min_sim,
    )
    return jsonify({"items": items})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
