"""Chat routes — /assist + /assist/{state,feedback,camera,status,history,
prime-directive,bookmark} + /assist/chat/{history,append,clear} (W14.6c).

Main entry point /assist + classify_intent_llm (LLM mode/intent classifier
with cache) + 4 fastpath helpers (activity/instance/chat/draft через
intent_router). Cognitive loop control routes (/loop/{start,stop,status})
тоже здесь — добавляются через `add_url_rule` (не decorator), но это
canonical chat-frontend control surface.
"""
import logging
import time

from flask import request, jsonify, render_template

from . import assistant_bp
from ..state import (
    _detect_category, _save_state, _log_decision,
    _capacity_reason_text, _get_context, _response_for_mode,
)

log = logging.getLogger(__name__)

# Feedback → pseudo-distance для neurochem EMA. См. /assist/feedback docstring.
# accepted = низкое d (модель угадала); rejected = высокое d (промах).
D_CONFIRM = 0.2
D_SURPRISE = 0.8

# Late imports inside routes для lazy loading + circular avoidance:
# from ...modes import get_mode  (через _response_for_mode)
# from ...sensors.manager import get_manager as get_hrv_manager (через state.py)
# from ...process.cognitive_loop import get_cognitive_loop
# from ...process.assistant_exec import execute as execute_mode
from ...process.cognitive_loop import get_cognitive_loop
from ...process.assistant_exec import execute as execute_mode
from ...llm.prompts import NO_THINK


@assistant_bp.route("/tools/list", methods=["GET"])
def list_tools():
    """Tool catalog для UI override dropdown + per-tool form rendering.

    Returns:
      {
        "tools": [
          {"name": "deep_research", "label": "Исследование",
           "description": "...", "category": "thinking",
           "examples": ["...", "..."],
           "args_schema": [
             {"name": "topic", "label": "Тема", "type": "textarea",
              "required": true, "placeholder": "..."}, ...
           ]},
          ...
        ],
        "categories": ["command", "activity", "draft", "thinking", "misc"],
      }
    """
    from ...process.tool_picker import TOOLS
    def _field_dict(f):
        d = {"name": f.name, "label": f.label, "type": f.type,
             "required": f.required, "placeholder": f.placeholder}
        if f.min_items: d["min_items"] = f.min_items
        if f.default is not None: d["default"] = f.default
        if f.options: d["options"] = list(f.options)
        if f.min_value is not None: d["min_value"] = f.min_value
        if f.max_value is not None: d["max_value"] = f.max_value
        if f.step is not None: d["step"] = f.step
        return d
    return jsonify({
        "tools": [{
            "name": t.name, "label": t.label,
            "description": t.description, "category": t.category,
            "examples": list(t.examples[:3]),
            "args_schema": [_field_dict(f) for f in t.args_schema],
        } for t in TOOLS],
        "categories": sorted({t.category for t in TOOLS}),
    })


def _tool_choice_envelope(choice) -> dict:
    """Serialize ToolChoice → JSON-friendly dict для frontend tool-choice chip.

    Frontend читает это поле для рендеринга «Распознано: X · сменить ▾» chip
    над response. Click → dropdown override → POST /assist с `tool=name`.
    """
    schema = choice.schema
    return {
        "tool": choice.tool,
        "label": schema.label,
        "category": schema.category,
        "confidence": round(float(choice.confidence), 2),
        "matched": choice.matched,
    }


# ── Main /assist endpoint ──────────────────────────────────────────────
# History (W19, todo-22): classify_intent_llm + _classify_cache_* + 4
# fastpath_* handlers + _try_fastpath dispatcher dropped — заменены единым
# tool_picker (см. src/process/tool_picker/). Picker делает one LLM call с
# tool catalog в prompt, dispatcher вызывает existing handlers напрямую.

@assistant_bp.route("/assist", methods=["POST"])
def assist():
    """Single entry point for chat interface.

    Request:
      {"message": "what should I eat?", "lang": "ru"}

    Response:
      {
        "text": "...",
        "mode": "tournament",
        "mode_name": "Выбор",
        "energy": {...},
        "hrv": {...},
        "actions": [...],   # suggested next steps
        "graph_updated": bool
      }
    """
    d = request.get_json(force=True)
    message = d.get("message", "").strip()
    lang = d.get("lang", "ru")

    if not message:
        return jsonify({"error": "empty message"})

    # Phase 1 wave_engine observability — feed user message в parallel
    # resonator. Read-only, не влияет на decisions. Failures graceful (logged).
    # См. planning/roadmap.md § 🌊 Wave engine.
    try:
        from ...wave_engine.bridge import WaveBridge
        WaveBridge.get().observe_user_message(message)
    except Exception as _wave_e:
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "wave_engine observe failed: %s", _wave_e,
        )

    # Phase 3' wave proxy — wave first-responder для select message classes
    # (memory recall queries сейчас, state queries / emotional check-ins
    # позже). Если wave handles — return early без LLM. Иначе graceful
    # passthrough к chat-commands → tool_picker → LLM.
    try:
        from ...wave_engine.bridge import WaveBridge
        wave_res = WaveBridge.get().try_handle(message, lang=lang)
        if wave_res is not None:
            from ...substrate.rgk import get_global_rgk
            get_global_rgk().u_register_input()
            ctx = _get_context()
            wave_res.setdefault("capacity", ctx.get("capacity"))
            wave_res.setdefault("hrv", ctx.get("hrv"))
            wave_res.setdefault("warnings", [])
            wave_res.setdefault("lang", lang)
            wave_res.setdefault("message_echo", message)
            wave_res.setdefault("api_offline", False)
            state = ctx["state"]
            _log_decision(state, kind="wave_proxy",
                          meta={"role": wave_res.get("chat_command"),
                                "message": message[:200]})
            _save_state(state)
            # Wave observes own response (proxy pattern still applies)
            try:
                resp_text = wave_res.get("text") or wave_res.get("intro") or ""
                if resp_text:
                    WaveBridge.get().observe_assistant_response(
                        resp_text,
                        metadata={'path': 'wave_proxy',
                                  'role': wave_res.get("chat_command")},
                    )
            except Exception as _e:
                log.debug(f"[/assist] wave proxy self-observe failed: {_e}")
            return jsonify(wave_res)
    except Exception as _wp_e:
        log.warning(f"[/assist] wave proxy failed: {_wp_e}")

    # Deterministic chat-commands prefilter: «как я?», «запусти код», «план»,
    # «что я ел» — обрабатываем локально без LLM. Экономит токены и даёт
    # мгновенный UX. Если ни один паттерн не матчится — продолжаем как обычно.
    try:
        from ...chat.commands import try_handle
        cmd_res = try_handle(message, lang=lang)
        if cmd_res is not None:
            # Минимальный engagement-ping — РГК видит что юзер активен
            from ...substrate.rgk import get_global_rgk
            get_global_rgk().u_register_input()
            # Привязываем capacity+hrv к ответу (UI ожидает эти поля)
            ctx = _get_context()
            cmd_res.setdefault("capacity", ctx.get("capacity"))
            cmd_res.setdefault("hrv", ctx.get("hrv"))
            cmd_res.setdefault("warnings", [])
            cmd_res.setdefault("lang", lang)
            cmd_res.setdefault("message_echo", message)
            cmd_res.setdefault("api_offline", False)
            # Логируем в state_graph (не-LLM action)
            state = ctx["state"]
            _log_decision(state, kind="chat_command",
                          meta={"command": cmd_res.get("chat_command"),
                                "message": message[:200]})
            _save_state(state)
            # Wave engine observes assistant response (proxy pattern)
            try:
                resp_text = cmd_res.get("text") or cmd_res.get("intro") or ""
                if resp_text:
                    from ...wave_engine.bridge import WaveBridge
                    WaveBridge.get().observe_assistant_response(
                        resp_text,
                        metadata={'path': 'chat_command',
                                  'command': cmd_res.get("chat_command")},
                    )
            except Exception as _wave_e:
                log.warning(f"[/assist] wave assistant observe failed: {_wave_e}")
            return jsonify(cmd_res)
    except Exception as e:
        log.warning(f"[/assist] chat-command prefilter failed: {e}")

    # ── Tool picker — single LLM call с tool catalog в prompt ───────────
    # Replaces 5-step ad-hoc chain (intent_router._classify_top +
    # _classify_subtype_* + _try_fastpath + classify_intent_llm). См.
    # src/process/tool_picker/.
    #
    # Picker возвращает ToolChoice(tool=name). Branching:
    #   • category != 'thinking' → dispatch.dispatch() short-circuit + return.
    #   • category == 'thinking' → derive mode_id, fall к execute_mode flow
    #     (preserves profile_clarify gate, ambiguous handling, RAG).
    from ...process.tool_picker import pick_tool, dispatch as _picker_dispatch
    from ...process.tool_picker.schemas import ToolChoice, get_tool

    _FORCED_MODE_TO_TOOL = {
        "horizon": "deep_research", "dialectic": "dispute",
        "tournament": "tournament", "race": "race", "bayes": "bayes",
        "vector": "vector", "scout": "scout", "fan": "fan",
        "cascade": "cascade", "scales": "scales",
        "pipeline": "pipeline", "builder": "builder",
    }
    forced = (d.get("mode") or d.get("tool") or "").strip()
    choice: ToolChoice | None = None
    if forced:
        forced_tool = _FORCED_MODE_TO_TOOL.get(forced, forced)
        try:
            get_tool(forced_tool)  # validates
            choice = ToolChoice(tool=forced_tool, confidence=1.0,
                                 matched="forced", raw_message=message)
        except KeyError:
            log.debug(f"[/assist] forced tool/mode '{forced}' unknown — fall to picker")
    if choice is None:
        try:
            choice = pick_tool(message, lang=lang)
        except Exception as e:
            log.warning(f"[/assist] tool_picker failed: {e}")
            choice = ToolChoice(tool="chat", confidence=0.0,
                                 matched="picker_error", raw_message=message)

    # ── Preview branch: thinking tool без forced и без args → form first ──
    # Q1+Q2 (todo-22): тяжёлые thinking modes (deep_research / dispute /
    # tournament / etc) не auto-execute сразу — picker возвращает chip +
    # form. Юзер заполняет (или принимает prefilled) → submit с tool=X +
    # message=assembled → /assist forced execute. Решает «авто-распознал и
    # запустил тяжёлый mode который оказался не тот» trade-off.
    args_provided = bool(d.get("args"))   # form submitted
    is_preview = (
        choice.schema.category == "thinking"
        and choice.matched != "forced"
        and not args_provided
        and choice.schema.args_schema   # tool имеет form
    )
    if is_preview:
        from ...process.tool_picker import prefill_args
        ctx_full = _get_context()
        prefill = prefill_args(choice.tool, message)
        # Engagement ping
        from ...substrate.rgk import get_global_rgk
        get_global_rgk().u_register_input()
        state = ctx_full["state"]
        _log_decision(state, kind="picker_preview",
                       meta={"tool": choice.tool, "matched": choice.matched,
                              "message": message[:200]})
        _save_state(state)
        return jsonify({
            "text": "",
            "mode": "preview",
            "mode_name": "Распознано",
            "message_echo": message,
            "cards": [],
            "steps": [],
            "capacity": ctx_full.get("capacity"),
            "hrv": ctx_full.get("hrv"),
            "warnings": [],
            "lang": lang,
            "graph_updated": False,
            "api_offline": False,
            "tool_choice": _tool_choice_envelope(choice),
            "awaiting_args": True,
            "args_prefilled": prefill,
        })

    # Forced thinking tool с args — assemble structured message, execute_mode
    # парсит как обычно (existing per-mode parsers reused).
    if args_provided and choice.schema.category == "thinking":
        from ...process.tool_picker import assemble_message
        assembled = assemble_message(choice.tool, d.get("args") or {},
                                       fallback=message)
        if assembled:
            message = assembled

    # Short-circuit: non-thinking tools полностью обрабатываются picker
    # dispatcher'ом (commands / activity events / drafts / chat / clarify /
    # small_talk). Не нужны profile_clarify gate, RAG, execute_mode flow.
    if choice.schema.category != "thinking":
        try:
            ctx_full = _get_context()
            picker_ctx = {"lang": lang}
            resp = _picker_dispatch(choice, picker_ctx)
            resp.setdefault("capacity", ctx_full.get("capacity"))
            resp.setdefault("hrv", ctx_full.get("hrv"))
            resp.setdefault("warnings", [])
            resp.setdefault("lang", lang)
            resp.setdefault("message_echo", message)
            resp.setdefault("api_offline", False)
            resp.setdefault("graph_updated", False)
            resp["tool_choice"] = _tool_choice_envelope(choice)
            # Engagement ping (без него RGK не видит что юзер активен).
            from ...substrate.rgk import get_global_rgk
            get_global_rgk().u_register_input()
            # State logging
            state = ctx_full["state"]
            _log_decision(state, kind=f"picker_{choice.schema.category}",
                           meta={"tool": choice.tool,
                                  "matched": choice.matched,
                                  "message": message[:200]})
            _save_state(state)
            return jsonify(resp)
        except Exception as e:
            log.warning(f"[/assist] picker short-circuit failed for "
                        f"tool={choice.tool}: {e}")
            # Falls through к thinking flow (graceful degrade).
    # ── конец picker prefilter ─────────────────────────────────────────

    # Inject NE spike — user engagement = Horizon takes budget from DMN.
    # 0.4 здесь vs 0.3 в /graph/assist — user-initiated chat ярче активирует
    # внимание, чем background dialogical loop (intentional).
    from ...substrate.horizon import get_global_state
    from ...substrate.rgk import get_global_rgk
    cs = get_global_state()
    cs.inject_ne(0.4)

    # User signal: timestamp + мягкий engagement-feeder в dopamine (0.65 EMA).
    # Без него dopamine юзера не менялся бы вообще между click-feedback'ами,
    # что делает sync_error статичным (было видно в «метрики не меняются»).
    rgk = get_global_rgk()
    rgk.u_register_input()
    rgk.u_engage()

    ctx = _get_context()
    state, hrv_state = ctx["state"], ctx["hrv"]
    capacity = ctx.get("capacity") or {}
    rgk.u_energy(state.get("decisions_today", 0))

    # Build state hint for classifier (brief CognitiveState summary)
    neuro = cs.get_metrics().get("neurochem", {})
    state_hint = (f"state={cs.state} "
                  f"NE={neuro.get('norepinephrine', 0):.2f} "
                  f"DA={neuro.get('dopamine', 0):.2f} "
                  f"S={neuro.get('serotonin', 0):.2f} "
                  f"burnout={neuro.get('burnout', 0):.2f}")

    # Profile-aware: detect category → pull profile constraints/preferences
    from ...storage.user_profile import profile_summary_for_prompt, is_category_empty, load_profile
    detected_category = _detect_category(message)
    _user_profile = load_profile()
    # Relevance-фильтр: `query=message` отбрасывает preferences далёкие
    # от текущего вопроса (`distinct(query_emb, pref_emb) > 0.7`). Чинит
    # кейс «спросил про рыбный суп → инжектнулось preference 'сладкое'».
    # Constraints (аллергии) не фильтруются — они нужны всегда когда
    # категория активна. Safe-degrade: при ошибке API ведёт себя без гейта.
    profile_hint = (profile_summary_for_prompt([detected_category], lang=lang,
                                                profile=_user_profile,
                                                query=message)
                    if detected_category else "")

    # Recurring/constraint context: активные вечные цели и ограничения
    # из goals_store. LLM видит текущий прогресс и учитывает при ответе.
    # Пример: юзер спрашивает «что поесть» — в промпте видит
    # «привычка: покушать 3 раза (1/3 сегодня)» + «ограничение: не орехи».
    try:
        from ...storage.recurring import build_active_context_summary
        recurring_ctx = build_active_context_summary()
        if recurring_ctx:
            profile_hint = (profile_hint + "\n" + recurring_ctx).strip()
    except Exception as _e:
        log.debug(f"[assist] recurring context failed: {_e}")

    # Solved archive RAG: если юзер уже решал похожее — подтягиваем
    # synthesis. Это даёт continuity между сессиями: «2 недели назад ты
    # решил похожее вопросом X, ответ был Y».
    similar_past = []
    try:
        from ...memory.solved_archive import find_similar_solved
        similar_past = find_similar_solved(message, top_k=2, min_similarity=0.6)
        if similar_past:
            rag_lines = ["Похожие решённые раньше задачи (для контекста):"]
            for s in similar_past:
                synth = (s.get("final_synthesis") or "")[:200]
                rag_lines.append(f"  — «{s['goal_text'][:80]}» "
                                 f"(sim {s['similarity']:.2f}): {synth}")
            profile_hint = (profile_hint + "\n" + "\n".join(rag_lines)).strip()
    except Exception as _e:
        log.debug(f"[assist] solved archive RAG failed: {_e}")

    # Recent context from state_graph (last 3 user-initiated actions)
    context_parts = []
    try:
        from ...memory.state_graph import get_state_graph
        sg = get_state_graph()
        recent = [e for e in sg.tail(10) if e.get("user_initiated")][-3:]
        for e in recent:
            context_parts.append(e.get("reason", "")[:60])
    except Exception as e:
        log.debug(f"[recent_briefing] state_graph parse failed: {e}")
    context = " | ".join(context_parts)

    # ── Resolve mode_id из tool picker output (не делаем второй LLM call) ──
    # picker выбрал thinking-tool ранее (см. блок выше). Mapping `tool → mode_id`
    # совпадает с execute_mode'ами (некоторые имена 1:1, некоторые отличаются:
    # deep_research↔horizon, dispute↔dialectic).
    _THINKING_TOOL_TO_MODE = {
        "deep_research": "horizon", "dispute": "dialectic",
        "tournament": "tournament", "race": "race", "bayes": "bayes",
        "vector": "vector", "scout": "scout", "fan": "fan",
        "cascade": "cascade", "scales": "scales",
        "pipeline": "pipeline", "builder": "builder",
    }
    forced_active = (choice.matched == "forced")
    mode_id = _THINKING_TOOL_TO_MODE.get(choice.tool, "free")
    intent = "direct"      # picker не делает intent disambiguation —
    confidence = choice.confidence  # confidence из picker (либо 1.0 forced, либо ~0.85 LLM, либо 0.0 fallback)
    classification = {"mode": mode_id, "intent": intent,
                      "confidence": confidence,
                      "source": "tool_picker" if not forced_active else "forced",
                      "tool": choice.tool}
    response = _response_for_mode(mode_id, message, lang)
    response = _response_for_mode(mode_id, message, lang)

    # Slice 9 audit fix: continuous pressure gate (≥ OVERLOAD_PRESSURE_HIGH) —
    # same threshold as detect_overloaded_state. Slice 1 missed это место (UI route).
    from ...capacity.cognitive_load import OVERLOAD_PRESSURE_HIGH
    warnings = []
    capacity = ctx.get("capacity") or {}
    pressure = float(capacity.get("pressure", 0.0))
    if pressure >= OVERLOAD_PRESSURE_HIGH:
        reason_ru = _capacity_reason_text(capacity.get("reason"), "ru")
        reason_en = _capacity_reason_text(capacity.get("reason"), "en")
        warnings.append({
            "type": "low_capacity",
            "pressure": round(pressure, 2),
            "reason": capacity.get("reason"),
            "text": f"Capacity pressure {pressure:.0%} — {reason_ru}. Сложные решения лучше отложить." if lang == "ru"
                    else f"Capacity pressure {pressure:.0%} — {reason_en}. Heavy decisions better postponed.",
        })
    if hrv_state and hrv_state.get("coherence") is not None and hrv_state["coherence"] < 0.3:
        warnings.append({
            "type": "low_coherence",
            "text": "Coherence падает — может стоит сделать паузу." if lang == "ru"
                    else "Coherence dropping — consider a break.",
        })

    # Uncertainty-driven profile learning:
    # Если категория распознана, но в профиле по ней пусто — сначала спросим
    # предпочтения/ограничения и **сохраним в profile**, чтобы следующий раз
    # не переспрашивать. Это замыкает цикл: state + profile + goals + info.
    # (Работает и при intent=ambiguous — category keyword match сам по себе
    # уже даёт достаточный сигнал что юзер хочет вопрос именно в этой теме.)
    #
    # Skip gate если юзер явно выбрал mode (forced_active) — он хочет
    # конкретный режим, не profile clarify (видно когда выбирает «исследование»
    # и получает короткий вопрос вместо deep research).
    if (not forced_active and detected_category
            and is_category_empty(detected_category, _user_profile)):
        from ...storage.user_profile import CATEGORY_LABELS_RU
        label = (CATEGORY_LABELS_RU.get(detected_category, detected_category)
                 if lang == "ru" else detected_category)
        if lang == "ru":
            q = (f"Чтобы помочь лучше, мне нужно знать твои предпочтения и "
                 f"ограничения в категории «{label}». Расскажи кратко: что "
                 f"любишь, чего избегаешь?")
        else:
            q = (f"To help better I need to know your preferences and "
                 f"constraints for «{label}». Briefly: what do you like, "
                 f"what do you avoid?")
        _log_decision(state, kind="profile_ask",
                      meta={"category": detected_category, "mode": mode_id,
                            "message": message[:200]})
        _save_state(state)
        return jsonify({
            "text": q, "intro": q, "mode": mode_id,
            "mode_name": "уточнение профиля" if lang == "ru" else "profile clarify",
            "message_echo": message,
            "cards": [{
                "type": "profile_clarify",
                "question": q,
                "category": detected_category,
                "original_message": message,
            }],
            "steps": [f"Категория «{detected_category}» в профиле пустая — спрашиваю"
                      if lang == "ru"
                      else f"Profile for '{detected_category}' empty — asking"],
            "capacity": capacity, "hrv": hrv_state, "warnings": warnings,
            "awaiting_input": True, "graph_updated": False,
            "lang": lang, "intent": intent, "confidence": confidence,
            "profile_category": detected_category,
            "classify_source": classification.get("source"),
            "tool_choice": _tool_choice_envelope(choice),
        })

    # Ambiguous → задать clarifying question вместо полноценного execute
    if intent == "ambiguous" or confidence < 0.4:
        from ...memory.graph_logic import _graph_generate
        if lang == "ru":
            sys_prompt = (NO_THINK + "Пользователь написал короткое/неясное сообщение. "
                          "Задай ОДИН уточняющий вопрос (максимум 20 слов) чтобы понять что он хочет. "
                          "Без вступления. Один вопрос.")
            fallback_q = "Что именно ты хочешь — подумать, сравнить, решить?"
        else:
            sys_prompt = (NO_THINK + "User sent short/ambiguous message. "
                          "Ask ONE clarifying question (max 20 words). No preamble.")
            fallback_q = "What do you want — think, compare, decide?"
        try:
            q_text, _ = _graph_generate(
                [{"role": "system", "content": sys_prompt},
                 {"role": "user", "content": message}],
                max_tokens=60, temp=0.5, top_k=40,
            )
            clarify_q = (q_text or fallback_q).strip().split("\n")[0]
        except Exception:
            clarify_q = fallback_q
        _log_decision(state, kind="assist_clarify",
                      meta={"mode": mode_id, "message": message[:200]})
        _save_state(state)
        return jsonify({
            "text": clarify_q,
            "intro": clarify_q,
            "mode": mode_id,
            "mode_name": "уточнение",
            "message_echo": message,
            "cards": [{"type": "clarify", "question": clarify_q, "prompt_user": True}],
            "steps": [f"Неопределённость (conf={confidence:.2f}) — спрашиваю" if lang == "ru"
                      else f"Ambiguity (conf={confidence:.2f}) — asking back"],
            "capacity": capacity, "hrv": hrv_state, "warnings": warnings,
            "awaiting_input": True, "graph_updated": False,
            "lang": lang, "intent": intent, "confidence": confidence,
            "classify_source": classification.get("source"),
            "tool_choice": _tool_choice_envelope(choice),
        })

    # ── Actually execute the mode (profile_hint injects constraints) ──
    # Graceful degradation: если LM упал на 3 retry — возвращаем
    # user-friendly fallback-карточку вместо 500. state_graph всё равно
    # пишет assist-event с пометкой api_offline.
    api_offline = False
    # Manual continue: UI передаёт prev_session_indices когда юзер нажал
    # «↳ Продолжить» — это расширяет session whitelist synthesis на ноды
    # предыдущего ответа, давая continuity между сообщениями.
    _prev_session_indices = d.get("prev_session_indices")
    if not isinstance(_prev_session_indices, list):
        _prev_session_indices = None
    try:
        exec_result = execute_mode(mode_id, message, lang,
                                    profile_hint=profile_hint,
                                    prev_session_indices=_prev_session_indices)
    except RuntimeError as e:
        api_offline = True
        log.error(f"[/assist] LM offline: {e}")
        if lang == "ru":
            msg = ("⚠ LM offline — не отвечает после 3 попыток. "
                   "Твой запрос я сохранил, верну ответ как только LM восстановится.")
        else:
            msg = ("⚠ LM offline — no response after 3 retries. Saved your "
                   "request, will reply when LM recovers.")
        exec_result = {
            "text": msg,
            "cards": [{
                "type": "lm_offline",
                "message_echo": message,
                "error": str(e)[:200],
                "retry_hint": ("Проверь LM Studio / api_url в Settings" if lang == "ru"
                               else "Check LM Studio / api_url in Settings"),
            }],
            "steps": [],
        }
    response_text = exec_result.get("text") or response["intro"]
    cards = exec_result.get("cards", [])
    steps = exec_result.get("steps", [])

    # Complex goal → inline decompose-suggestion card (после основного ответа)
    if intent == "complex_goal":
        cards = list(cards)
        cards.append({
            "type": "decompose_suggestion",
            "message": message,
            "hint": ("Задача выглядит сложной. Разбить на подзадачи?" if lang == "ru"
                     else "Task looks complex. Split into subtasks?"),
            "cta": "Разбить" if lang == "ru" else "Split",
        })

    # Auto-detect constraint violations: один LLM-скан сообщения юзера
    # против активных constraint-целей. Если есть — добавляем info-карточку
    # юзеру (прозрачность: «я записал нарушение») и пишем в goals.jsonl.
    # Skipped если api_offline или constraints нет.
    violations_found = []
    if not api_offline:
        try:
            from ...storage.recurring import scan_message_for_violations
            violations_found = scan_message_for_violations(message, lang=lang)
        except Exception as _e:
            log.debug(f"[assist] violation scan failed: {_e}")
    if violations_found:
        cards = list(cards)
        v_list = ", ".join(f"«{v['text']}»" for v in violations_found)
        cards.append({
            "type": "constraint_violation",
            "violations": violations_found,
            "text": (f"⚠ Зафиксировал нарушение ограничений: {v_list}"
                     if lang == "ru" else
                     f"⚠ Recorded constraint violation: {v_list}"),
        })

    # Log this interaction
    _log_decision(state, kind="assist",
                  meta={"mode": mode_id, "message": message[:200],
                        "intent": intent, "confidence": confidence})
    _save_state(state)

    # Action Memory: baddle's reply to user — action-нода actor=baddle.
    # user_chat + baddle_reply в хронологическом порядке = conversation
    # timeline в графе. Card-actions (sync_seeking / bridge / suggestion)
    # уже отдельные action-ноды — они не дублируются здесь.
    if response_text:
        from ...memory import workspace
        from ...memory.graph_logic import link_chat_continuation
        br_idx = workspace.record_committed(
            actor="baddle", action_kind="baddle_reply",
            text=response_text[:200], urgency=1.0, accumulate=False,
            extras={"mode": mode_id, "intent": intent,
                     "cards_count": len(cards) if cards else 0},
        )
        if br_idx is not None:
            link_chat_continuation(br_idx)
            # W14.9 lazy LTM recall: low-conf reply → note query на ночь.
            # Assistant сам показал uncertainty («не уверен», «не знаю») —
            # hot path не делает immediate RAG, W14.8 ночью подтянет context.
            try:
                from ...process.detectors import is_low_confidence_reply
                if is_low_confidence_reply(response_text):
                    workspace.add_note_query(br_idx, message,
                                              source="assist_low_conf")
            except Exception as e:
                log.debug(f"[/assist] low-conf note_query failed: {e}")

    # Wave engine observes assistant response (proxy pattern — wave learns
    # от обеих сторон диалога)
    try:
        if response_text:
            from ...wave_engine.bridge import WaveBridge
            WaveBridge.get().observe_assistant_response(
                response_text,
                metadata={'path': 'main_llm', 'mode': mode_id},
            )
    except Exception as _wave_e:
        log.warning(f"[/assist] wave assistant observe failed: {_wave_e}")

    return jsonify({
        "text": response_text,
        "intro": response["intro"],
        "mode": mode_id,
        "mode_name": response["mode_name"],
        "message_echo": message,
        "cards": cards,
        "steps": steps,
        "capacity": capacity,
        "hrv": hrv_state,
        "warnings": warnings,
        "awaiting_input": exec_result.get("awaiting_input", False),
        "graph_updated": len(cards) > 0,
        "lang": lang,
        "intent": intent,
        "confidence": confidence,
        "classify_source": classification.get("source"),
        "tool_choice": _tool_choice_envelope(choice),
        "error": exec_result.get("error"),
        "api_offline": api_offline,
        # Manual continuity: UI сохраняет эти indices и при нажатии
        # «↳ Продолжить» передаёт обратно как prev_session_indices.
        "session_indices": exec_result.get("session_indices") or [],
    })


# ── Status / energy ────────────────────────────────────────────────────

@assistant_bp.route("/assist/status", methods=["GET"])
def assist_status():
    """Current user state — energy, HRV, recent activity."""
    ctx = _get_context()
    state, hrv_state = ctx["state"], ctx["hrv"]
    capacity = ctx.get("capacity") or {}
    return jsonify({
        "capacity": capacity,
        "hrv": hrv_state,
        "total_decisions": state.get("total_decisions", 0),
        "decisions_today": state.get("decisions_today", 0),
        "streaks": state.get("streaks", {}),
        "last_interaction": state.get("last_interaction"),
    })


@assistant_bp.route("/assist/feedback", methods=["POST"])
def assist_feedback():
    """User feedback — converted to pseudo-d and fed into neurochem EMA.

    accepted → D_CONFIRM (low distance = system guessed right, dopamine EMA drifts down)
    rejected → D_SURPRISE (high distance = system was wrong, dopamine spike + freeze accumulator)
    ignored  → no update

    Body: { "feedback": "accepted" | "rejected" | "ignored" }
    """
    from ...substrate.horizon import get_global_state
    d = request.get_json(force=True) or {}
    kind = d.get("feedback", "").strip()
    if kind not in ("accepted", "rejected", "ignored"):
        return jsonify({"error": "invalid feedback"})
    cs = get_global_state()
    # Feedback маппится в d: accepted (модель угадала) → низкое d,
    # rejected (промах) → высокое d, ignored — ничего
    d_map = {"accepted": D_CONFIRM, "rejected": D_SURPRISE, "ignored": None}
    d_val = d_map.get(kind)
    if d_val is not None:
        cs.update_neurochem(d=d_val)
    # Mirror signal into РГК (accept ↑ dopamine, reject ↑ burnout)
    from ...substrate.rgk import get_global_rgk
    get_global_rgk().u_feedback(kind)
    # Wave engine observes feedback — critical signal closing user
    # expectation ↔ outcome loop. Learns which patterns lead к
    # accepted vs rejected responses.
    try:
        from ...wave_engine.bridge import WaveBridge
        WaveBridge.get().observe_user_feedback(kind)
    except Exception as _wave_e:
        log.warning(f"[/assist/feedback] wave observe failed: {_wave_e}")
    # Action Memory: user_accept / user_reject — закрывают открытые
    # baddle-actions (suggestion_*) через `_check_action_outcomes`.
    if kind in ("accepted", "rejected"):
        try:
            from ...memory.graph_logic import record_action
            action_kind = "user_accept" if kind == "accepted" else "user_reject"
            record_action(actor="user", action_kind=action_kind,
                          text=f"User {kind}", context=None)
        except Exception as e:
            log.debug(f"[action-memory] feedback action record failed: {e}")
        # Slice 5c: explicit outcome attribution → currently dominant loop.
        # accepted=+1 (loop helped → boost), rejected=-1 (loop hurt → suppress).
        # Approximation: dominant_loop now ≈ dominant_loop в момент reply emit
        # (typically short timespan между assist response и feedback).
        try:
            from ...process.cognitive_loop import get_cognitive_loop
            dominant = getattr(get_cognitive_loop(),
                                "_latest_dominant_loop", None)
            if dominant:
                outcome = +1.0 if kind == "accepted" else -1.0
                get_global_rgk().attribute_action_outcome(dominant, outcome)
        except Exception as e:
            log.debug(f"[5c] action attribution failed: {e}")
    return jsonify({"ok": True, "neurochem": cs.get_metrics().get("neurochem", {})})


@assistant_bp.route("/assist/camera", methods=["POST"])
def assist_camera():
    """Toggle Camera mode (v8c) — sensory deprivation.

    Body: { "enabled": true/false }
    When enabled, llm_disabled=True: tick works only on existing embeddings,
    no new LLM calls. Useful for reflection + finding hidden patterns in
    what's already there.
    """
    from ...substrate.horizon import get_global_state
    d = request.get_json(force=True) or {}
    enabled = bool(d.get("enabled", False))
    cs = get_global_state()
    cs.llm_disabled = enabled
    return jsonify({"ok": True, "camera": enabled})


@assistant_bp.route("/assist/state", methods=["GET"])
def assist_state():
    """Return full CognitiveState metrics (for UI panel, diagnostics).

    RGK user-side через `user_state` ключ уже включает: dopamine/serotonin/
    norepinephrine/acetylcholine/gaba/balance, burnout, expectation/reality/
    surprise/imbalance (signed prediction error), named_state (Voronoi region).

    `thinking` — что cognitive_loop делает в фоне прямо сейчас (pump /
    elaborate / scout / idle). UI polls этот endpoint и рисует cone-viz
    в соответствии: dual cones для pump, pulse для идей, freeze-overlay и т.д.
    """
    from ...substrate.horizon import get_global_state
    from ...llm.api_backend import get_api_health
    from ...process.cognitive_loop import get_cognitive_loop
    data = get_global_state().get_metrics()
    data["api_health"] = get_api_health()
    try:
        data["thinking"] = get_cognitive_loop().get_thinking()
    except Exception:
        data["thinking"] = {"kind": "idle", "started_at": 0}
    return jsonify(data)


@assistant_bp.route("/assist/history", methods=["GET"])
def assist_history():
    """Time-series из state_graph для UI-дашбордов.

    Query params:
      limit: int (default 50)  — max entries
      kind: str                 — фильтр по action (optional)

    Returns:
      {
        "entries": [
          {ts, sync_error, dopamine, serotonin, norepinephrine, burnout,
           action, mode, user_feedback}
        ],
        "top_rejected_modes": [{mode, count}, ...]  — top-3
      }
    """
    from ...memory.state_graph import get_state_graph
    from datetime import datetime

    try:
        limit = int(request.args.get("limit", 50))
    except ValueError:
        limit = 50
    kind = request.args.get("kind")

    sg = get_state_graph()
    try:
        raw = sg.read_all()
    except Exception:
        raw = []

    if kind:
        raw = [e for e in raw if e.get("action") == kind]
    raw = raw[-limit:]

    out_entries = []
    reject_by_mode: dict = {}
    for e in raw:
        snap = e.get("state_snapshot") or {}
        neuro = snap.get("neurochem") or {}
        ts_iso = e.get("timestamp") or ""
        try:
            ts_epoch = datetime.fromisoformat(
                str(ts_iso).replace("Z", "+00:00")
            ).timestamp()
        except Exception:
            ts_epoch = None
        meta_mode = (e.get("reason") or "").split("[")[1].split("]")[0] if "[" in (e.get("reason") or "") else None
        out_entries.append({
            "ts": ts_epoch,
            "timestamp": ts_iso,
            "sync_error": snap.get("sync_error"),
            "dopamine_gain": neuro.get("dopamine_gain"),
            "serotonin_hysteresis": neuro.get("serotonin_hysteresis"),
            "norepinephrine_aperture": neuro.get("norepinephrine_aperture"),
            "burnout": neuro.get("burnout"),
            "recent_rpe": neuro.get("recent_rpe"),
            "state": snap.get("state"),
            "action": e.get("action"),
            "state_origin": e.get("state_origin"),
            "reason": (e.get("reason") or "")[:80],
            "user_feedback": e.get("user_feedback"),
        })
        if e.get("user_feedback") == "rejected":
            mode = meta_mode or e.get("action") or "?"
            reject_by_mode[mode] = reject_by_mode.get(mode, 0) + 1

    top = sorted(reject_by_mode.items(), key=lambda x: -x[1])[:3]
    top_rejected = [{"mode": m, "count": c} for m, c in top]

    return jsonify({
        "entries": out_entries,
        "top_rejected_modes": top_rejected,
        "count": len(out_entries),
    })


@assistant_bp.route("/assist/prime-directive", methods=["GET"])
def assist_prime_directive():
    """Агрегат sync_error trend из `data/prime_directive.jsonl`.

    Query params:
      window_days: float (optional) — окно аггрегации. Если не задан —
                    весь лог. Например 7 = неделя, 30 = месяц.
      daily: '1' → добавить per-day breakdown (default выключен).

    Returns:
      {
        ok: True,
        count, days_span, first_ts, last_ts,
        mean_sync_error, mean_ema_fast, mean_ema_slow,
        mean_imbalance, mean_silence, mean_conflict,
        trend_slow_delta, trend_verdict,   # last-third minus first-third
        daily?: [{date, count, mean_fast, mean_slow}, ...]
      }

    Валидация через 2 мес use: если `trend_slow_delta` < 0 (mean slow EMA
    упал) — резонансный протокол работает, прайм-директива validates.
    """
    from ...storage.prime_directive import aggregate, daily_bins

    try:
        window_str = request.args.get("window_days", "").strip()
        window_days = float(window_str) if window_str else None
    except Exception:
        window_days = None
    include_daily = request.args.get("daily", "").strip() == "1"

    summary = aggregate(window_days=window_days)
    if include_daily:
        from ...storage.prime_directive import _CHEM_DAILY_FIELDS, _PE_DAILY_FIELDS
        days = int(window_days) if window_days else 30
        summary["daily"] = daily_bins(window_days=days)  # sync EMA fast/slow
        summary["daily_chem"] = daily_bins(window_days=days, fields=_CHEM_DAILY_FIELDS)
        summary["daily_pe"]   = daily_bins(window_days=days, fields=_PE_DAILY_FIELDS)
    return jsonify({"ok": True, **summary})


@assistant_bp.route("/assist/bookmark", methods=["POST"])
def assist_bookmark():
    """Insight bookmark — субъективный «эта мысль повлияла» маркер.

    Action Memory ловит actions/outcomes, episodic memory — nodes, но
    subjective marker отсутствовал. Пользователь жмёт ⭐ → нода в графе
    с типом "insight_bookmark", полным контекстом (capacity_zone,
    mode, balance, frequency_regime, named_state) и опц. session_indices.

    Через год: distinct(query) на insight bookmarks → найти «где сегодня
    случился сдвиг похожий на текущий». Бесплатно для long-term self-research.

    Storage shape (W13 #4 alignment, 2026-04-30):
        record_committed(actor="user", action_kind="insight_bookmark",
                          text, context, extras={"session_indices": [...]})
        → нода type="action", action_kind="insight_bookmark", context=ctx,
        session_indices в extras top-level.

    Body:
        {text: str, session_indices?: list[int]}
    Returns:
        {ok: True, node_id: int, context: dict}
    """
    from ...substrate.rgk import get_global_rgk
    from ...memory.workspace import record_committed

    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400

    # Snapshot текущего контекста — что было в моменте сдвига.
    try:
        r = get_global_rgk()
        us  = r.project("user_state")
        cap = r.project("capacity")
        ns  = r.project("named_state")
        context = {
            "capacity_zone":    cap.get("zone"),
            "frequency_regime": us.get("frequency_regime"),
            "mode_user":        us.get("mode"),
            "balance_user":     us.get("balance"),
            "named_state":      {"key": ns.get("key"), "label": ns.get("label")},
        }
    except Exception as e:
        log.debug(f"[bookmark] context snapshot failed: {e}")
        context = {}

    session_indices = data.get("session_indices") or []
    extras = {"session_indices": list(session_indices)} if session_indices else None

    node_id = record_committed(
        actor="user",
        action_kind="insight_bookmark",
        text=text,
        urgency=1.0,           # explicit user marker = max urgency
        context=context,
        extras=extras,
    )
    if node_id is None:
        return jsonify({"ok": False, "error": "record failed"}), 500

    return jsonify({"ok": True, "node_id": node_id, "context": context})


@assistant_bp.route("/assist/recall", methods=["POST"])
def assist_recall():
    """W14.9 wiring A — explicit user recall (synchronous LTM hit).

    Дневной hot path не делает broad LTM recall (W14.9 lazy queue pattern —
    notes.queries для ночного W14.8 processing). Этот endpoint — единственный
    случай immediate LTM lookup: explicit user request «уточни X в моих
    заметках».

    Body:
        {
            "q": str,                  # query text
            "limit": int = 5,          # max results (cap 20)
            "node_id": int | None,     # optional: attach query как note
                                       #   на committed-ноду (analytics)
        }
    Returns:
        {ok: True, query: str,
         results: [{idx, text, similarity, type, action_kind?, created_at?}, ...]}

    Errors:
        400 если q пустая
        503 если embedding недоступен (camera mode / API down)
    """
    from ...llm.api_backend import api_get_embedding
    from ...memory.graph_logic import _graph
    from ...memory import workspace
    from ...process.night_cycle import _find_similar_ltm

    data = request.get_json(silent=True) or {}
    query = (data.get("q") or "").strip()
    if not query:
        return jsonify({"ok": False, "error": "q required"}), 400

    limit = int(data.get("limit") or 5)
    limit = max(1, min(limit, 20))   # clamp [1, 20]
    node_id = data.get("node_id")

    # Embedding — может fail при camera mode / LLM down
    try:
        q_emb = api_get_embedding(query)
    except Exception as e:
        log.debug(f"[recall] embedding failed: {e}")
        return jsonify({"ok": False, "error": "embedding unavailable"}), 503
    if not q_emb:
        return jsonify({"ok": False, "error": "embedding unavailable"}), 503

    similar = _find_similar_ltm(q_emb, k=limit)
    nodes = _graph.get("nodes") or []
    results: list[dict] = []
    for sim, idx in similar:
        if not (0 <= idx < len(nodes)):
            continue
        node = nodes[idx]
        entry = {
            "idx": int(idx),
            "text": (node.get("text") or "")[:200],
            "similarity": round(float(sim), 4),
            "type": node.get("type"),
        }
        if node.get("action_kind"):
            entry["action_kind"] = node["action_kind"]
        if node.get("created_at"):
            entry["created_at"] = node["created_at"]
        results.append(entry)

    # Optional: attach query как note на источник (для long-term analytics
    # — какие recall'ы юзер делает чаще всего).
    attached = False
    if isinstance(node_id, int):
        attached = workspace.add_note_query(
            int(node_id), query, source="explicit_recall")

    return jsonify({
        "ok": True,
        "query": query,
        "results": results,
        "note_attached": attached,
    })


# Profile routes extracted в src/io/routes/profile.py (W14.6b2).


# Goals routes extracted в src/io/routes/goals.py (W14.6b1).
# /goals/* + /goals/solved/* + _push_event_card helper (используется
# activity/checkin/plans для chat events — W14.6b2 продолжит мигрировать
# через `from ...io.state import _push_event_card`).


# ── Activity log endpoints (ручной ground-truth трекер) ──────────────

# Activity routes extracted в src/io/routes/activity.py (W14.6b3)
# (включая _sync_activity_to_graph helper).
# Plans routes — src/io/routes/plans.py
# Check-ins routes — src/io/routes/checkins.py



# ── Chat history (ранее жил в browser localStorage) ───────────────────
# GET /assist/chat/history — возвращает весь сохранённый список entries.
# POST /assist/chat/append — добавить одну entry (fire-and-forget из JS).
# POST /assist/chat/clear — очистить историю (кнопка «Очистить чат»).

@assistant_bp.route("/assist/chat/history", methods=["GET"])
def assist_chat_history():
    from ...chat.history import load_history
    return jsonify({"entries": load_history()})


@assistant_bp.route("/assist/chat/append", methods=["POST"])
def assist_chat_append():
    from ...chat.history import append_entry
    entry = request.get_json(force=True, silent=True)
    if not isinstance(entry, dict):
        return jsonify({"error": "entry must be object"}), 400
    try:
        append_entry(entry)
        # Adaptive idle + Action Memory: user-сообщение будит циклы +
        # записывается как user_chat action со sentiment. Учитываем role=user.
        if (entry.get("role") or "").lower() == "user":
            try:
                from ...process.cognitive_loop import get_cognitive_loop
                get_cognitive_loop().signal_user_input()
            except Exception:
                pass
            msg_text = str(entry.get("text") or entry.get("content") or "")[:500]
            if msg_text:
                # 1. Sentiment classify (light LLM, cached)
                sentiment = 0.0
                try:
                    from ...process.sentiment import classify_message_sentiment
                    sentiment = classify_message_sentiment(msg_text)
                except Exception as e:
                    log.debug(f"[sentiment] classify failed: {e}")
                # 2. EMA feeders в rgk.user / aux: valence от sentiment,
                # dopamine от самого факта вовлечённости. Вместе дают движение
                # метрик при каждом сообщении, чтобы sync_error был живой.
                try:
                    from ...substrate.rgk import get_global_rgk
                    r = get_global_rgk()
                    r.u_chat(sentiment)
                    r.u_engage()
                except Exception as e:
                    log.debug(f"[sentiment] ema update failed: {e}")
                # 3. user_chat через workspace (W14.2): один path для всего
                # что попадает в граф+chat.
                from ...memory import workspace
                from ...memory.graph_logic import _current_snapshot, link_chat_continuation
                ctx = _current_snapshot()
                ctx["sentiment"] = round(float(sentiment), 3)
                uc_idx = workspace.record_committed(
                    actor="user", action_kind="user_chat",
                    text=msg_text[:200], urgency=1.0, accumulate=False,
                    context=ctx,
                )
                if uc_idx is not None:
                    link_chat_continuation(uc_idx)
        return jsonify({"ok": True})
    except Exception as e:
        log.warning(f"[/assist/chat/append] failed: {e}")
        return jsonify({"error": str(e)}), 500


@assistant_bp.route("/assist/chat/clear", methods=["POST"])
def assist_chat_clear():
    from ...chat.history import clear_history
    removed = clear_history()
    # Также reset alerts polling cursor — иначе следующий /assist/alerts
    # poll возвращает historical workspace alerts (morning_briefing /
    # scout_bridges committed до clear) и frontend re-rendеrит их как
    # cards в очищенный chat.
    try:
        from ...process.cognitive_loop import get_cognitive_loop
        get_cognitive_loop()._last_alerts_poll_ts = time.time()
    except Exception as e:
        log.debug(f"[/assist/chat/clear] reset alerts cursor failed: {e}")
    return jsonify({"ok": True, "removed": removed})



# ── Cognitive loop control ──────────────────────────────────────────────

def _loop_start():
    loop = get_cognitive_loop()
    loop.start()
    return jsonify({"ok": True, "status": loop.get_status()})

def _loop_stop():
    get_cognitive_loop().stop()
    return jsonify({"ok": True})

def _loop_status():
    return jsonify(get_cognitive_loop().get_status())


assistant_bp.add_url_rule("/loop/start",  "loop_start",  _loop_start,  methods=["POST"])
assistant_bp.add_url_rule("/loop/stop",   "loop_stop",   _loop_stop,   methods=["POST"])
assistant_bp.add_url_rule("/loop/status", "loop_status", _loop_status, methods=["GET"])


# ── Wave engine diagnostics (Phase 1 observability) ─────────────────────

def _wave_state():
    """Wave engine state snapshot для diagnostics / monitoring.

    Returns lightweight metrics: tick count, memory entries, recent emissions,
    coherence/distinctness. Без heavy data (no full W matrices).
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        return jsonify(WaveBridge.get().get_state_summary())
    except Exception as e:
        return jsonify({"error": str(e), "initialized": False}), 500


def _wave_save():
    """Manually trigger save of wave_engine state."""
    try:
        from ...wave_engine.bridge import WaveBridge
        WaveBridge.get().save_state()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def _wave_memory():
    """Paginated memory entries для timeline view.

    Query: ?kind=word&since_tick=100&limit=50
    Returns chronological tail (most recent last). Не initializes session
    если wave не использован — returns пустой list.
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        bridge = WaveBridge.get()
        if bridge._session is None:
            return jsonify({"initialized": False, "entries": []})
        entries = bridge._session.memory.entries
        kind = request.args.get("kind")
        since_tick = request.args.get("since_tick", type=int)
        limit = request.args.get("limit", default=100, type=int)
        if kind:
            entries = [e for e in entries if e.kind == kind]
        if since_tick is not None:
            entries = [e for e in entries if e.tick > since_tick]
        # Tail — most recent N
        entries = entries[-max(1, min(limit, 500)):]
        return jsonify({
            "initialized": True,
            "entries": [
                {
                    "tick": e.tick,
                    "word": e.word,
                    "kind": e.kind,
                    "coherence": float(e.coherence),
                    "distinctness": float(e.distinctness),
                    "metadata": e.metadata,
                } for e in entries
            ],
            "total": len(bridge._session.memory.entries),
        })
    except Exception as e:
        return jsonify({"error": str(e), "entries": []}), 500


def _wave_events():
    """Recent emission events feed для events panel.

    Query: ?limit=50
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        bridge = WaveBridge.get()
        if bridge._session is None:
            return jsonify({"initialized": False, "events": []})
        limit = request.args.get("limit", default=50, type=int)
        events = bridge._session.events[-max(1, min(limit, 500)):]
        return jsonify({
            "initialized": True,
            "events": [
                {
                    "tick": e.tick,
                    "kind": e.kind,
                    "note": e.note,
                    "coherence": float(e.coherence),
                    "distinctness": float(e.distinctness),
                } for e in events
            ],
            "total": len(bridge._session.events),
        })
    except Exception as e:
        return jsonify({"error": str(e), "events": []}), 500


def _wave_phases():
    """Current phase distribution + types для polar plot.

    Plus coherence/distinctness histories (sparklines).
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        bridge = WaveBridge.get()
        if bridge._session is None:
            return jsonify({"initialized": False})
        s = bridge._session
        return jsonify({
            "initialized": True,
            "tick": int(s.tick),
            "phases": s.resonator.phases.tolist(),
            "is_excitatory": s.resonator.is_excitatory.tolist(),
            "intrinsic_velocity": s.resonator.intrinsic_velocity.tolist(),
            "coherence_history": list(s.coherence_history[-200:]),
            "distinctness_history": list(s.distinctness_history[-200:]),
        })
    except Exception as e:
        return jsonify({"error": str(e), "initialized": False}), 500


def _wave_w_thumbnail():
    """Downsampled W matrices для heatmap.

    Pools n_units × n_units → 16 × 16 (или меньше если n_units < 16).
    """
    try:
        import numpy as np
        from ...wave_engine.bridge import WaveBridge
        bridge = WaveBridge.get()
        if bridge._session is None:
            return jsonify({"initialized": False})
        W_int = bridge._session.resonator.W_internal
        W_in = bridge._session.resonator.W_in
        n = W_int.shape[0]
        target = min(16, n)
        # Pool only if cleanly divisible
        if n % target == 0 and n > target:
            factor = n // target
            W_int_thumb = W_int.reshape(target, factor, target, factor).mean(axis=(1, 3))
        else:
            W_int_thumb = W_int
        # W_in pooling — rows (n_units) → target, cols (n_channels) keep as-is
        ch = W_in.shape[1]
        if n % target == 0 and n > target:
            factor = n // target
            W_in_thumb = W_in.reshape(target, factor, ch).mean(axis=1)
        else:
            W_in_thumb = W_in
        # Stats для colormap normalization client-side
        return jsonify({
            "initialized": True,
            "W_internal_thumbnail": W_int_thumb.tolist(),
            "W_internal_min": float(W_int.min()),
            "W_internal_max": float(W_int.max()),
            "W_in_thumbnail": W_in_thumb.tolist(),
            "W_in_min": float(W_in.min()),
            "W_in_max": float(W_in.max()),
        })
    except Exception as e:
        return jsonify({"error": str(e), "initialized": False}), 500


def _wave_dashboard():
    """Render wave engine dashboard page."""
    return render_template("wave_dashboard.html", page_title="wave engine")


def _wave_thoughts():
    """Combined snapshot для wave thoughts sub-tab — «что wave думает прямо сейчас».

    В отличие от /wave/state (lightweight diagnostics) — добавляет:
      - continuous_resonance: top-N memory matches к current phases даже
        sub-threshold (z<2σ — что wave «слышит» но не emits)
      - recent_recalls: filtered recall events specifically
      - tod_label: humanized circadian phase (утро/день/вечер/ночь)
      - W matrix norms (Hebbian activity proxy)
    """
    try:
        import math
        import numpy as np
        from ...wave_engine.bridge import WaveBridge
        bridge = WaveBridge.get()
        if bridge._session is None:
            return jsonify({"initialized": False})
        s = bridge._session

        # Continuous resonance — top 5 memory matches к current state,
        # без z>2σ filter. «What wave is currently listening for» —
        # peripheral awareness даже когда no emission fired.
        continuous = []
        if len(s.memory) > 0:
            matches = s.memory.recall(s.resonator.phases, top_k=5)
            for sim, entry in matches:
                meta = entry.metadata or {}
                continuous.append({
                    "word":       entry.word,
                    "kind":       entry.kind,
                    "similarity": round(float(sim), 3),
                    "tick_age":   int(s.tick - entry.tick),
                    "source":     meta.get("source"),
                    "created_at": meta.get("created_at"),
                })

        # Recent emissions — full feed last 10
        recent_events = [
            {"tick": int(e.tick), "kind": e.kind, "note": e.note,
             "coherence": round(float(e.coherence), 3),
             "distinctness": round(float(e.distinctness), 3)}
            for e in s.events[-10:]
        ]

        # Filter recalls specifically — «what's been surfacing»
        recalls = [e for e in s.events if e.kind == "recall"]
        recent_recalls = [
            {"tick": int(e.tick), "note": e.note,
             "coherence": round(float(e.coherence), 3)}
            for e in recalls[-5:]
        ]

        # W matrix Hebbian activity proxy
        w_in_norm = float(np.linalg.norm(s.resonator.W_in))
        w_int_norm = float(np.linalg.norm(s.resonator.W_internal))

        # Time-of-day humanization
        current_circadian = float(s.time_waves.phases()[0])
        hour = (current_circadian / (2 * math.pi)) * 24.0
        hour_int = int(hour) % 24
        if 5 <= hour_int < 12:
            tod_label = f"утро (~{hour_int}ч)"
        elif 12 <= hour_int < 17:
            tod_label = f"день (~{hour_int}ч)"
        elif 17 <= hour_int < 22:
            tod_label = f"вечер (~{hour_int}ч)"
        else:
            tod_label = f"ночь (~{hour_int}ч)"

        last_em = s.last_emission
        return jsonify({
            "initialized":           True,
            "tick":                  int(s.tick),
            "memory_size":           len(s.memory),
            "events_total":          len(s.events),
            "coherence":             round(float(s.resonator.coherence()), 3),
            "distinctness":          round(float(s.resonator.distinctness()), 3),
            "circadian_phase":       round(current_circadian, 3),
            "tod_label":             tod_label,
            "last_emission": ({"tick": int(last_em.tick), "kind": last_em.kind,
                                  "note": last_em.note}
                                  if last_em is not None else None),
            "continuous_resonance":  continuous,
            "recent_events":         recent_events,
            "recent_recalls":        recent_recalls,
            "w_in_norm":             round(w_in_norm, 3),
            "w_internal_norm":       round(w_int_norm, 3),
        })
    except Exception as e:
        return jsonify({"error": str(e), "initialized": False}), 500


def _wave_rollout():
    """Predictive rollout playground — «what if я скажу X?» simulation.

    POST body: {text: str, ticks_after?: int}.
    Snapshot/run/restore — wave simulates processing text + optional silent
    settling phase, returns coherence/distinctness trajectory + final state.
    No mutation на actual session — exploration tool.
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        d = request.get_json(silent=True) or {}
        text = (d.get("text") or "").strip()
        ticks_after = int(d.get("ticks_after", 0))
        # Bounds — prevent absurd rollouts (cost O(text_len + ticks_after))
        ticks_after = max(0, min(ticks_after, 200))
        if not text:
            return jsonify({"error": "empty text"}), 400
        if len(text) > 500:
            return jsonify({"error": "text too long (max 500 chars)"}), 400
        result = WaveBridge.get().simulate(text, ticks_after=ticks_after)
        if "error" in result:
            return jsonify(result), 400
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def _wave_reset():
    """Reset wave session — drop в-memory state, fresh start.

    POST. Equivalent of demo `:forget`. Stops idle loop, drops session,
    next observe_user_message lazy-инитит anew. Saved state на disk
    preserved (`data/wave_state/` not deleted) — restoration via load if
    desired.

    Returns: stats just before reset (memory_entries / events_total / tick).
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        stats = WaveBridge.get().reset_session()
        return jsonify({"ok": True, "pre_reset": stats})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def _wave_spontaneous_trigger():
    """Manually invoke generator.spontaneous() — debug/testing tool.

    POST. Auto-spontaneous fires automatically через process_text/idle_tick;
    this endpoint forces «check now» без waiting for next tick. Useful
    для UI «🌊 ↺ Recall now» button.

    Returns: emission dict если fired, или None если sub-threshold.
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        event = WaveBridge.get().trigger_spontaneous()
        return jsonify({"ok": True, "event": event})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def _wave_idle_start():
    """Start wave idle loop — continuous activation между messages.

    POST body (optional): {hrv: bool} — if true, wire HRV provider от
    sensors.manager. Default false (silent idle ticks).
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        d = request.get_json(silent=True) or {}
        hrv_provider = None
        if d.get("hrv"):
            from ...sensors.manager import get_manager
            mgr = get_manager()
            def _hrv():
                if mgr.is_running:
                    return mgr.get_rr_intervals()
                return None
            hrv_provider = _hrv
        status = WaveBridge.get().start_idle(hrv_provider=hrv_provider)
        return jsonify({"ok": True, "status": status})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def _wave_idle_stop():
    """Stop wave idle loop."""
    try:
        from ...wave_engine.bridge import WaveBridge
        status = WaveBridge.get().stop_idle()
        return jsonify({"ok": True, "status": status})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def _wave_idle_status():
    """Idle loop diagnostics — running, last tick, total ticks, last emission."""
    try:
        from ...wave_engine.bridge import WaveBridge
        return jsonify(WaveBridge.get().get_idle_status())
    except Exception as e:
        return jsonify({"error": str(e), "is_running": False}), 500


def _wave_voluntary():
    """Proactive voluntary messages — wave «говорит» inline в чат.

    Returns recent high-signal emissions (z>3σ recall, emerge focus_lock,
    или strong dissonance) что surface как inline chat messages, не как
    workspace alerts.

    Query: ?since_tick=<int>  (default = oldest in session.events)
           ?z_threshold=<float> (default 3.0 — strong outlier only)

    Architectural difference от reactive proxy:
      - Reactive (Roles 1/4/5): wave answers explicit user query
      - Proactive (this): wave volunteers без trigger, polled by UI

    Frontend polls каждые ~30 sec, prepends новые messages в chat history
    с distinctive marker «🌊».
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        bridge = WaveBridge.get()
        if bridge._session is None:
            return jsonify({"messages": [], "session_tick": 0})
        s = bridge._session
        since_tick = request.args.get("since_tick", type=int) or 0
        try:
            z_threshold = float(request.args.get("z_threshold", 3.0))
        except ValueError:
            z_threshold = 3.0

        # Filter recent emissions: tick > since AND high signal
        # «z=N.NN» в note для recall events — extract numerically
        import re
        candidates = []
        for e in s.events:
            if e.tick <= since_tick:
                continue
            # Strong recall signal — z >= threshold
            if e.kind == "recall":
                m = re.search(r"z=(\d+\.?\d*)", e.note)
                if m and float(m.group(1)) >= z_threshold:
                    candidates.append(e)
            # Acute dissonance — coherence drop > 2σ already gated в generator,
            # voluntary surface only самые сильные. Skip MVP — focus first
            # на recall surfacing, dissonance/focus polish позже.

        messages = []
        for e in candidates[-10:]:  # last 10 high-signal voluntary
            messages.append({
                "tick":         int(e.tick),
                "kind":         e.kind,
                "note":         e.note,
                "coherence":    round(float(e.coherence), 3),
                "marker":       "🌊",
                "text":         f"🌊 {e.note}",  # ready-to-render
            })
        return jsonify({
            "messages":     messages,
            "session_tick": int(s.tick),
            "n_filtered":   len(candidates),
        })
    except Exception as e:
        return jsonify({"messages": [], "error": str(e)}), 500


def _wave_consolidate():
    """Trigger sleep-cycle consolidation manually.

    POST body (optional): {n_replays: int, replay_ticks: int}.
    REM-style offline replay top-K memory entries — Hebbian
    strengthening без external input. Auto-saves state после.
    """
    try:
        from ...wave_engine.bridge import WaveBridge
        d = request.get_json(silent=True) or {}
        n_replays = int(d.get("n_replays", 5))
        replay_ticks = int(d.get("replay_ticks", 20))
        # Bounds — prevent runaway consolidation from accidental call
        n_replays = max(1, min(n_replays, 20))
        replay_ticks = max(1, min(replay_ticks, 100))
        summary = WaveBridge.get().consolidate(
            n_replays=n_replays, replay_ticks=replay_ticks,
        )
        return jsonify({"ok": True, "summary": summary})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


assistant_bp.add_url_rule("/wave/state", "wave_state", _wave_state, methods=["GET"])
assistant_bp.add_url_rule("/wave/save",  "wave_save",  _wave_save,  methods=["POST"])
assistant_bp.add_url_rule("/wave/memory",       "wave_memory",       _wave_memory,       methods=["GET"])
assistant_bp.add_url_rule("/wave/events",       "wave_events",       _wave_events,       methods=["GET"])
assistant_bp.add_url_rule("/wave/phases",       "wave_phases",       _wave_phases,       methods=["GET"])
assistant_bp.add_url_rule("/wave/w_thumbnail",  "wave_w_thumbnail",  _wave_w_thumbnail,  methods=["GET"])
assistant_bp.add_url_rule("/wave/dashboard",    "wave_dashboard",    _wave_dashboard,    methods=["GET"])
assistant_bp.add_url_rule("/wave/consolidate",  "wave_consolidate",  _wave_consolidate,  methods=["POST"])
assistant_bp.add_url_rule("/wave/thoughts",     "wave_thoughts",     _wave_thoughts,     methods=["GET"])
assistant_bp.add_url_rule("/wave/rollout",      "wave_rollout",      _wave_rollout,      methods=["POST"])
assistant_bp.add_url_rule("/wave/reset",        "wave_reset",        _wave_reset,        methods=["POST"])
assistant_bp.add_url_rule("/wave/spontaneous-now", "wave_spontaneous_trigger", _wave_spontaneous_trigger, methods=["POST"])
assistant_bp.add_url_rule("/wave/idle/start",   "wave_idle_start",   _wave_idle_start,   methods=["POST"])
assistant_bp.add_url_rule("/wave/idle/stop",    "wave_idle_stop",    _wave_idle_stop,    methods=["POST"])
assistant_bp.add_url_rule("/wave/idle/status",  "wave_idle_status",  _wave_idle_status,  methods=["GET"])
assistant_bp.add_url_rule("/wave/voluntary",    "wave_voluntary",    _wave_voluntary,    methods=["GET"])