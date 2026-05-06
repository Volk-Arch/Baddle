# Tool picker — implementation план

> Концепция: function-calling вместо ad-hoc classify chain. Single LLM
> call с tool schemas → structured tool selection + transparent UI.
>
> Триггер: bug «Влияние дофамина на серотонин → fastpath_chat (короткий
> ответ)». Heuristic patch стал stop-gap; fundamental fix — collapse 5
> classifier'ов в один schema-driven picker.
>
> Status: **черновик**. Wave ~4-6ч когда appetite. Не блокирует другие
> changes — текущий heuristic покрывает critical path.

---

## Зачем

Сейчас сообщение проходит через **5 разных classifier'ов** последовательно:

1. `chat/commands.py:try_handle` — regex для 6 chat commands («план», «как я»).
2. `process/intent_router._classify_top` — LLM call #1, kind ∈ {task, fact, constraint_event, chat}.
3. `process/intent_router._classify_subtype_*` — LLM call #2, subtype within kind.
4. `io/routes/chat.py:_try_fastpath` — chain of `if-elif` для 4 fastpath handlers (activity/instance/chat/draft).
5. `process/intent_classifier.classify_intent_llm` — LLM call #3, mode ∈ 12 thinking modes.

Плюс gates: `profile_clarify`, `ambiguous`, `_need_inputs`. Дополнительные intercepts.

**Проблемы:**

- **Fragile:** каждый LLM call — single-word answer, easily mis-applied. Substantive topic «Влияние дофамина на серотонин» классифицируется как `chat` → 1-2 предложения вместо deep research.
- **Opaque to user:** юзер не видит **почему** его «исследование» свернулось в «Разговор». Нет confirmation, нет recovery без manual mode picker.
- **Hard to extend:** новый mode = править 3 prompt'а + добавить fastpath branch + update intent_classifier ENUM. Easy to break (sometimes diverge).
- **Multiple LLM calls:** до 3 calls на одно сообщение (kind + subtype + mode). Каждый ~150ms. Сумма ~450ms перед execute.
- **Non-structured args:** LLM возвращает `"task"` как text. Args (topic, options, category) re-extracted regex'ом. Brittle.

**Целевая семантика:**

Single LLM call с function-calling API. LLM получает full tool catalog, выбирает один + extracts structured args. UI показывает chip «Распознано: Исследование» с возможностью смены mode без re-typing.

---

## Что substrate уже даёт

| Primitive | Где | Использование |
|---|---|---|
| Modes registry | [src/substrate/modes.py](../src/substrate/modes.py) | 12 modes с `name` + `renderer_style`. Reusable as tool catalog source. |
| `execute(mode_id, message, ...)` | [src/process/assistant_exec.py:1491](../src/process/assistant_exec.py:1491) | Single dispatcher по mode_id → правильный handler. Tool dispatch reuse. |
| Fastpath handlers | [src/io/routes/chat.py:241-403](../src/io/routes/chat.py:241) | `_fastpath_activity`, `_fastpath_instance`, `_fastpath_chat`, `_fastpath_draft`. Reusable as tool dispatchers. |
| Chat commands handlers | [src/chat/commands.py](../src/chat/commands.py) | 6 `_card_*` functions с self-contained card responses. Reusable. |
| LLM API endpoint | [src/llm/api_backend.py](../src/llm/api_backend.py) | OpenAI-compatible, поддерживает `function_call` / `tools` параметр. |
| Mode metadata | `get_mode(id)` | name/description/renderer_style — basis для tool description. |
| RGK chem context | `rgk.project()` | freq_hint (short/long_wave) можно inject в LLM prompt для resonance. |

## Чего нет

| Gap | Решение |
|---|---|
| Tool schema registry | New `src/process/tool_picker/schemas.py` — JSON list of tool descriptors (~25 tools). Single source. |
| Single-call picker function | New `src/process/tool_picker/picker.py:pick_tool(message, ctx) → ToolChoice`. ~100 LOC. |
| Dispatcher mapping tool → handler | New `src/process/tool_picker/dispatch.py:dispatch(tool, args)`. Map tool name → existing function. ~50 LOC. |
| Confirmation chip UI | New card type `tool_choice_chip` в `assistRenderCard` + dropdown picker. ~80 LOC JS. |
| Re-run with forced tool | `/assist` body уже принимает `mode` field — расширить на `tool` field. Migration done. |
| LLM function-calling wrapper | New `src/llm/tools.py:call_with_tools(messages, tools) → ToolCall` через OpenAI tools API. ~50 LOC. |
| Tests for tool picker accuracy | New `tests/test_tool_picker.py` — 30+ messages с expected tool. Acc > 90% target. |

---

## Architecture

```
                    ┌──────────────────────────────────┐
                    │        message от юзера           │
                    └──────────────┬───────────────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │  ToolPicker.pick(message, ctx)   │
                    │                                   │
                    │  • LLM function-call с tool schemas │
                    │  • Inject RGK freq_hint в prompt    │
                    │  • Returns {tool, args, confidence} │
                    └──────────────┬───────────────────┘
                                   │
                                   │ ToolChoice
                                   │
                    ┌──────────────▼───────────────────┐
                    │  Dispatcher.dispatch(choice)      │
                    │                                   │
                    │  Map tool → existing handler:     │
                    │    deep_research → execute_deep   │
                    │    activity_start → start_activity│
                    │    show_plan → _card_plan_today   │
                    │    ...                            │
                    └──────────────┬───────────────────┘
                                   │
                                   │ Response (text, cards, mode_name)
                                   │
                    ┌──────────────▼───────────────────┐
                    │  /assist response + chip:         │
                    │  «🎯 Распознано: Исследование ▾»  │
                    └───────────────────────────────────┘
```

### Tool schema shape

```python
@dataclass
class ToolSchema:
    name: str                    # "deep_research"
    label: str                   # "Исследование" (UI display)
    description: str             # 1-2 sentence, что делает + когда выбирать
    examples: list[str]          # 3-5 sample messages
    args: dict[str, ArgSpec]     # {"topic": ArgSpec(type="string", required=True)}
    handler: str                 # "execute_deep" — dispatcher map key
```

### LLM call

OpenAI tools API:
```python
response = api_call(
    messages=[
        {"role": "system", "content": (
            "Выбери tool для обработки сообщения юзера. Если ни один не "
            "подходит идеально — выбирай самый близкий. Args extract из текста."
        )},
        {"role": "user", "content": message},
    ],
    tools=[s.to_openai_tool() for s in TOOL_SCHEMAS],
    tool_choice="required",
    temperature=0.0,
)

choice = parse_tool_call(response)
# ToolChoice(tool="deep_research", args={"topic": "..."}, confidence=0.85)
```

LLM does single decision с structured output. Args extracted natively.

### Confidence

Function-calling APIs обычно не возвращают confidence per-call. Опции:
- **A.** Always trust выбор LLM (confidence=1.0). Если wrong — UI confirmation позволит switch.
- **B.** Run twice с different temperature, measure agreement (proxy confidence). 2× LLM cost.
- **C.** Logit probabilities (если API exposes) — некоторые backends дают.

Default — **A**. Trust + UI override. Cheaper, simpler.

---

## Tool catalog (initial draft)

~25 tools, organized по семантике:

### Thinking (12 modes — wraps execute_mode)

| Tool | Label | Description (для LLM) |
|---|---|---|
| `deep_research` (horizon) | Исследование | Глубокий разбор темы — brainstorm hypothesis → evidence → synthesis. Для научных вопросов, complex topics, exploration. |
| `dispute` | Дебаты | Сопоставление противоречивых позиций (≥2 тезисов). Для argumentative тем. |
| `tournament` | Турнир | Pairwise comparison N options, выбор winner'а. Для choice between concrete alternatives. |
| `race` | Гонка | Fast pick одного из вариантов без deep eval. Для quick decisions. |
| `bayes` | Bayes | Prior + observations → posterior probability. Для hypothesis testing. |
| `vector` | Вектор | Directional thinking — где curve goes. Для trends, predictions. |
| `scout` | Скаут | Wander tom temporary, no goal. Для idle exploration. |
| `fan` | Веер | Pure brainstorm N ideas без verification. |
| `cascade` | Каскад | Prioritize список tasks. |
| `scales` | Весы | Balance between N dimensions. |
| `pipeline` | Конвейер | Sequence of steps in order. |
| `builder` | Конструктор | Assembly from parts. |

### Activity (3 tools — wraps fastpath)

| Tool | Label | Description |
|---|---|---|
| `activity_start` | Запустить активность | User говорит что начал делать что-то («начал тренировку», «пишу код»). |
| `activity_stop` | Остановить активность | «стоп», «закончил». |
| `activity_instance` | Засчитать привычку | Recurring instance done («сделал зарядку», если есть recurring goal). |

### Drafts (3 tools — wraps intent_confirm)

| Tool | Label | Description |
|---|---|---|
| `goal_draft` | Создать цель | User wants new one-shot goal («хочу выучить X», «хочу написать Y»). |
| `recurring_draft` | Создать привычку | New recurring habit («делать X каждый день»). |
| `constraint_draft` | Создать ограничение | New constraint («не есть Y», «избегать Z»). |

### Commands (6 tools — wraps chat/commands.py)

| Tool | Label | Description |
|---|---|---|
| `show_status` | Показать состояние | «как я», «состояние». Returns capacity/chem/active task snapshot. |
| `show_plan` | Показать план | «план», «что сегодня». |
| `show_food_history` | Показать историю еды | «что я ел», «еда за неделю». |
| `open_checkin` | Открыть check-in | «check-in», «проверка». |
| `show_help` | Показать команды | «help», «команды». |
| `record_constraint_violation` | Зафиксировать нарушение | «съел сладкое когда обещал не». |

### Misc

| Tool | Label | Description |
|---|---|---|
| `small_talk` | Свободное общение | Только короткий small-talk: «привет», «как дела», «спасибо», смайл. Substantive вопросы — НЕ small_talk. |
| `clarify` | Уточнить | Если message слишком короткое/неоднозначное чтобы выбрать tool — задать clarifying question. |

**Size:** ~26 tools. OpenAI function-calling легко handles ≤50.

---

## Confirmation UI

После tool dispatch frontend получает response + meta:
```json
{
  "text": "...",
  "cards": [...],
  "tool_choice": {
    "tool": "deep_research",
    "label": "Исследование",
    "confidence": 0.85
  }
}
```

В chat над response card рендерится chip:
```
[🎯 Распознано: Исследование · сменить ▾]
```

Click → dropdown со всеми tools (grouped: Mышление / Активности / Команды / Other). User picks → POST `/assist` повторно с forced `tool` field. Old response remove (или mark «replaced»).

Layout:
- Chip перед основным response card — visible context.
- Dropdown — full tool list с label + description on hover.
- «Сменить» — keyboard shortcut (например Ctrl+M).

---

## Migration plan (phased)

### Phase 1 — Skeleton (~1ч)

- New module `src/process/tool_picker/`:
  - `schemas.py` — list[ToolSchema], ~26 entries.
  - `picker.py:pick_tool(message, ctx) → ToolChoice` (LLM call wrapper).
  - `dispatch.py:dispatch(choice, message, ctx) → response_dict` — map tool to existing handler functions.
- New `src/llm/tools.py:call_with_tools(messages, tools, **kw)` — OpenAI tools API wrapper.
- Tests: `tests/test_tool_picker.py` skeleton (no real LLM calls, mocked).

### Phase 2 — Backend integration (~1.5ч)

- `/assist` endpoint: shadow mode — both old chain AND ToolPicker run, log diff в `data/tool_picker_audit.jsonl`. **Old chain still drives response** (no behavior change).
- Add `tool` field в request body. Если set — bypass picker, dispatch directly.
- Frontend: на response с `tool_choice` field — render chip.

### Phase 3 — Confirmation UI (~1ч)

- New card type `tool_choice_chip` в `assistRenderCard`.
- Dropdown picker — modal или inline.
- POST /assist with `tool: <chosen>` re-run logic.

### Phase 4 — Cutover (~1ч)

- Read audit jsonl; if ToolPicker accuracy > 90% on real messages — switch primary path.
- Old chain (`_classify_top`, `_classify_subtype_*`, `_try_fastpath`, `classify_intent_llm`) → fallback only if ToolPicker fails (LM offline).
- Clarify gate, profile_clarify gate, ambiguous gate — теперь surface как `clarify` tool selection (если applicable).

### Phase 5 — Cleanup (~30 мин)

- Drop old classify chain functions если ToolPicker stable 1+ week.
- Update `chat/commands.py:try_handle` — keep regex prefilter as fast deterministic shortcut (faster than LLM round-trip), но routes теперь через ToolPicker dispatch.
- Drop `intent_router.py` целиком (collapsed в picker).

**Total:** ~4-5ч full migration, phased — каждый phase shippable в isolation.

---

## Validation

### Accuracy test set

`tests/test_tool_picker.py`:
```python
EXPECTED_TOOLS = [
    ("Влияние дофамина на серотонин", "deep_research"),
    ("React vs Vue для нового проекта", "tournament"),
    ("Как разбить задачу X на шаги", "pipeline"),
    ("Хочу научиться играть на гитаре", "goal_draft"),
    ("Делать зарядку каждое утро", "recurring_draft"),
    ("Не есть сладкого", "constraint_draft"),
    ("Начал тренировку", "activity_start"),
    ("Сделал зарядку", "activity_instance"),
    ("Стоп", "activity_stop"),
    ("Привет", "small_talk"),
    ("Спасибо", "small_talk"),
    ("Как я?", "show_status"),
    ("Что у меня сегодня", "show_plan"),
    ...
]
```

Run `pick_tool(msg)` для каждого, assert tool == expected. Target: ≥90% accuracy on 30+ samples.

### Live shadow audit

Phase 2 logs `{message, old_tool, new_tool, agreement}` в `data/tool_picker_audit.jsonl`. После 100+ real messages — check agreement rate. Disagreements = LLM mis-classify cases, добавить в test set.

### Latency

Sub-300ms per pick (single LLM call с tools). Старая chain была ~450ms (3 calls). Win ~30%.

---

## Open questions

### #1 LLM model support

Function-calling supported в OpenAI API + Anthropic + most local llama.cpp builds (через `tools` param). Need verify Игорь's local model (Qwen3-8B) supports — если нет, fallback на «structured output» через JSON schema in prompt.

**Block:** test Qwen3 + LM Studio config.

### #2 Confidence без native support

Function-calling redko возвращает confidence. Options:
- (A) Trust выбор + UI override.
- (B) Self-eval prompt: LLM rates own choice 0-1.
- (C) Multi-shot (2-3 calls) + agreement.

Default A. Если accuracy < 80% — try B.

### #3 Args extraction для multi-arg tools

`tournament` нужен `options: [str, str, ...]`. LLM должен extract список. OpenAI function-calling может — JSON array argument. Если ломает — fallback regex `_parse_options` в dispatcher.

### #4 Profile_clarify integration

Сейчас profile_clarify gate intercept'ит execute_mode когда detected_category и profile.X пустой. Где этот gate в новой архитектуре?

Опции:
- (A) Pre-tool: separate gate runs **до** ToolPicker. If matches — return profile_clarify response. Tool selection skipped.
- (B) As tool: `profile_clarify` — отдельный tool. LLM выбирает если category empty.

(A) проще — keep existing gate logic.

### #5 Ambiguous handling

Сейчас confidence < 0.4 → clarify card. С function-calling no native confidence. Options:
- (A) `clarify` tool в catalog — LLM picks если message слишком короткое.
- (B) Heuristic: word_count < 3 → force clarify before ToolPicker.

### #6 Cache

Текущий intent_router имеет 5-min TTL cache. ToolPicker too should cache — same message → same tool. Schema cache key = message normalized. ~50 LOC.

---

## Подсказки реализации

- **Schema generation:** modes уже имеют name + description в `substrate/modes.py`. Generate ToolSchema'и автоматически из modes registry — не дублировать.
- **Tool name convention:** `snake_case`, английское. Label — RU human-readable.
- **Examples в schema:** 3-5 short, varied. Помогает LLM choose correctly.
- **Description tone:** «когда выбирать», не «что делает». LLM picking, не execute.
- **Single source of truth:** все tool definitions в `schemas.py`. Adding tool = adding entry. Frontend dropdown auto-generates через GET `/tools/list`.

---

## Не делается

- **Tool chains** (compose multiple tools) — overkill для текущего use. Single tool per message.
- **Stateful tools** (memory across messages) — текущие handlers stateless. Keep.
- **Validation hooks** на args (e.g. category whitelist) — handler собственно валидирует.

---

## Когда брать

- Heuristic patch текущий (e35f94c) удерживает critical bug. Нет немедленного давления.
- Естественный момент — после landing другой active wave (W17 frontend split, wave-overlay groups).
- Pilot можно сделать в ~отрезок 2-3ч (Phase 1+2 без UI), если хочется immediate проверки concept.

**Блок:** verify Qwen3-8B function-calling (Open Q #1).
