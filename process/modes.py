"""V1-port: 14 thinking-mode recipes ported к V2 hybrid_think.

V1 had separate `execute_mode_*` functions с per-mode LLM workflows. V2's
cognitive_engine.hybrid_think is a single convergence orchestrator —
modes become DATA (`Mode` recipes) modulating the loop's seed shape +
finalize strategy. No per-mode handler classes per `feedback_v2_anti_bloat`.

A Mode descriptor specifies:
  - `args_schema`     — `FieldSpec` tuple the picker uses к prompt missing
                        inputs / build the UI form
  - `primary_field`   — name of the field carrying the main goal/topic
                        text (becomes the root node)
  - `list_field`      — optional field carrying child-list (each becomes
                        a refinable node under the root). Pattern: AND/
                        OR/XOR multi-input modes (builder/dispute/...).
  - `child_role`      — `extras` label on child nodes для finalize routing
  - `finalize_strategy` — how `_finalize` compiles the answer:
        compile   — default V2 paragraph synthesis от top-K nodes
        ordered   — preserve list order in output (pipeline)
        ranked    — sort children by confidence + present как ranking
                    (cascade / scales)
        winner    — pick highest-confidence option, explain choice
                    (tournament / race)
  - `affinity`        — substrate-loop tiebreaker for the tools picker

V1 modes skipped в this port:
  - `rhythm` — habit tracking, fits goals system port territory not research
  - `bayes`  — substrate's SuppressionPosterior bank already IS Bayesian;
               wrapping it as a separate research mode would duplicate
  - `free`   — equivalent к the plain chat path

Result: 11 modes. См. `v1/src/substrate/modes.py` for the original table
and `v1/src/process/tool_picker/schemas.py` для FieldSpec equivalents.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ── Field spec — schema for one input ───────────────────────────────────


@dataclass(frozen=True)
class FieldSpec:
    """Schema descriptor for one mode-input field.

    The picker reads this к (a) auto-extract / prompt for missing values
    and (b) drive the confirmation UI form.

    `type` ∈ {text, textarea, list, number, select}.
    `list` fields carry tuples в args; min_items enforces V1's «2+ goals»
    semantics for AND/OR/XOR modes.
    """

    name: str
    label: str
    type: str = "text"
    required: bool = False
    placeholder: str = ""
    default: Any = None
    min_value: float | None = None
    max_value: float | None = None
    min_items: int | None = None
    options: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "type": self.type,
            "required": self.required,
            "placeholder": self.placeholder,
            "default": self.default,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "min_items": self.min_items,
            "options": list(self.options),
        }


# ── Mode descriptor ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class Mode:
    """Thinking-mode recipe — data, not behavior.

    `hybrid_think` reads this к shape the loop. No methods — pure config.
    """

    id: str
    label: str
    description: str
    examples: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()           # picker substring match
    args_schema: tuple[FieldSpec, ...] = ()
    primary_field: str = "query"             # field carrying root text
    list_field: str | None = None            # field carrying child list
    child_role: str = ""                     # role label on children
    finalize_strategy: str = "compile"
    affinity: tuple[tuple[str, float], ...] = ()
    intro: str = ""                          # short hint shown в UI
    # Mode-specific opening — fixed action sequence fired ДО main plateau-
    # driven loop. Empty for generic modes; tournament uses ("pairwise",),
    # dispute uses ("disputes",) to drive their distinctive workflows
    # (V1 had separate execute_mode_* functions; V2 expresses the same
    # как а DATA recipe over the existing thought_tools dispatcher).
    opening_actions: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "examples": list(self.examples),
            "keywords": list(self.keywords),
            "args_schema": [f.to_dict() for f in self.args_schema],
            "primary_field": self.primary_field,
            "list_field": self.list_field,
            "child_role": self.child_role,
            "finalize_strategy": self.finalize_strategy,
            "affinity": dict(self.affinity),
            "intro": self.intro,
            "opening_actions": list(self.opening_actions),
        }


# ── Shared affinity templates ───────────────────────────────────────────
# Match the 4-loop labels from `process/loop_engine.py`. Modes carrying
# deep iteration (deepen-heavy) get высокий R1_Flow; lightweight pick-one
# modes fit B1_Homeostasis.

_AFF_DEEP = (
    ("R1_Flow", 1.0), ("R2_Stress", 0.1),
    ("B1_Homeostasis", 0.4), ("B3_Recovery", 0.7),
)
_AFF_LIGHT = (
    ("R1_Flow", 0.6), ("R2_Stress", 0.3),
    ("B1_Homeostasis", 0.9), ("B3_Recovery", 0.5),
)
_AFF_CREATIVE = (
    ("R1_Flow", 0.9), ("R2_Stress", 0.2),
    ("B1_Homeostasis", 0.6), ("B3_Recovery", 0.8),
)


# ── Mode registry ───────────────────────────────────────────────────────


MODES: tuple[Mode, ...] = (
    # ── 0-goal — wander ──────────────────────────────────────────────────
    Mode(
        id="scout",
        label="Блуждание",
        description="Wander idle exploration без цели — серендипити.",
        examples=("просто подумай о чём-нибудь интересном",),
        keywords=("блужд", "wander", "просто подумай", "серендип"),
        args_schema=(
            FieldSpec("topic", "Затравка", type="text",
                      placeholder="Стартовая тема (опционально)"),
        ),
        primary_field="topic",
        finalize_strategy="compile",
        affinity=_AFF_CREATIVE,
        intro="Блуждаю по связям. Серендипити включено.",
    ),

    # ── 1-goal — focus / research ────────────────────────────────────────
    Mode(
        id="horizon",
        label="Исследование",
        description="Глубокий разбор темы — hypotheses → evidence → synthesis.",
        examples=(
            "влияние дофамина на серотонин",
            "как работает квантовая запутанность",
        ),
        keywords=("исследуй", "разбер", "глубже", "horizon", "research"),
        args_schema=(
            FieldSpec("topic", "Тема", type="textarea", required=True,
                      placeholder="Что исследуем?"),
        ),
        primary_field="topic",
        finalize_strategy="compile",
        affinity=_AFF_DEEP,
        intro="Исследую вглубь. Покажу связи которые найду.",
    ),

    Mode(
        id="vector",
        label="Фокус",
        description="Directional thinking — куда движется тренд / single goal.",
        examples=("куда движется AI в 2026", "цель: запустить продукт за 3 месяца"),
        keywords=("фокус", "цель:", "vector", "куда движется"),
        args_schema=(
            FieldSpec("goal", "Цель", type="textarea", required=True,
                      placeholder="Что нужно достичь?"),
        ),
        primary_field="goal",
        finalize_strategy="compile",
        affinity=_AFF_DEEP,
        intro="Одна цель, доведём до результата.",
    ),

    # ── AND multi — assembly ─────────────────────────────────────────────
    Mode(
        id="builder",
        label="Сборка",
        description="Assembly from parts — compose из элементов; все нужны.",
        examples=("собери план тренировки из блоков",),
        keywords=("собер", "из блок", "из элемент", "compose", "build"),
        args_schema=(
            FieldSpec("topic", "Цель сборки", type="text",
                      placeholder="Что собираем?"),
            FieldSpec("goals", "Компоненты", type="list", required=True,
                      min_items=2, placeholder="Компонент / часть..."),
        ),
        primary_field="topic",
        list_field="goals",
        child_role="component",
        finalize_strategy="compile",
        affinity=_AFF_DEEP,
        intro="Все части нужны. Собираю целое.",
    ),

    Mode(
        id="pipeline",
        label="По шагам",
        description="Sequence of steps в порядке.",
        examples=("как разбить задачу X на шаги",),
        keywords=("по шагам", "пошагово", "step by step", "разбей на шаги"),
        args_schema=(
            FieldSpec("topic", "Задача", type="text",
                      placeholder="Что нужно сделать?"),
            FieldSpec("goals", "Шаги", type="list", required=True,
                      min_items=2, placeholder="Шаг по порядку..."),
        ),
        primary_field="topic",
        list_field="goals",
        child_role="step",
        finalize_strategy="ordered",
        affinity=_AFF_DEEP,
        intro="По шагам. Перечисли что нужно сделать.",
    ),

    Mode(
        id="cascade",
        label="Приоритеты",
        description="Prioritize список tasks по важности.",
        examples=("расставь приоритеты по этим задачам",),
        keywords=("приоритет", "приоритезируй", "что сначала", "prioritize"),
        args_schema=(
            FieldSpec("goals", "Задачи", type="list", required=True,
                      min_items=2, placeholder="Задача для приоритизации..."),
        ),
        primary_field="goals",
        list_field="goals",
        child_role="task",
        finalize_strategy="ranked",
        affinity=_AFF_DEEP,
        intro="Расставлю по приоритету. Срочное первым.",
    ),

    Mode(
        id="scales",
        label="Баланс",
        description="Balance между N измерениями / критериями.",
        examples=("взвесить плюсы и минусы переезда",),
        keywords=("балан", "взвес", "scales", "плюсы и минусы"),
        args_schema=(
            FieldSpec("topic", "Решение", type="text",
                      placeholder="Что взвешиваем?"),
            FieldSpec("goals", "Измерения", type="list", required=True,
                      min_items=2, placeholder="Измерение / критерий..."),
        ),
        primary_field="topic",
        list_field="goals",
        child_role="dimension",
        finalize_strategy="ranked",
        affinity=_AFF_DEEP,
        intro="Балансирую между целями.",
    ),

    # ── OR multi — any-option / brainstorm ───────────────────────────────
    Mode(
        id="race",
        label="Любой вариант",
        description="Fast pick одного из вариантов без deep eval.",
        examples=("что выбрать на ужин: пицца или суп",),
        keywords=("любой", "что выбрать", "первый подходящ", "race"),
        args_schema=(
            FieldSpec("topic", "Контекст", type="text",
                      placeholder="Из чего выбираем?"),
            FieldSpec("options", "Варианты", type="list", required=True,
                      min_items=2, placeholder="Вариант..."),
        ),
        primary_field="topic",
        list_field="options",
        child_role="option",
        finalize_strategy="winner",
        affinity=_AFF_LIGHT,
        intro="Ищу первый подходящий вариант.",
    ),

    Mode(
        id="fan",
        label="Мозговой штурм",
        description="Pure brainstorm N идей без verification.",
        examples=("идеи для подарка", "брейншторм по теме"),
        keywords=("брейншторм", "идеи для", "штурм", "brainstorm"),
        args_schema=(
            FieldSpec("goal", "Тема", type="textarea", required=True,
                      placeholder="Для чего идеи?"),
        ),
        primary_field="goal",
        finalize_strategy="brainstorm",
        affinity=_AFF_CREATIVE,
        intro="Брейншторм идей без ограничений.",
    ),

    # ── XOR multi — pick / dispute ───────────────────────────────────────
    Mode(
        id="tournament",
        label="Выбор",
        description="Pairwise comparison N options, выбор winner'а.",
        examples=(
            "react vs vue для нового проекта",
            "python vs go vs rust",
        ),
        keywords=("vs ", " против ", "сравни", "выбери из", "что лучше"),
        args_schema=(
            FieldSpec("topic", "Контекст", type="text",
                      placeholder="Для чего сравниваем?"),
            FieldSpec("options", "Варианты", type="list", required=True,
                      min_items=2, placeholder="Вариант для сравнения..."),
            FieldSpec("criteria", "Критерии", type="textarea",
                      placeholder="По каким критериям выбирать (опционально)"),
        ),
        primary_field="topic",
        list_field="options",
        child_role="option",
        finalize_strategy="winner",
        affinity=_AFF_DEEP,
        intro="Сравню варианты и выберу лучший.",
        # Pairwise compare options перед generic loop — substrate's «judge»
        # call ставит differential confidence on each option, finalize_winner
        # picks max-conf c осмысленной reasoning.
        opening_actions=("pairwise",),
    ),

    Mode(
        id="dispute",
        label="Дебаты",
        description="Сопоставление противоречивых позиций (≥2 тезисов).",
        examples=(
            "аргументы за и против удалёнки",
            "pro/contra ИИ-регуляции",
        ),
        keywords=("дебат", "за и против", "pro contra", "противореч"),
        args_schema=(
            FieldSpec("topic", "Тема", type="text",
                      placeholder="О чём спор?"),
            FieldSpec("positions", "Позиции", type="list", required=True,
                      min_items=2, placeholder="Тезис / антитезис..."),
        ),
        primary_field="topic",
        list_field="positions",
        child_role="position",
        finalize_strategy="dialectic",
        affinity=_AFF_DEEP,
        intro="За и против, потом синтез.",
        # Smartdc на каждой position-child заранее — каждая позиция получает
        # свой thesis/antithesis/synthesis triangle (V1 dialectic_flow parity);
        # finalize compiles вокруг всех positions.
        opening_actions=("disputes",),
    ),
)


_BY_ID: dict[str, Mode] = {m.id: m for m in MODES}


def get_mode(mode_id: str) -> Mode | None:
    """Look up a mode by id."""
    return _BY_ID.get(mode_id)


def list_modes() -> list[dict]:
    """JSON-safe registry для API / UI."""
    return [m.to_dict() for m in MODES]


# ── Seed builder — root + children from mode + args ──────────────────────


def seed_thought(mode: Mode, args: dict, runtime: Any):
    """Construct the initial `Thought` for a mode invocation.

    Reads mode.primary_field + mode.list_field, materialises:
      - Root node — node_type="hypothesis", text от primary_field
      - Child nodes (if list_field set) — one per item, edges back к root

    Children carry `extras["role"] = mode.child_role` for finalize routing
    (tournament needs к know which nodes were options vs synthesis
    byproducts).

    Returned object is a `Thought` instance — caller (hybrid_think) takes
    over the loop on it.
    """
    from process.cognitive_engine import Thought
    graph = runtime.graph
    encoder = runtime.text_encoder

    primary_text = str(args.get(mode.primary_field, "")).strip()
    if not primary_text and mode.list_field:
        # Cascade-style — primary_field IS the list (no separate topic).
        items = args.get(mode.list_field) or []
        primary_text = f"{mode.label}: " + ", ".join(str(x) for x in items[:3])
    if not primary_text:
        primary_text = mode.label

    root_id = encoder.to_graph_node(
        graph, primary_text, node_type="hypothesis",
        topic=mode.id, confidence=0.5,
    )
    node_ids = [root_id]

    if mode.list_field and mode.list_field != mode.primary_field:
        items = args.get(mode.list_field) or []
        for item in items:
            text = str(item).strip()
            if not text:
                continue
            extras = {"role": mode.child_role} if mode.child_role else None
            cid = encoder.to_graph_node(
                graph, text, node_type="hypothesis",
                topic=mode.id, confidence=0.5, extras=extras,
            )
            graph.add_edge(root_id, cid, "branched_from")
            node_ids.append(cid)
    elif mode.list_field == mode.primary_field:
        # cascade — primary IS the list; children = items, root = synth label
        items = args.get(mode.list_field) or []
        for item in items:
            text = str(item).strip()
            if not text:
                continue
            extras = {"role": mode.child_role} if mode.child_role else None
            cid = encoder.to_graph_node(
                graph, text, node_type="hypothesis",
                topic=mode.id, confidence=0.5, extras=extras,
            )
            graph.add_edge(root_id, cid, "branched_from")
            node_ids.append(cid)

    # Optional context fields (criteria для tournament) attached к root extras
    root = graph.get_node(root_id)
    if root is not None:
        ctx_fields = {
            f.name: args.get(f.name)
            for f in mode.args_schema
            if f.name not in (mode.primary_field, mode.list_field)
            and args.get(f.name)
        }
        if ctx_fields:
            root.extras.setdefault("mode_context", {}).update(ctx_fields)

    return Thought(query=primary_text, root_node_id=root_id, node_ids=node_ids)


# ── Finalize prompts — per-strategy paragraph composition templates ──────


_FINALIZE_PROMPTS = {
    "compile": (
        'Запрос: «{query}»\n\n'
        'Соображения, проработанные по теме:\n{bullets}\n\n'
        'Соедини их в развёрнутый связный ответ на запрос — 3-5 абзацев, '
        'с конкретикой, выводами и мостами между мыслями. Не одной '
        'фразой и не сухим списком. Отвечай строго по запросу, не '
        'упоминай служебный контекст или внутренние термины.'
    ),
    "ordered": (
        'Задача: «{query}»\n\n'
        'Шаги для выполнения (порядок важен):\n{bullets}\n\n'
        'Расположи их в правильной последовательности. Для КАЖДОГО шага '
        'дай заголовок + 2-3 предложения объяснения (что делать, '
        'критерий завершения, типичные ловушки). Пронумерованный список '
        'с подзаголовками. Не упоминай служебный контекст.'
    ),
    "ranked": (
        'Решение: «{query}»\n\n'
        'Варианты / измерения для ранжирования:\n{bullets}\n\n'
        'Расположи по важности (от наиболее значимого к наименее). '
        'Для КАЖДОЙ позиции: ранг + явное обоснование (2-3 предложения, '
        'почему здесь, какой вес, как соотносится с соседними). '
        'Пронумерованным списком с подзаголовками. Не упоминай '
        'служебный контекст.'
    ),
    "winner": (
        'Сравнение вариантов: «{query}»\n\n'
        'Варианты:\n{bullets}\n\n'
        'Дай подробное эссе по такой структуре:\n'
        '1. Для КАЖДОГО варианта: 2-3 плюса и 2-3 минуса (явно с '
        '   заголовком варианта).\n'
        '2. Краткое сравнение между собой по ключевым критериям.\n'
        '3. **Победитель:** один вариант + развёрнутое обоснование '
        '   почему он выиграл (3-5 предложений).\n\n'
        'Структурированно, с заголовками, не одним абзацем. Отвечай '
        'строго по вариантам, не упоминай служебный контекст или '
        'внутренние термины.'
    ),
    "brainstorm": (
        'Тема: «{query}»\n\n'
        'Стартовые направления:\n{bullets}\n\n'
        'Сгенерируй СПИСОК из 8-12 разнообразных идей по теме. '
        'Каждая идея — 1-2 предложения, чтобы понять суть. Идеи должны '
        'покрывать разные ракурсы (практичный · необычный · долгосрочный '
        '· контр-интуитивный · etc.) — не вариации одного и того же. '
        'Нумерованный список, без заключительного абзаца. Не упоминай '
        'служебный контекст.'
    ),
    "dialectic": (
        'Тема дебатов: «{query}»\n\n'
        'Позиции и соображения:\n{bullets}\n\n'
        'Структурированный разбор:\n'
        '## Тезис\nСильнейшая формулировка ЗА (2-3 предложения, без '
        'оговорок).\n\n'
        '## Антитезис\nСильнейшая формулировка ПРОТИВ (2-3 предложения, '
        'без оговорок).\n\n'
        '## Слабые места обеих сторон\n2-3 пункта где каждая позиция '
        'уязвима.\n\n'
        '## Синтез\nГде истина посередине или над сторонами — '
        'развёрнутый абзац (4-6 предложений), какие условия делают '
        'одну сторону правее, какие другую.\n\n'
        'Не сглаживай конфликт раньше синтеза. Не упоминай служебный '
        'контекст.'
    ),
}


# Per-strategy max-token budget — winner / dialectic / brainstorm want
# long-form structured output (would get truncated under the default
# chat budget). LLMConfig.max_tokens (~512) is sized для chat replies,
# не essays.
FINALIZE_MAX_TOKENS = {
    "compile": 2500,
    "ordered": 2500,
    "ranked": 2500,
    "winner": 3000,
    "brainstorm": 2500,
    "dialectic": 3000,
}


def finalize_prompt(strategy: str, query: str, bullets: str) -> str:
    """Render the finalize LLM prompt по strategy. Falls back к compile."""
    template = _FINALIZE_PROMPTS.get(strategy) or _FINALIZE_PROMPTS["compile"]
    return template.format(query=query, bullets=bullets)


def finalize_max_tokens(strategy: str) -> int:
    """Per-strategy max-token budget. Falls back к compile."""
    return FINALIZE_MAX_TOKENS.get(strategy, FINALIZE_MAX_TOKENS["compile"])
