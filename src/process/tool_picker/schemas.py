"""Tool registry — single source of truth для всех действий.

Каждый tool описан как `ToolSchema` с:
  • `name` — snake_case identifier (используется внутри кода + handler key).
  • `label` — RU human-readable (для UI chip).
  • `description` — 1-2 sentence «когда выбирать» (помогает LLM picking
    в Phase 2; для heuristic picker'а — документация).
  • `examples` — 3-5 sample messages.
  • `handler` — key для dispatcher (resolves to existing function).
  • `category` — группа для UI ('thinking' / 'activity' / 'command' / 'draft' / 'misc').
  • `args_schema` — declarative list of FieldSpec для UI form per tool.
    Empty () для cheap tools (no form, instant execute). Заполненная
    для thinking tools (form = confirmation step + structured input).

Heuristic matchers (regex / predicates) живут в `picker.py`, не в schema —
schema = декларативное описание, picker = decision logic.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FieldSpec:
    """Form field descriptor для UI rendering.

    `type`:
      • 'text'      — single-line input
      • 'textarea'  — multi-line input
      • 'list'      — variable-length list of items (each is single-line)
      • 'number'    — numeric input (с optional min/max/step)
      • 'select'    — dropdown с options
    """
    name: str           # field key (e.g. 'options', 'hypothesis')
    label: str          # RU label для UI
    type: str = "text"
    required: bool = False
    placeholder: str = ""
    min_items: int = 0      # для type='list' — минимум элементов
    default: object = None  # initial/fallback value
    options: tuple[str, ...] = ()  # для type='select'
    min_value: float | None = None  # для type='number'
    max_value: float | None = None  # для type='number'
    step: float | None = None       # для type='number'


@dataclass(frozen=True)
class ToolSchema:
    name: str
    label: str
    description: str
    examples: tuple[str, ...]
    handler: str
    category: str = "misc"
    args_schema: tuple[FieldSpec, ...] = ()


@dataclass(frozen=True)
class ToolChoice:
    """Output picker'а — выбранный tool + confidence + matched_pattern."""
    tool: str
    confidence: float = 1.0
    matched: str = ""    # human-readable что сработало (regex pattern / rule)
    raw_message: str = ""

    @property
    def schema(self) -> "ToolSchema":
        return get_tool(self.tool)


# ── Tool catalog ────────────────────────────────────────────────────────

TOOLS: tuple[ToolSchema, ...] = (
    # ── Chat commands (regex-deterministic) ──────────────────────────────
    ToolSchema(
        name="show_status",
        label="Показать состояние",
        description="Текущее состояние юзера: capacity / chem / sync / active task.",
        examples=("как я", "состояние", "status", "how am i"),
        handler="card_status",
        category="command",
    ),
    ToolSchema(
        name="show_plan",
        label="Показать план",
        description="План на сегодня — events + recurring + tasks.",
        examples=("план", "что сегодня", "schedule"),
        handler="card_plan_today",
        category="command",
    ),
    ToolSchema(
        name="show_food_history",
        label="Показать историю еды",
        description="Last food entries — день / неделя.",
        examples=("что я ел", "еда за неделю", "food yesterday"),
        handler="card_food_history",
        category="command",
    ),
    ToolSchema(
        name="open_checkin",
        label="Открыть check-in",
        description="Открыть subjective-сигнал check-in модал.",
        examples=("check-in", "чек-ин", "проверка"),
        handler="open_checkin_modal",
        category="command",
    ),
    ToolSchema(
        name="show_help",
        label="Показать команды",
        description="Список доступных chat commands.",
        examples=("команды", "help", "что ты умеешь"),
        handler="card_help",
        category="command",
    ),
    ToolSchema(
        name="activity_start_cmd",
        label="Запустить трекер (команда)",
        description="Slash-команда «/запусти X»: явный старт трекера именованной активности.",
        examples=("запусти X", "start X", "таймер X"),
        handler="card_start",
        category="command",
    ),
    ToolSchema(
        name="activity_stop",
        label="Остановить трекер",
        description="Остановить текущую активную задачу.",
        examples=("стоп", "останови", "stop"),
        handler="card_stop",
        category="command",
    ),
    ToolSchema(
        name="activity_switch",
        label="Переключить трекер",
        description="Stop current + start new activity одной командой.",
        examples=("следующая X", "переключи на X", "next X"),
        handler="card_switch",
        category="command",
    ),

    # ── Activity events (free-form NL) ─────────────────────────────────
    ToolSchema(
        name="activity_start",
        label="Запустить активность",
        description="Юзер сообщает что начал делать что-то («начал X», «работаю над Y»).",
        examples=("начал тренировку", "пишу код", "started writing report"),
        handler="fastpath_activity",
        category="activity",
    ),
    ToolSchema(
        name="activity_instance",
        label="Засчитать привычку",
        description="Recurring instance done («сделал зарядку», recurring goal exists).",
        examples=("сделал зарядку", "выпил воды", "did pushups"),
        handler="fastpath_instance",
        category="activity",
    ),

    # ── Drafts (intent_confirm cards) ──────────────────────────────────
    ToolSchema(
        name="goal_draft",
        label="Создать цель",
        description="Юзер выражает желание сделать что-то («хочу X», «надо сделать Y»).",
        examples=("хочу выучить испанский", "хочу написать книгу"),
        handler="fastpath_draft_goal",
        category="draft",
    ),
    ToolSchema(
        name="recurring_draft",
        label="Создать привычку",
        description="Recurring habit с расписанием («делать X каждый день», «N раз в неделю»).",
        examples=("делать зарядку каждое утро", "медитация 5 раз в неделю"),
        handler="fastpath_draft_recurring",
        category="draft",
    ),
    ToolSchema(
        name="constraint_draft",
        label="Создать ограничение",
        description="Constraint («не есть Y», «избегать Z»).",
        examples=("не есть сладкого", "не пить кофе после 3", "avoid sugar"),
        handler="fastpath_draft_constraint",
        category="draft",
    ),

    # ── Thinking modes (substantive analysis) ──────────────────────────
    # Args derived из src/substrate/modes.py registry (`fields` per mode).
    # UI form rendering — Phase 2 chip integration: thinking tools показывают
    # form под chip вместо auto-execute (Q1 confirmation step + Q2 structured
    # input в одном UX).
    ToolSchema(
        name="deep_research",
        label="Исследование",
        description="Глубокий разбор темы — hypotheses → evidence → synthesis.",
        examples=("Влияние дофамина на серотонин", "Как работает квантовая запутанность"),
        handler="execute_mode_horizon",
        category="thinking",
        args_schema=(
            FieldSpec(name="topic", label="Тема", type="textarea",
                       required=True, placeholder="Что исследуем?"),
        ),
    ),
    ToolSchema(
        name="dispute",
        label="Дебаты",
        description="Сопоставление противоречивых позиций (≥2 тезисов).",
        examples=("Аргументы за и против удалёнки", "Pro/contra ИИ-регуляции"),
        handler="execute_mode_dialectic",
        category="thinking",
        args_schema=(
            FieldSpec(name="topic", label="Тема", type="text",
                       placeholder="О чём спор?"),
            FieldSpec(name="positions", label="Позиции", type="list",
                       required=True, min_items=2,
                       placeholder="Тезис / антитезис..."),
        ),
    ),
    ToolSchema(
        name="tournament",
        label="Турнир",
        description="Pairwise comparison N options, выбор winner'а.",
        examples=("React vs Vue для нового проекта", "Python vs Go vs Rust"),
        handler="execute_mode_tournament",
        category="thinking",
        args_schema=(
            FieldSpec(name="topic", label="Контекст", type="text",
                       placeholder="Для чего сравниваем?"),
            FieldSpec(name="options", label="Варианты", type="list",
                       required=True, min_items=2,
                       placeholder="Вариант для сравнения..."),
            FieldSpec(name="criteria", label="Критерии", type="textarea",
                       placeholder="По каким критериям выбирать (опционально)"),
        ),
    ),
    ToolSchema(
        name="race",
        label="Гонка",
        description="Fast pick одного из вариантов без deep eval.",
        examples=("Что выбрать на ужин: пицца или суп",),
        handler="execute_mode_race",
        category="thinking",
        args_schema=(
            FieldSpec(name="topic", label="Контекст", type="text",
                       placeholder="Из чего выбираем?"),
            FieldSpec(name="options", label="Варианты", type="list",
                       required=True, min_items=2,
                       placeholder="Вариант..."),
        ),
    ),
    ToolSchema(
        name="bayes",
        label="Bayes",
        description="Prior + observations → posterior probability.",
        examples=("Какова вероятность что встреча отменится",),
        handler="execute_mode_bayes",
        category="thinking",
        args_schema=(
            FieldSpec(name="hypothesis", label="Гипотеза", type="textarea",
                       required=True, placeholder="Что проверяем?"),
            FieldSpec(name="prior", label="Prior", type="number",
                       default=0.5, min_value=0.01, max_value=0.99, step=0.05),
            FieldSpec(name="observations", label="Наблюдения", type="list",
                       placeholder="Свидетельство (опционально)"),
        ),
    ),
    ToolSchema(
        name="vector",
        label="Вектор",
        description="Directional thinking — куда движется тренд.",
        examples=("Куда движется AI в 2026",),
        handler="execute_mode_vector",
        category="thinking",
        args_schema=(
            FieldSpec(name="goal", label="Цель", type="textarea",
                       required=True, placeholder="Что нужно достичь?"),
        ),
    ),
    ToolSchema(
        name="scout",
        label="Скаут",
        description="Wander idle exploration без цели.",
        examples=("Просто подумай о чём-нибудь интересном",),
        handler="execute_mode_scout",
        category="thinking",
        args_schema=(
            FieldSpec(name="topic", label="Затравка", type="text",
                       placeholder="Стартовая тема (опционально)"),
        ),
    ),
    ToolSchema(
        name="fan",
        label="Веер",
        description="Pure brainstorm N ideas без verification.",
        examples=("Идеи для подарка",),
        handler="execute_mode_fan",
        category="thinking",
        args_schema=(
            FieldSpec(name="goal", label="Тема", type="textarea",
                       required=True, placeholder="Для чего идеи?"),
        ),
    ),
    ToolSchema(
        name="cascade",
        label="Каскад",
        description="Prioritize список tasks по важности.",
        examples=("Расставь приоритеты по этим задачам",),
        handler="execute_mode_cascade",
        category="thinking",
        args_schema=(
            FieldSpec(name="goals", label="Задачи", type="list",
                       required=True, min_items=2,
                       placeholder="Задача для приоритизации..."),
        ),
    ),
    ToolSchema(
        name="scales",
        label="Весы",
        description="Balance между N dimensions / критериями.",
        examples=("Взвесить плюсы и минусы переезда",),
        handler="execute_mode_scales",
        category="thinking",
        args_schema=(
            FieldSpec(name="topic", label="Решение", type="text",
                       placeholder="Что взвешиваем?"),
            FieldSpec(name="goals", label="Измерения", type="list",
                       required=True, min_items=2,
                       placeholder="Измерение / критерий..."),
        ),
    ),
    ToolSchema(
        name="pipeline",
        label="Конвейер",
        description="Sequence of steps в порядке.",
        examples=("Как разбить задачу X на шаги",),
        handler="execute_mode_pipeline",
        category="thinking",
        args_schema=(
            FieldSpec(name="topic", label="Задача", type="text",
                       placeholder="Что нужно сделать?"),
            FieldSpec(name="goals", label="Шаги", type="list",
                       required=True, min_items=2,
                       placeholder="Шаг по порядку..."),
        ),
    ),
    ToolSchema(
        name="builder",
        label="Конструктор",
        description="Assembly from parts — compose из элементов.",
        examples=("Собери план тренировки из блоков",),
        handler="execute_mode_builder",
        category="thinking",
        args_schema=(
            FieldSpec(name="topic", label="Цель сборки", type="text",
                       placeholder="Что собираем?"),
            FieldSpec(name="goals", label="Компоненты", type="list",
                       required=True, min_items=2,
                       placeholder="Компонент / часть..."),
        ),
    ),

    # ── Misc / fallback ─────────────────────────────────────────────────
    ToolSchema(
        name="chat",
        label="Разговор",
        description="Свободный разговор / quick LLM ответ без графа.",
        examples=("расскажи анекдот", "что нового"),
        handler="fastpath_chat",
        category="misc",
    ),
    ToolSchema(
        name="small_talk",
        label="Светская беседа",
        description="Короткий greeting / спасибо / смайл.",
        examples=("привет", "спасибо", "как дела", ":)"),
        handler="fastpath_chat",   # переиспользует chat
        category="misc",
    ),
    ToolSchema(
        name="clarify",
        label="Уточнить",
        description="Сообщение слишком короткое / неоднозначное — спросить уточнение.",
        examples=("а", "?", "ну"),
        handler="card_clarify",
        category="misc",
    ),
)


# ── Lookup helpers ──────────────────────────────────────────────────────

_BY_NAME = {t.name: t for t in TOOLS}


def get_tool(name: str) -> ToolSchema:
    """Lookup tool by name. Raises KeyError if unknown — strict (Rule 10:
    no silent fallback)."""
    if name not in _BY_NAME:
        raise KeyError(f"Unknown tool: {name}. Known: {sorted(_BY_NAME.keys())}")
    return _BY_NAME[name]


def list_tools_by_category(category: str) -> list[ToolSchema]:
    return [t for t in TOOLS if t.category == category]
