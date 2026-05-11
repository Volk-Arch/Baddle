"""Single source для category keyword detection (TD #49).

5-категорийная модель используется в двух разных контекстах:

  - **Chat intent** (`io/state._detect_category`) — keyword match по
    user message при profile injection в LLM prompts. «Я устал» →
    health.
  - **Activity event** (`storage/activity_log.detect_category`) —
    keyword match по activity name в trackere. «Обед» → food.

Контексты overlapped на ~50% (food=еда/обед/lunch общие), но имеют
distinct add-ons: chat ловит intentional слова («поесть», «дедлайн»),
activity ловит action-имена («перекус», «созвон»). До TD #49 две
таблицы дублировались — добавление food keyword'а требовало edit
в обе.

Структура:

  - `BASE_CATEGORY_KEYWORDS` — common ядро (intent + activity ловят
    одинаково). Изменения здесь применяются глобально.
  - `CHAT_EXTRA` — chat-only слова (intent / sentiment markers).
  - `ACTIVITY_EXTRA` — activity-only слова (action names).
  - `CHAT_CATEGORY_KEYWORDS` / `ACTIVITY_CATEGORY_KEYWORDS` — merged
    tables, импортируются callers'ами.
"""
from __future__ import annotations


BASE_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "food":     ("завтрак", "обед", "ужин", "еда", "кушать",
                  "meal", "lunch", "dinner", "breakfast"),
    "work":     ("работ", "проект", "задач", "митинг", "meeting",
                  "встреч", "код", "code"),
    "health":   ("сон", "тренировк", "зарядк", "спорт", "бег",
                  "sleep", "gym"),
    "social":   ("друг", "семь", "родител", "дети", "подруг",
                  "friend", "family"),
    "learning": ("учит", "курс", "книг", "статью", "study", "book",
                  "course", "learn"),
}

# Chat-only: что юзер пишет о намерении/состоянии. «Хочу поесть»,
# «устал», «дедлайн». Не появляются как activity name'ы.
CHAT_EXTRA: dict[str, tuple[str, ...]] = {
    "food":     ("поесть", "блюдо", "готовить", "food", "eat"),
    "work":     ("дедлайн", "project", "deadline", "work"),
    "health":   ("здоровье", "здоров", "устал", "health", "exercise", "tired"),
    "social":   ("партнёр", "partner", "parent"),
    "learning": ("изучит", "выучить", "article"),
}

# Activity-only: action names в трекере. «Перекус», «пауза», «созвон».
# Не появляются естественно в chat intent — они фиксируют что юзер уже
# делает, не намерение.
ACTIVITY_EXTRA: dict[str, tuple[str, ...]] = {
    "food":     ("перекус",),
    "work":     ("разработ", "программ", "ревью", "review", "совещан",
                  "таск", "пр ", "pr ", "ответ", "вопрос", "call",
                  "созвон"),
    "health":   ("пауза", "отдых", "перерыв", "прогулк", "медитац",
                  "pause", "rest", "break", "walk", "run"),
    "social":   (),
    "learning": ("изучить",),
}


def _merge_table(base: dict[str, tuple[str, ...]],
                  extra: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Concatenate per-context add-ons на base. Returns category → tuple."""
    return {cat: tuple(base[cat]) + tuple(extra.get(cat, ())) for cat in base}


CHAT_CATEGORY_KEYWORDS = _merge_table(BASE_CATEGORY_KEYWORDS, CHAT_EXTRA)
ACTIVITY_CATEGORY_KEYWORDS = _merge_table(BASE_CATEGORY_KEYWORDS, ACTIVITY_EXTRA)
