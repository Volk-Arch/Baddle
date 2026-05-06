"""Intent router helpers — оставшиеся functions для tool_picker dispatch.

История (W19, 2026-05-06): двухуровневый LLM-классификатор `route()` +
`_classify_top` + `_classify_subtype_task` + LRU cache **dropped** при
переходе на единый tool_picker (см. `src/process/tool_picker/`). picker
делает классификацию одним LLM call с tool catalog в prompt'е, затем
dispatcher вызывает existing handler — `extract_activity_name` для NL
activity «начал X», `make_draft_card` для goal/recurring/constraint
drafts, `_classify_subtype_fact` для recurring goal matching при
`/activity/start` (который не идёт через chat-flow).

Что осталось:
  • extract_activity_name — short activity name из «начал X» сообщения
  • make_draft_card — построить intent_confirm card для подтверждения
  • _classify_subtype_fact — recurring goal matcher (используется
    storage/activity_log.py:262, не chat flow)
"""
import logging
import re
from typing import Optional

from ..memory.graph_logic import _graph_generate
from ..llm.prompts import NO_THINK

log = logging.getLogger(__name__)


def extract_activity_name(message: str, lang: str = "ru") -> Optional[str]:
    """Извлечь краткое название активности из сообщения («начал тренировку»
    → «Тренировка»). Один LLM-call, max_tokens=20. Фолбэк — first-noun
    эвристика.

    Используется когда router решил `fact/activity` и мы хотим авто-запустить
    taskplayer. Юзер пишет полное предложение — Baddle превращает его
    в короткое имя задачи.
    """
    msg = (message or "").strip()
    if not msg:
        return None
    if lang == "ru":
        system = (NO_THINK + "Выдели из сообщения юзера короткое название "
                  "активности (1-2 слова, существительное, с большой буквы). "
                  "Без пояснений, только название.\n"
                  "Примеры:\n"
                  "  «начал тренировку» → Тренировка\n"
                  "  «пошёл гулять» → Прогулка\n"
                  "  «начинаю писать код» → Код\n"
                  "  «на совещании» → Совещание")
        user = f"Сообщение: «{msg[:200]}»\nНазвание:"
    else:
        system = (NO_THINK + "Extract a short activity name (1-2 words) "
                  "from the user message. No explanation, name only.\n"
                  "Example: «started training» → Training")
        user = f"Message: «{msg[:200]}»\nName:"
    try:
        result, _ = _graph_generate(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            max_tokens=20, temp=0.1, top_k=10,
        )
    except Exception as e:
        log.debug(f"[extract_activity_name] LLM failed: {e}")
        return None
    # Чистим: первая строка, без кавычек/точек, ≤50 символов
    text = (result or "").strip().split("\n")[0].strip(' "«»\'.,:!?-')
    if not text or len(text) > 50:
        return None
    # Capitalize первое слово чтобы отрезать «:» и fluff
    return text[:50]


def _classify_subtype_fact(message: str, lang: str,
                             recurring_list: list[dict]) -> tuple[str, float, Optional[str]]:
    """Для fact: определяет subtype + (если instance) matched goal_id.

    Возвращает (subtype, confidence, goal_id_or_None).

    Три случая:
      * instance — fact совпадает с одной из recurring-целей юзера
      * activity — fact = физическое действие в процессе (тренировка, код,
                   еда, прогулка); без match к recurring. Триггерит auto-start
                   taskplayer'а в /assist хуке.
      * thought  — просто мысль/наблюдение, не действие
    """
    # Нумерованный список recurring (может быть пуст — всё равно спрашиваем
    # LLM про activity vs thought).
    numbered = "\n".join(f"{i+1}. {g['text']}"
                          for i, g in enumerate(recurring_list[:10]))
    habits_block = (f"Привычки юзера:\n{numbered}\n\n"
                    if numbered else "Привычек нет.\n\n")
    habits_block_en = (f"Habits:\n{numbered}\n\n"
                       if numbered else "No habits configured.\n\n")

    if lang == "ru":
        system = (NO_THINK + "Юзер сообщил о свершившемся действии или факте. "
                  "Классифицируй:\n"
                  "  1. Если это совпадает с одной из привычек юзера — "
                  "ответь НОМЕРОМ (1, 2, …) той привычки.\n"
                  "  2. Если это физическая активность (тренировка, код, "
                  "работа, прогулка, еда) в процессе — ответь 'activity'.\n"
                  "  3. Если это просто мысль/наблюдение без действия — "
                  "ответь 'thought'.\n"
                  "Примеры:\n"
                  "  «начал тренировку» → activity\n"
                  "  «пошёл гулять» → activity\n"
                  "  «сейчас работаю над задачей» → activity\n"
                  "  «поел» (привычка #1 про еду) → 1\n"
                  "  «мне грустно» → thought\n"
                  "  «подумал о работе» → thought\n"
                  "Ответ одним словом или цифрой.")
        user = (f"{habits_block}"
                f"Сообщение юзера: «{message[:300]}»\nОтвет:")
    else:
        system = (NO_THINK + "User reported an action or fact. Classify:\n"
                  "  1. Match to habit → habit NUMBER\n"
                  "  2. Physical activity in progress → 'activity'\n"
                  "  3. Just a thought/observation → 'thought'\n"
                  "Examples: 'started training'→activity, 'went for walk'→activity,\n"
                  "'feel sad'→thought, 'had lunch' (habit #1)→1.")
        user = (f"{habits_block_en}Message: «{message[:300]}»\nAnswer:")
    try:
        result, _ = _graph_generate(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            max_tokens=10, temp=0.1, top_k=10,
        )
    except Exception as e:
        log.warning(f"[intent_router] fact subtype failed: {e}")
        return ("thought", 0.3, None)
    text = (result or "").strip().lower()
    # Номер (instance)?
    m = re.search(r"\d+", text)
    if m and recurring_list:
        n = int(m.group(0))
        if 1 <= n <= len(recurring_list):
            return ("instance", 0.8, recurring_list[n - 1]["id"])
    if "activity" in text:
        return ("activity", 0.75, None)
    return ("thought", 0.6, None)


# ── Helpers для /assist + tool_picker dispatch ────────────────────────────

def make_draft_card(kind: str, subtype: str, message: str,
                     lang: str = "ru") -> dict:
    """Сформировать карточку-предложение для юзера с кнопками подтверждения.

    Используется когда router решил `new_recurring` / `new_constraint` /
    `new_goal` — юзер видит что система хочет создать, может подтвердить
    или отредактировать.
    """
    draft = {"text": message[:200], "kind": subtype}
    if subtype == "new_recurring":
        # Дефолт: 1 раз в день, без категории
        draft["schedule"] = {"times_per_day": 1}
        draft["mode"] = "rhythm"
    elif subtype == "new_constraint":
        draft["polarity"] = "avoid"
        draft["mode"] = "free"
    elif subtype == "new_goal":
        draft["mode"] = "horizon"

    labels = {
        "new_recurring":  ("Создать привычку?", "Create habit?"),
        "new_constraint": ("Создать ограничение?", "Create constraint?"),
        "new_goal":       ("Создать цель?", "Create goal?"),
    }
    ru, en = labels.get(subtype, ("Подтвердить?", "Confirm?"))
    return {
        "type": "intent_confirm",
        "kind": subtype,
        "draft": draft,
        "title": ru if lang == "ru" else en,
        "description_ru": f"Система распознала: «{message[:150]}»",
        "description_en": f"System detected: «{message[:150]}»",
        "prompt_user": True,
    }
