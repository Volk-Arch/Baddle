"""W16.2 — Analogy injection layer.

Sync deficit (empty content / axis mismatch / phase mismatch) → пробинг юзера
аналогиями («вспомни случай когда…»). Ответ → resonance score → blend chem
текущего состояния юзера к target_state.

См. planning/roadmap.md § W16.2 (полный spec).

## Архитектура

  detect_*_probe(ctx) → Signal(type="analogy_probe", content={key, ...})
    ↓ через Dispatcher → workspace → emit
  UI рендерит card kind="analogy_probe": question text + textarea + submit
    ↓ POST /analogy/answer {key, text}
  apply_response(question, text, rgk) → blend chem + log + return result

## Question library

8 named states × 2 deficit kinds (empty/axis) ≈ 16 questions. Phase-mismatch
имеет одну generic question. Каждая question целит в **target_state** —
вопрос построен так чтобы запустить у юзера именно тот chem-профиль.

## Resonance scoring

MVP: длина + dismissive markers. Embedding-based comparison (cos_sim text
vs target advice) — отдельный wave, требует cached embeddings и не работает
offline. Для starter MVP важна гранулярность 0/0.3/0.5/0.8, не точность.

## Blend formula

`current = α·current + (1−α)·target`, `α = 1 − 0.5·resonance` (5-axis chem).

  resonance=0   → α=1.0 → нет blend (юзер не engaged)
  resonance=0.5 → α=0.75 → 25% сдвиг к target
  resonance=0.8 → α=0.6 → 40% сдвиг
  resonance=1.0 → α=0.5 → 50% сдвиг (max)

Roadmap spec имел опечатку (`α = 0.5·resonance` дал бы full-target при 0
resonance — broken). Здесь скорректировано.

## Rate limiting

1-2 probe в день, dedup by deficit_kind. State persists в-memory через
`_LAST_EMITTED` + `_DAILY_COUNT` — переживает restart через analogies_log.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

from ..paths import DATA_DIR
from ..substrate.user_state_map import _STATES

if TYPE_CHECKING:
    from ..substrate.rgk import РГК

log = logging.getLogger(__name__)

ANALOGIES_LOG_FILE = DATA_DIR / "analogies_log.jsonl"

# Daily cap — не больше 2 probe/day всего. Dedup by deficit_kind — 1 probe
# для каждого вида дефицита в день.
MAX_PROBES_PER_DAY = 2

# Blend coefficient: 5-axis chem shift при resonance=1.0 (max engagement).
MAX_BLEND_ALPHA = 0.5

# 5-axis order should match _STATES tuple positions: (da, 5ht, ne, ach, gaba)
_AXIS_ORDER = ("da", "serotonin", "ne", "ach", "gaba")


# ── Question library ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Question:
    """Один probe-вопрос для analogy injection.

    target_state_key = ключ из 8-region map (user_state_map._STATES).
    deficit_kind   = empty / axis_<name> / phase / valence / physical (W16.2 MVP
                       поддерживает empty/axis/phase, остальные — последующие).
    """
    key: str                      # уникальный id (для /analogy/answer lookup + dedup)
    text_ru: str                  # вопрос на русском
    target_state_key: str         # ключ из user_state_map _STATES (8 region map)
    deficit_kind: str             # категория для grouping и rate-limiting


def _target_state_chem(state_key: str) -> dict[str, float]:
    """5-axis chem profile целевого региона (da/serotonin/ne/ach/gaba)."""
    for entry in _STATES:
        if entry[0] == state_key:
            return {
                "da": entry[1], "serotonin": entry[2], "ne": entry[3],
                "ach": entry[4], "gaba": entry[5],
            }
    # Fallback (shouldn't happen for known keys, but defensive)
    return {"da": 0.5, "serotonin": 0.5, "ne": 0.5, "ach": 0.5, "gaba": 0.5}


# Вопросы по deficit_kind. Каждый вопрос целит в один target_state из 8-region.
# Empty state — критический first contact, 4 вопроса (rotation). Axis-mismatch
# — по одному на ось (включая user-low направление и user-high). Phase — generic.
QUESTIONS: list[Question] = [
    # ── Empty state (no goals + empty profile + low activity) ───────────────
    Question(key="empty_ideal_day",
             text_ru="Опиши свой идеальный день — что в нём происходит?",
             target_state_key="explore",
             deficit_kind="empty"),
    Question(key="empty_important",
             text_ru="Что для тебя сейчас важно? Расскажи 2-3 фразами.",
             target_state_key="flow",
             deficit_kind="empty"),
    Question(key="empty_avoiding",
             text_ru="Что ты сейчас делаешь, хотя хотел бы по-другому?",
             target_state_key="explore",
             deficit_kind="empty"),
    Question(key="empty_recent_win",
             text_ru="Когда последний раз тебя что-то по-настоящему обрадовало?",
             target_state_key="insight",
             deficit_kind="empty"),

    # ── Axis amplitude mismatch — by 5-axis (target = регион где axis ниже) ─
    Question(key="axis_da_low",
             text_ru="Вспомни случай когда хотелось чего-то очень сильно — что это было?",
             target_state_key="flow",          # high DA
             deficit_kind="axis_dopamine_gain"),
    Question(key="axis_serotonin_low",
             text_ru="Когда последний раз чувствовал спокойствие, без спешки?",
             target_state_key="stable",        # high 5-HT
             deficit_kind="axis_serotonin_hysteresis"),
    Question(key="axis_ne_low",
             text_ru="Что сейчас требует от тебя сосредоточения?",
             target_state_key="focus",         # high NE
             deficit_kind="axis_norepinephrine_aperture"),
    Question(key="axis_ach_low",
             text_ru="О чём недавно думал, но не записал?",
             target_state_key="explore",       # high ACh
             deficit_kind="axis_acetylcholine_plasticity"),
    Question(key="axis_gaba_low",
             text_ru="Что хотелось бы ограничить, но не получается?",
             target_state_key="stable",        # high GABA
             deficit_kind="axis_gaba_damping"),

    # ── Phase mismatch (system & user расходятся в скорости) ─────────────────
    Question(key="phase_changing",
             text_ru="Что сейчас меняется в твоём состоянии? На что обратил внимание сегодня?",
             target_state_key="explore",
             deficit_kind="phase"),

    # ── Valence drift (sentiment EMA negative) — target = stable (calm) ──────
    Question(key="valence_drift",
             text_ru="Что радует или беспокоит сейчас? Назови 1-2 вещи.",
             target_state_key="stable",
             deficit_kind="valence"),

    # ── Physical strain (NE high + HRV low + capacity red) — target = stable ─
    Question(key="physical_strain",
             text_ru="Устал? Что сегодня было физически тяжёлым?",
             target_state_key="stable",
             deficit_kind="physical"),
]


def questions_for_deficit(deficit_kind: str) -> list[Question]:
    """Все вопросы для данного deficit kind. Caller выбирает один (round-robin)."""
    return [q for q in QUESTIONS if q.deficit_kind == deficit_kind]


# ── Rate limiting state (in-memory, replayable из jsonl) ────────────────────

# {deficit_kind: last_emit_ts}. Один probe per deficit_kind per day.
_LAST_EMITTED: dict[str, float] = {}
# {deficit_kind: last_question_key}. Round-robin внутри deficit'а — следующий
# emit берёт next по порядку из questions_for_deficit (wrap around).
_LAST_EMITTED_KEY: dict[str, str] = {}
# {YYYY-MM-DD: count}. Для daily cap.
_DAILY_COUNT: dict[str, int] = {}


def _today_key(now: Optional[float] = None) -> str:
    if now is None:
        now = time.time()
    return time.strftime("%Y-%m-%d", time.gmtime(now))


def _ensure_state_replayed():
    """Lazy replay из analogies_log.jsonl при первом call. Восстанавливает
    `_LAST_EMITTED` + `_LAST_EMITTED_KEY` + `_DAILY_COUNT` — переживает restart."""
    if _LAST_EMITTED or _LAST_EMITTED_KEY or _DAILY_COUNT:
        return  # уже replayed
    if not ANALOGIES_LOG_FILE.exists():
        return
    try:
        with open(ANALOGIES_LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("event") == "emit":
                    deficit = e.get("deficit_kind")
                    qkey = e.get("question_key")
                    ts = float(e.get("ts") or 0)
                    if deficit and ts:
                        _LAST_EMITTED[deficit] = ts
                        if qkey:
                            _LAST_EMITTED_KEY[deficit] = qkey
                        day = _today_key(ts)
                        _DAILY_COUNT[day] = _DAILY_COUNT.get(day, 0) + 1
    except Exception as ex:
        log.warning(f"[analogies] replay failed: {ex}")


def can_emit(deficit_kind: str, now: Optional[float] = None) -> bool:
    """True если можно эмитить probe для этого deficit. Считает daily cap +
    same-deficit cooldown (24ч)."""
    _ensure_state_replayed()
    if now is None:
        now = time.time()

    # Same-deficit cooldown (24h)
    last = _LAST_EMITTED.get(deficit_kind)
    if last is not None and (now - last) < 86400:
        return False

    # Daily cap (max 2 across all deficit kinds)
    today = _today_key(now)
    if _DAILY_COUNT.get(today, 0) >= MAX_PROBES_PER_DAY:
        return False

    return True


def pick_analogy(deficit_kind: str,
                  now: Optional[float] = None,
                  axis_name: Optional[str] = None) -> Optional[Question]:
    """Выбрать probe-вопрос для данного deficit. Возвращает None если rate-limit.

    axis_name — для axis_mismatch выбираем правильную ось ('dopamine_gain' /
    'serotonin_hysteresis' / etc., см. _AXIS_FIELDS в user_state.py).

    Round-robin внутри deficit_kind: если был previous emit, выбираем next
    question по порядку в QUESTIONS list (wrap around). Empty state имеет
    4 questions → ротируется каждые 24ч до возврата к первому.
    """
    if not can_emit(deficit_kind, now=now):
        return None

    if deficit_kind == "axis" and axis_name:
        # Convert axis_name → specific deficit_kind for lookup
        actual_kind = f"axis_{axis_name}"
    else:
        actual_kind = deficit_kind
    candidates = questions_for_deficit(actual_kind)

    if not candidates:
        return None

    # Round-robin: pick next after last emitted (если есть в этой группе)
    last_key = _LAST_EMITTED_KEY.get(actual_kind)
    if last_key:
        keys = [c.key for c in candidates]
        if last_key in keys:
            idx = (keys.index(last_key) + 1) % len(keys)
            return candidates[idx]
    return candidates[0]


def _record_emit(question: Question, now: Optional[float] = None):
    """Записать факт emit в memory state + jsonl log."""
    if now is None:
        now = time.time()
    _LAST_EMITTED[question.deficit_kind] = now
    _LAST_EMITTED_KEY[question.deficit_kind] = question.key
    today = _today_key(now)
    _DAILY_COUNT[today] = _DAILY_COUNT.get(today, 0) + 1
    _append_log({
        "event": "emit",
        "ts": now,
        "deficit_kind": question.deficit_kind,
        "question_key": question.key,
        "target_state_key": question.target_state_key,
    })


def _append_log(entry: dict):
    """Append-only JSONL writer."""
    try:
        ANALOGIES_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(ANALOGIES_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        log.warning(f"[analogies] log append failed: {e}")


# ── Resonance scoring (MVP: length + dismissive markers) ────────────────────

_DISMISSIVE_RE = re.compile(
    r"\b(не\s+знаю|не\s+понимаю|пофиг|не\s+важно|nothing|idk|dunno)\b",
    re.IGNORECASE,
)


def _resonance_score(text: str) -> float:
    """Простая heuristic для starter MVP. Embedding-based — отдельный wave.

    0.0 — пустой/слишком короткий ответ (no engagement)
    0.3 — 5..30 chars (минимальная вовлечённость)
    0.5 — 30..80 chars (нормальный ответ)
    0.8 — 80+ chars (развёрнутый ответ)
    Cap 0.2 — если содержит dismissive markers ("не знаю" и т.п.)
    """
    s = (text or "").strip()
    L = len(s)
    if L < 5:
        return 0.0
    if _DISMISSIVE_RE.search(s):
        return 0.2 if L >= 30 else 0.0
    if L < 30:
        return 0.3
    if L < 80:
        return 0.5
    return 0.8


# ── Apply response: blend chem ──────────────────────────────────────────────

def get_question(key: str) -> Optional[Question]:
    """Lookup by question.key (для endpoint /analogy/answer)."""
    for q in QUESTIONS:
        if q.key == key:
            return q
    return None


def apply_response(question: Question, text: str, rgk: "РГК",
                    now: Optional[float] = None) -> dict:
    """User ответил на probe → blend chem к target_state weighted by resonance.

    Returns {
        "accepted": bool,           # True если resonance >= 0.3 (был sufficient input)
        "resonance": float,         # 0..0.8 (max — LLM-based в W16.5)
        "target_state": str,        # ключ из 8-region map
        "alpha": float,             # blend coefficient (1 − 0.5·resonance)
        "axes_updated": list[str],  # какие оси сдвинулись (с change >= 0.005)
        "axes_before": dict,
        "axes_after": dict,
    }
    """
    if now is None:
        now = time.time()

    resonance = _resonance_score(text)
    accepted = resonance >= 0.3
    alpha = 1.0 - MAX_BLEND_ALPHA * resonance   # см. blend formula выше

    target = _target_state_chem(question.target_state_key)
    user = rgk.user

    # Read current chem (5-axis)
    before = {
        "da":        float(user.gain.value),
        "serotonin": float(user.hyst.value),
        "ne":        float(user.aperture.value),
        "ach":       float(user.plasticity.value),
        "gaba":      float(user.damping.value),
    }

    # Apply blend if engagement sufficient
    after = dict(before)
    axes_updated: list[str] = []
    if accepted:
        for axis_short in _AXIS_ORDER:
            new_val = alpha * before[axis_short] + (1 - alpha) * target[axis_short]
            new_val = max(0.0, min(1.0, new_val))
            after[axis_short] = new_val
            if abs(new_val - before[axis_short]) >= 0.005:
                axes_updated.append(axis_short)
        # Write back
        user.gain.value       = after["da"]
        user.hyst.value       = after["serotonin"]
        user.aperture.value   = after["ne"]
        user.plasticity.value = after["ach"]
        user.damping.value    = after["gaba"]

    # Log answer event
    _append_log({
        "event": "answer",
        "ts": now,
        "question_key": question.key,
        "deficit_kind": question.deficit_kind,
        "target_state_key": question.target_state_key,
        "text": (text or "")[:500],
        "resonance": round(resonance, 3),
        "alpha": round(alpha, 3),
        "accepted": accepted,
        "axes_before": {k: round(v, 4) for k, v in before.items()},
        "axes_after":  {k: round(v, 4) for k, v in after.items()},
        "axes_updated": axes_updated,
    })

    return {
        "accepted": accepted,
        "resonance": round(resonance, 3),
        "target_state": question.target_state_key,
        "alpha": round(alpha, 3),
        "axes_updated": axes_updated,
        "axes_before": {k: round(v, 4) for k, v in before.items()},
        "axes_after":  {k: round(v, 4) for k, v in after.items()},
    }


# Public API: помечаем probe как emitted (caller вызывает после Dispatch.dispatch)
def mark_emitted(question: Question, now: Optional[float] = None):
    """Caller (cognitive_loop) вызывает после успешного workspace.add. Записывает
    в state + jsonl log для replay. Defensive — exceptions не пропускаем."""
    try:
        _record_emit(question, now=now)
    except Exception as e:
        log.warning(f"[analogies] mark_emitted failed: {e}")
