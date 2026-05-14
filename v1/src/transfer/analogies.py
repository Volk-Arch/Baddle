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

Двухслойная: **engagement gate** (length + dismissive markers) → **semantic
score** (cos_sim user_answer vs target_state_seed_embedding).

Engagement gate (binary, length-based):
  - text len < 5 chars → resonance = 0 (no engagement, regardless of semantic)
  - dismissive markers ("не знаю" etc) → cap 0.2 (engaged but rejected probe)

Semantic score (graded, embedding-based):
  - target seed = "Label. Advice" из 8-region map (e.g. "Поток. Оптимальная
    вовлечённость. Сложные задачи сейчас.")
  - target embeddings prefetched lazily, cached в `_TARGET_EMB_CACHE`
  - user answer embedding на каждый response (unique)
  - resonance = max(0, cos_sim) clamped to [0, 0.9]

Fallback: при API failure (offline / network error) → length-based
(0/0.3/0.5/0.8). Старый MVP сохранён как safe-degrade.

## Blend formula

`current = α·current + (1−α)·target`, `α = 1 − 0.5·resonance` (5-axis chem).

  resonance=0   → α=1.0 → нет blend (юзер не engaged)
  resonance=0.5 → α=0.75 → 25% сдвиг к target
  resonance=0.9 → α=0.55 → 45% сдвиг
  resonance=1.0 → α=0.5 → 50% сдвиг (max теоретический)

Roadmap spec имел опечатку (`α = 0.5·resonance` дал бы full-target при 0
resonance — broken). Здесь скорректировано.

## Rate limiting

1-2 probe в день, dedup by deficit_kind. State persists в-memory через
`_LAST_EMITTED` + `_DAILY_COUNT` — переживает restart через analogies_log.
"""
from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

from ..storage.paths import DATA_DIR
from ..storage.jsonl_store import JsonlStore
from ..substrate.user_state_map import _STATES
from ..utils import clamp01

if TYPE_CHECKING:
    from ..substrate.rgk import РГК

log = logging.getLogger(__name__)

ANALOGIES_LOG_FILE = DATA_DIR / "analogies_log.jsonl"
_store = JsonlStore(ANALOGIES_LOG_FILE, log_prefix="analogies")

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


def _fold_emit_event(state: dict, e: dict) -> None:
    """Replay-fold per-event для `_ensure_state_replayed` через JsonlStore."""
    if e.get("event") != "emit":
        return
    deficit = e.get("deficit_kind")
    qkey = e.get("question_key")
    ts = float(e.get("ts") or 0)
    if not (deficit and ts):
        return
    state["last_emitted"][deficit] = ts
    if qkey:
        state["last_emitted_key"][deficit] = qkey
    day = _today_key(ts)
    state["daily_count"][day] = state["daily_count"].get(day, 0) + 1


def _ensure_state_replayed():
    """Lazy replay из analogies_log.jsonl при первом call. Восстанавливает
    `_LAST_EMITTED` + `_LAST_EMITTED_KEY` + `_DAILY_COUNT` — переживает restart."""
    if _LAST_EMITTED or _LAST_EMITTED_KEY or _DAILY_COUNT:
        return  # уже replayed
    state = _store.replay(_fold_emit_event,
                            state_factory=lambda: {
                                "last_emitted": {},
                                "last_emitted_key": {},
                                "daily_count": {},
                            })
    _LAST_EMITTED.update(state["last_emitted"])
    _LAST_EMITTED_KEY.update(state["last_emitted_key"])
    _DAILY_COUNT.update(state["daily_count"])


def can_emit(deficit_kind: str, now: Optional[float] = None) -> bool:
    """True если можно эмитить probe для этого deficit. Считает daily cap +
    same-deficit cooldown (24ч).

    `deficit_kind` должен быть **fully-qualified** (например `axis_dopamine_gain`,
    не просто `axis`) — это ключ в `_LAST_EMITTED`. Каллер axis-routing path'а
    конвертирует через `_resolve_kind`.
    """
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


def _resolve_kind(deficit_kind: str, axis_name: Optional[str] = None) -> str:
    """Конвертация generic 'axis' в fully-qualified `axis_<axis_name>` для
    coordination с _LAST_EMITTED ключами."""
    if deficit_kind == "axis" and axis_name:
        return f"axis_{axis_name}"
    return deficit_kind


def pick_analogy(deficit_kind: str,
                  now: Optional[float] = None,
                  axis_name: Optional[str] = None) -> Optional[Question]:
    """Выбрать probe-вопрос для данного deficit. Возвращает None если rate-limit.

    axis_name — для axis_mismatch выбираем правильную ось ('dopamine_gain' /
    'serotonin_hysteresis' / etc., см. _AXIS_FIELDS в baddle_observation.py).

    Round-robin внутри deficit_kind: если был previous emit, выбираем next
    question по порядку в QUESTIONS list (wrap around). Empty state имеет
    4 questions → ротируется каждые 24ч до возврата к первому.
    """
    actual_kind = _resolve_kind(deficit_kind, axis_name)
    if not can_emit(actual_kind, now=now):
        return None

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
    """Append-only JSONL writer через JsonlStore primitive."""
    _store.append(entry)


# ── Resonance scoring ───────────────────────────────────────────────────────

_DISMISSIVE_RE = re.compile(
    r"\b(не\s+знаю|не\s+понимаю|пофиг|не\s+важно|nothing|idk|dunno)\b",
    re.IGNORECASE,
)

# Cache embeddings для target seeds — 8 регионов, ленивая загрузка по first call.
_TARGET_EMB_CACHE: dict[str, list[float]] = {}


def _target_seed_text(state_key: str) -> str:
    """Семантический seed для cos_sim: 'Label. Advice' из 8-region map.

    Используется один раз для каждого state_key (затем в `_TARGET_EMB_CACHE`).
    Combine label + advice — label даёт topic, advice даёт описание ткани.
    """
    for entry in _STATES:
        if entry[0] == state_key:
            label = entry[7]
            advice = entry[8]
            return f"{label}. {advice}"
    return ""


def _target_embedding(state_key: str) -> Optional[list[float]]:
    """Lazy-load + cache embedding для target state. None при API failure."""
    cached = _TARGET_EMB_CACHE.get(state_key)
    if cached is not None:
        return cached
    seed = _target_seed_text(state_key)
    if not seed:
        return None
    try:
        from ..llm.api_backend import api_get_embedding
        emb = api_get_embedding(seed)
        if emb:
            _TARGET_EMB_CACHE[state_key] = emb
            return emb
    except Exception as e:
        log.debug(f"[analogies] target embedding failed for {state_key}: {e}")
    return None


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """Cos-similarity двух float-векторов. 0 если несовместимы."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _length_based_score(text: str) -> float:
    """Fallback на случай API failure / offline. Старый MVP."""
    L = len(text)
    if L < 30:
        return 0.3
    if L < 80:
        return 0.5
    return 0.8


def _resonance_score_fast(text: str) -> float:
    """TD #3 fast path — engagement gate + length-based score, no API call.

    Используется в `apply_response_async` для immediate response юзеру.
    Embedding-based upgrade происходит в background thread через
    `_resonance_score` (sync, ~2-3s latency на api_get_embedding).
    """
    s = (text or "").strip()
    L = len(s)
    if L < 5:
        return 0.0
    if _DISMISSIVE_RE.search(s):
        return 0.2 if L >= 30 else 0.0
    return _length_based_score(s)


def _resonance_score(text: str, target_state_key: Optional[str] = None) -> float:
    """Двухслойный resonance score: engagement gate + semantic similarity.

    Layer 1 — engagement gate (binary):
      - len < 5  → 0.0 (no input)
      - dismissive markers ("не знаю" etc) → cap 0.2 (engaged but rejected)

    Layer 2 — semantic (graded):
      - cos_sim(user_emb, target_seed_emb) → clamp to [0, 0.9]
      - Fallback на length-based если embedding API недоступен

    target_state_key=None → fallback на length-based (старый MVP path).
    Используется в legacy callers + parametrized tests.
    """
    s = (text or "").strip()
    L = len(s)

    # Layer 1 — engagement gate
    if L < 5:
        return 0.0
    if _DISMISSIVE_RE.search(s):
        return 0.2 if L >= 30 else 0.0

    # Layer 2 — embedding-based если есть target
    if target_state_key:
        try:
            target_emb = _target_embedding(target_state_key)
            if target_emb:
                from ..llm.api_backend import api_get_embedding
                user_emb = api_get_embedding(s)
                if user_emb:
                    sim = _cosine_sim(user_emb, target_emb)
                    return max(0.0, min(0.9, sim))
        except Exception as e:
            log.debug(f"[analogies] embedding scoring failed: {e}")

    # Fallback — length-based
    return _length_based_score(s)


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

    resonance = _resonance_score(text, target_state_key=question.target_state_key)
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
            new_val = clamp01(new_val)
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


def apply_response_async(question: Question, text: str, rgk: "РГК",
                           now: Optional[float] = None) -> dict:
    """TD #3: immediate optimistic return + background embedding-based blend.

    UI получает estimated resonance (length+gate) синхронно, может закрыть
    card без ожидания ~2-3s embedding API. Реальный chem blend + log
    happen в daemon thread через `apply_response`.

    Returns shape совместима с `apply_response`, но `axes_updated`/
    `axes_after` пустые — final blend не известно в момент return. Поле
    `background=True` — marker для UI / тестов что это estimate.
    """
    import threading
    if now is None:
        now = time.time()

    est = _resonance_score_fast(text)
    accepted = est >= 0.3
    alpha = 1.0 - MAX_BLEND_ALPHA * est
    user = rgk.user
    before = {
        "da":        float(user.gain.value),
        "serotonin": float(user.hyst.value),
        "ne":        float(user.aperture.value),
        "ach":       float(user.plasticity.value),
        "gaba":      float(user.damping.value),
    }

    threading.Thread(
        target=_apply_response_bg,
        args=(question, text, rgk, now),
        daemon=True,
        name="analogy-blend",
    ).start()

    return {
        "accepted": accepted,
        "resonance": round(est, 3),
        "target_state": question.target_state_key,
        "alpha": round(alpha, 3),
        "axes_updated": [],
        "axes_before": {k: round(v, 4) for k, v in before.items()},
        "axes_after": {},
        "background": True,
    }


def _apply_response_bg(question: Question, text: str, rgk: "РГК",
                         now: Optional[float]) -> None:
    """Daemon thread body — embedding scoring + chem blend + log."""
    try:
        apply_response(question, text, rgk, now=now)
    except Exception as e:
        log.warning(f"[apply_response_bg] failed: {e}")


# Public API: помечаем probe как emitted (caller вызывает после Dispatch.dispatch)
def mark_emitted(question: Question, now: Optional[float] = None):
    """Caller (cognitive_loop) вызывает после успешного workspace.add. Записывает
    в state + jsonl log для replay. Defensive — exceptions не пропускаем."""
    try:
        _record_emit(question, now=now)
    except Exception as e:
        log.warning(f"[analogies] mark_emitted failed: {e}")
