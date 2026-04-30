"""W16.3 — Few-shot bias calibration для tasks.

Cold-start решение для bias correction: до того как накопится 30 samples
для long-term loop (см. planning/calibration/calibration-tasks.md), юзер
оценивает 3-5 reference tasks → linear fit → initial bias_coefficient
для category. Bias применяется в `select_tasks_for_briefing` через
`adjusted_complexity = estimated × bias`.

## Resonance reinterpretation (W16.3 концептуальная часть)

Beta-prior CI band (existing infra: `node["confidence_ci"]`) получает
семантику **«ширина полосы резонанса»**:

  - Узкий CI (Δ < 0.1)  → высокая Q-факторность, точная настройка
  - Широкий CI (Δ > 0.3) → низкая Q-факторность, расфокус
  - Средний (0.1..0.3)  → settling, идёт калибровка

Не новая метрика — другой lens на existing observable. UI tooltip может
mention это в graph viewer.

## Substrate

Storage: `data/calibration.json` shape:

```json
{
  "by_category": {
    "work":  {"bias": 1.4, "samples": 4, "method": "few_shot", "ts": 1234567890},
    "food":  {"bias": 0.95, "samples": 3, "method": "few_shot", "ts": 1234567899}
  },
  "global_bias": 1.2,                           ← вычисляется отдельно (Phase 3.1)
  "updated_at": 1234567890
}
```

См. также:
  - planning/calibration/calibration-tasks.md (long-term loop spec)
  - docs/task-tracker-design.md §Калибровка сложности
"""
from __future__ import annotations

import json
import logging
import time
from typing import Optional

from ..paths import DATA_DIR

log = logging.getLogger(__name__)

CALIBRATION_FILE = DATA_DIR / "calibration.json"

# Clamp на bias чтобы единичные huge outliers не крутили scheduling.
# Разумный коридор для real-world planning fallacy.
BIAS_MIN = 0.5
BIAS_MAX = 2.0

# Минимум samples для valid few-shot. Меньше = шум.
MIN_FEW_SHOT_SAMPLES = 3
MAX_FEW_SHOT_SAMPLES = 5


# ── Reference tasks library ────────────────────────────────────────────────
# Anchor complexity calibrated по среднему опыту: easy ~0.2-0.3, medium ~0.5,
# hard ~0.7-0.85. Юзер ставит свои estimates на тех же tasks → linear fit
# даёт bias relative к anchor scale.

REFERENCE_TASKS: dict[str, list[dict]] = {
    "work": [
        {"text": "ответить на 5-10 рутинных писем",       "anchor": 0.20},
        {"text": "встреча 1 час с подготовкой 30 мин",     "anchor": 0.40},
        {"text": "написать proposal на новую фичу 2-3 ч",  "anchor": 0.60},
        {"text": "разобрать сложный production bug 4-6 ч", "anchor": 0.80},
        {"text": "запустить новый продукт от нуля до beta", "anchor": 0.95},
    ],
    "health": [
        {"text": "выпить воду / принять витамины",        "anchor": 0.05},
        {"text": "получасовая прогулка",                   "anchor": 0.20},
        {"text": "тренировка 1 час средней интенсивности", "anchor": 0.50},
        {"text": "длинная пробежка / поход 3-4 ч",         "anchor": 0.75},
        {"text": "марафон / соревнование",                 "anchor": 0.95},
    ],
    "food": [
        {"text": "сделать чай или кофе",                   "anchor": 0.05},
        {"text": "разогреть готовое",                      "anchor": 0.15},
        {"text": "приготовить обычный обед 30-40 мин",     "anchor": 0.40},
        {"text": "готовка на 3-4 человек 1.5-2 ч",          "anchor": 0.65},
        {"text": "праздничный ужин с десертом",            "anchor": 0.85},
    ],
    "social": [
        {"text": "ответить в чате",                        "anchor": 0.10},
        {"text": "созвон 30 мин",                          "anchor": 0.30},
        {"text": "встреча на 2 часа",                      "anchor": 0.55},
        {"text": "семейный ужин на вечер",                 "anchor": 0.70},
        {"text": "организовать вечеринку 10+ человек",     "anchor": 0.90},
    ],
    "learning": [
        {"text": "прочитать статью 10 мин",                "anchor": 0.15},
        {"text": "разобрать туториал 1 час",               "anchor": 0.40},
        {"text": "сделать домашку 2-3 ч",                  "anchor": 0.55},
        {"text": "освоить новый framework 1-2 дня",        "anchor": 0.80},
        {"text": "пройти курс целиком",                    "anchor": 0.95},
    ],
}


def list_reference_tasks(category: str) -> list[dict]:
    """Reference tasks для UI калибровки. Возвращает 5 tasks per category
    или [] если category неизвестна. Каждая task: {text, anchor}."""
    return list(REFERENCE_TASKS.get(category) or [])


# ── Storage ────────────────────────────────────────────────────────────────

def _load() -> dict:
    if not CALIBRATION_FILE.exists():
        return {"by_category": {}, "global_bias": None, "updated_at": None}
    try:
        return json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        log.warning(f"[calibration] load failed: {e}")
        return {"by_category": {}, "global_bias": None, "updated_at": None}


def _save(data: dict) -> None:
    try:
        CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        CALIBRATION_FILE.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as e:
        log.warning(f"[calibration] save failed: {e}")


def get_bias_for_category(category: str) -> Optional[float]:
    """Возвращает bias_coefficient для category или None если не калиброван.

    Caller получает None → должен использовать 1.0 (no correction).
    """
    data = _load()
    entry = (data.get("by_category") or {}).get(category)
    if not entry:
        return None
    bias = entry.get("bias")
    if bias is None:
        return None
    try:
        return float(bias)
    except (TypeError, ValueError):
        return None


def has_calibration(category: str) -> bool:
    """True если для category уже есть calibration entry."""
    return get_bias_for_category(category) is not None


# ── Few-shot fit ───────────────────────────────────────────────────────────

def _compute_bias_from_samples(samples: list[tuple[float, float]]) -> Optional[float]:
    """Linear fit bias = mean(anchor / user_estimate).

    samples: [(anchor, user_estimate), ...]. Filter где user_estimate < 0.05
    (чтобы не делить на ноль и не получить giant bias). После fit clamp в
    [BIAS_MIN, BIAS_MAX].

    Returns None если недостаточно valid pairs (< 2).
    """
    valid = [(a, u) for a, u in samples if u >= 0.05]
    if len(valid) < 2:
        return None
    ratios = [a / u for a, u in valid]
    mean = sum(ratios) / len(ratios)
    return max(BIAS_MIN, min(BIAS_MAX, mean))


def set_initial_bias(category: str,
                      samples: list[tuple[float, float]]) -> Optional[float]:
    """Принять few-shot samples → compute bias → save в storage.

    samples: [(anchor, user_estimate), ...]. Anchor = из REFERENCE_TASKS,
    user_estimate = что юзер поставил на slider'е [0..1]. После N samples
    (3-5 typical) → linear fit → save.

    Returns: computed bias coefficient, или None если samples invalid.
    """
    if not samples or len(samples) < MIN_FEW_SHOT_SAMPLES:
        return None
    bias = _compute_bias_from_samples(samples)
    if bias is None:
        return None

    data = _load()
    by_cat = data.setdefault("by_category", {})
    by_cat[category] = {
        "bias":    round(bias, 3),
        "samples": len(samples),
        "method":  "few_shot",
        "ts":      time.time(),
    }
    data["updated_at"] = time.time()
    _save(data)
    log.info(f"[calibration] {category}: bias={bias:.3f} from {len(samples)} samples")
    return bias


def adjusted_complexity(estimated: Optional[float], category: Optional[str]) -> float:
    """Apply bias correction: estimated × bias_for_category.

    estimated=None → 0.5 (default «обычная»). Без calibration → bias=1.0.
    Clamp в [0, 1].
    """
    raw = 0.5 if estimated is None else float(estimated)
    bias = get_bias_for_category(category or "") if category else None
    if bias is None:
        return max(0.0, min(1.0, raw))
    return max(0.0, min(1.0, raw * bias))
