"""W16.3 → Slice 0e: bias calibration через personal posteriors (Rule 9).

Few-shot bias storage для tasks. До 2026-05-01 — отдельный JSON store с
hard-coded clamp (W16.3). После Slice 0e bias живёт в `РГК.personal_categories`
PersonalState posteriors per task category — continuous Bayesian update
от каждого completed task.

Поверх posterior сохранён few-shot interface для **cold-start seeding**:
юзер на onboarding оценивает 3-5 reference tasks → posterior mean
устанавливается на computed initial value, evidence_count seeded.
После — каждый complete_task feeds posterior через update_personal_category.

## Resonance reinterpretation (W16.3 концептуальная часть)

Beta-prior CI band (existing infra: `node["confidence_ci"]`) получает
семантику **«ширина полосы резонанса»**:

  - Узкий CI (Δ < 0.1)  → высокая Q-факторность, точная настройка
  - Широкий CI (Δ > 0.3) → низкая Q-факторность, расфокус
  - Средний (0.1..0.3)  → settling, идёт калибровка

Не новая метрика — другой lens на existing observable. UI tooltip может
mention это в graph viewer.

## Storage

`personal_categories[category]` — `PersonalState(mean, var, evidence)`,
serialized в `serialize_user()` под ключом `personal_categories`. См.
src/substrate/rgk.py.

Bias factor = `posterior.mean × 2` (mean=0.5 → bias=1.0 perfect calib;
mean=0.7 → 1.4× underestimation; mean=0.3 → 0.6× overestimation).

См. также:
  - docs/architecture-rules.md § Правило 9
  - planning/continuous-substrate.md § Slice 0e
  - docs/task-tracker-design.md §Калибровка сложности
"""
from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)

# Bias clamp коридор для real-world planning fallacy (preserved для UX).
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


# ── Posterior accessor (Slice 0e — replaces calibration.json) ─────────────

def get_bias_for_category(category: str) -> Optional[float]:
    """Bias factor для category из personal posterior.

    Returns: clamped bias ∈ [BIAS_MIN, BIAS_MAX] или None если posterior
    cold (evidence_count == 0). Caller получает None → должен использовать
    1.0 (no correction).

    Math: bias = posterior_mean × 2.0
        posterior 0.5 (perfect calibration prior) → bias 1.0
        posterior 0.7 (consistently under-estimating) → bias 1.4
        posterior 0.3 (consistently over-estimating) → bias 0.6
    """
    if not category:
        return None
    try:
        from ..substrate import get_global_rgk
        rgk = get_global_rgk()
    except Exception:
        return None
    state = rgk.personal_categories.get(category)
    if state is None or state.evidence_count == 0:
        return None
    bias = state.mean * 2.0
    return max(BIAS_MIN, min(BIAS_MAX, bias))


def has_calibration(category: str) -> bool:
    """True если posterior для category имеет evidence (was seeded или updated)."""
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
    """Few-shot seed для personal_categories[category] posterior.

    Принимает [(anchor, user_estimate), ...]. Anchor = из REFERENCE_TASKS,
    user_estimate = что юзер поставил на slider'е [0..1]. Linear fit → bias →
    seed posterior с computed initial mean (variance уменьшается через
    `evidence_count` симулированный = len(samples)).

    Returns: computed bias coefficient, либо None если samples invalid.
    """
    if not samples or len(samples) < MIN_FEW_SHOT_SAMPLES:
        return None
    bias = _compute_bias_from_samples(samples)
    if bias is None:
        return None
    try:
        from ..substrate import get_global_rgk
        from ..substrate.personal_state import PersonalState
        rgk = get_global_rgk()
    except Exception as e:
        log.warning(f"[calibration] cannot seed posterior: {e}")
        return bias
    # Convert bias factor → ratio_normalized ∈ [0, 1]:
    # bias 1.0 (no adjust) → mean 0.5; bias 2.0 → mean 1.0; bias 0.5 → mean 0.25
    initial_mean = max(0.0, min(1.0, bias / 2.0))
    # Initial variance reduced based on N samples — конvergence simulation.
    # Default category_default prior var ≈ 0.06; after few-shot уменьшим до ~0.02.
    initial_var = max(0.01, 0.06 / max(1, len(samples)))
    rgk.personal_categories[category] = PersonalState(
        mean=initial_mean,
        variance=initial_var,
        evidence_count=len(samples),
        axis_name="category_default",
    )
    log.info(f"[calibration] {category}: seeded posterior mean={initial_mean:.3f} "
             f"(bias={bias:.3f}) from {len(samples)} samples")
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
