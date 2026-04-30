# Calibration — bias correction для tasks complexity

> Как Baddle учитывает personal planning fallacy при scheduling задач.
>
> **W16.3 ✅ done 2026-04-30** — cold-start few-shot mechanism. Long-term loop ([Phase 3.1](../planning/calibration/calibration-tasks.md)) — pending data accumulation.

## Проблема

Юзер оценивает сложность задачи **при создании** (`task.estimated_complexity ∈ [0, 1]`). Это субъективная оценка, **систематически смещённая**:

- Большинство людей **недооценивают** работу (planning fallacy, Buehler 1994).
- Под-оценка не равномерна — work tasks underестимируются сильнее чем food.
- Bias меняется со временем (опыт + контекст).

Без коррекции — auto-scheduling в `select_tasks_for_briefing` (зона capacity → max_complexity порог) ведёт к перегрузке. С коррекцией — порог становится **realistic** для конкретного юзера.

**Контракт:**

```
adjusted_complexity = estimated_complexity × bias_coefficient(category)
```

`bias_coefficient`:
- `1.0` — нет смещения, оценки точные
- `> 1.0` — недооцениваешь (multiplier > 1, реальная сложность выше)
- `< 1.0` — переоцениваешь

Clamp в `[0.5, 2.0]` — чтобы единичные outliers не двигали scheduling.

## Two-tier подход

### Tier 1: Few-shot cold-start (✅ W16.3)

**Когда применяется:** новый юзер, новая category, не накопилось 30+ samples для long-term loop.

**Как работает:**
1. Юзер открывает ⚖ command в `/` cmd menu → modal
2. Выбирает category → загружаются 5 reference tasks с anchor complexity (hand-tuned baseline)
3. Ставит свою оценку слайдером 0..1 на каждой
4. Submit → `POST /tasks/calibrate` → linear fit → bias_coefficient saved

**Linear fit:**
```python
bias = mean(anchor / user_estimate)  # filter user_estimate < 0.05
bias = clamp(bias, 0.5, 2.0)
```

**Reference tasks library** — [src/storage/calibration.py:REFERENCE_TASKS](../src/storage/calibration.py). 5 tasks × 5 categories (work/health/food/social/learning):

```python
"work": [
    ("ответить на 5-10 рутинных писем",       0.20),
    ("встреча 1 час с подготовкой 30 мин",    0.40),
    ("написать proposal на новую фичу 2-3 ч", 0.60),
    ("разобрать сложный production bug 4-6 ч", 0.80),
    ("запустить новый продукт от нуля до beta", 0.95),
]
```

Anchors hand-tuned по среднему опыту: easy ~0.2-0.3, medium ~0.5, hard ~0.7-0.85.

### Tier 2: Long-term loop (⏳ Phase 3.1, pending data)

После 30+ completed tasks с парами `(estimated, surprise_at_start)` — `compute_user_bias()` пересчитывает bias из реальных данных. См. [planning/calibration/calibration-tasks.md](../planning/calibration/calibration-tasks.md) для phase rollout.

```python
bias = mean(activity.surprise_at_start / task.estimated_complexity)
       по последним N done tasks
```

`surprise_at_start` — фактическая PE из РГК на момент activity start. Independent measurement «насколько задача оказалась сложнее ожидаемого».

## Storage

`data/calibration.json`:
```json
{
  "by_category": {
    "work":  {"bias": 1.4,  "samples": 5, "method": "few_shot", "ts": 1727704800},
    "food":  {"bias": 0.95, "samples": 5, "method": "few_shot", "ts": 1727704899}
  },
  "global_bias": null,
  "updated_at": 1727704899
}
```

`method` фиксирует источник bias (`few_shot` vs future `long_term_loop`). `global_bias` — fallback для category без personal entry.

## Apply в scheduling

[src/storage/tasks.py:select_tasks_for_briefing](../src/storage/tasks.py):

```python
from .calibration import adjusted_complexity

filtered = [
    t for t in candidates
    if adjusted_complexity(
        t.get("estimated_complexity"),
        t.get("category"),
    ) <= cfg["max_complexity"]
]
```

`adjusted_complexity(estimated, category)` clamp'ится в `[0, 1]`. Без calibration entry — bias=1.0 (no correction).

## Resonance reinterpretation

Beta-prior CI band (existing infrastructure: `node["confidence_ci"]`) получает physics-correct semantic из W16.3:

> Узкий CI (Δ < 0.1)  → высокая Q-факторность, точная настройка
> Широкий CI (Δ > 0.3) → низкая Q-факторность, расфокус
> Средний (0.1..0.3)   → settling, идёт калибровка

Это **не новая метрика**, другой lens на existing observable. Calibration — это процесс сужения полосы резонанса до того момента когда CI достаточно узкий чтобы решения были confident.

## API endpoints

```
GET  /tasks/calibrate/reference/<category>
       → { ok, category, items: [{text, anchor}], count, already_calibrated }

POST /tasks/calibrate
     body: { category, samples: [{anchor, estimate}] }
       → { ok, bias, samples_count, category } | 400 / 500
```

## UI

`/` cmd menu → ⚖ «calibrate complexity» → modal с category dropdown + 5 sliders + submit. Result показывает bias + interpretation:
- `bias > 1` → «недооцениваешь ×N»
- `bias < 1` → «переоцениваешь ×(1/N)»
- `bias ≈ 1` → «оценки точные»

Currently — recalibration overwrites entry. Per-category «уже калиброван» indicator visible only внутри modal на reload.

## Связанное

- [planning/calibration/calibration-tasks.md](../planning/calibration/calibration-tasks.md) — long-term loop spec (Phase 3.1+)
- [task-tracker-design.md](task-tracker-design.md) §Калибровка сложности — место в Action Memory
- [src/storage/calibration.py](../src/storage/calibration.py) — реализация
- [src/storage/tasks.py](../src/storage/tasks.py) `select_tasks_for_briefing` — apply
- [src/io/routes/tasks.py](../src/io/routes/tasks.py) — endpoints
