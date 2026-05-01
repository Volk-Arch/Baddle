# Calibration — bias correction для tasks complexity

Юзер оценивает сложность задачи **при создании** (`task.estimated_complexity ∈ [0, 1]`). Это субъективная оценка, **систематически смещённая**:

- Большинство людей **недооценивают** работу (planning fallacy, Buehler 1994).
- Под-оценка не равномерна — work tasks underестимируются сильнее чем food.
- Bias меняется со временем (опыт + контекст).

Без коррекции — auto-scheduling в `select_tasks_for_briefing` (capacity_pressure → max_complexity порог) ведёт к перегрузке. С коррекцией — порог становится **realistic** для конкретного юзера.

---

## Контракт

```
adjusted_complexity = estimated_complexity × bias_coefficient(category)
```

`bias_coefficient` derived from `РГК.personal_categories[category]` PersonalState posterior:

```
bias = posterior_mean × 2.0
       posterior 0.5 (neutral prior) → bias 1.0 (no correction)
       posterior 0.7 (consistently under-estimating) → bias 1.4
       posterior 0.3 (consistently over-estimating) → bias 0.6
```

Clamp в `[0.5, 2.0]` — safety bounds против outliers ([src/storage/calibration.py](../src/storage/calibration.py)).

---

## Как заполняются posteriors (Slice 0e)

Per-category PersonalState — substrate primitive по [Правилу 9](architecture-rules.md). Online Bayesian update через task feedback:

1. Юзер creates task → `task.estimated_complexity` записывается.
2. Юзер completes task → `tasks.complete_task` собирает `task_estimation_ratio = clamp(actual_duration / estimated_duration / 2, 0, 1)` (`2.0` denominator implicit assumption «2× = max meaningful bias»).
3. Observation feeds `РГК.personal_categories[category].update(observation)` — Bayesian posterior update пропорциональный evidence quality.
4. После ~5-10 completed tasks per category posterior сходится к user-specific bias.

Cold start: posterior = `(mean=0.5, variance=0.06)` median-person prior из `src/substrate/median_person.json` § `category_default`. Behavior → bias=1.0 (no correction) пока evidence не накопится.

---

## Apply в scheduling

[src/storage/tasks.py:select_tasks_for_briefing](../src/storage/tasks.py):

```python
from .calibration import adjusted_complexity

filtered = [
    t for t in candidates
    if adjusted_complexity(
        t.get("estimated_complexity"),
        t.get("category"),
    ) <= derived_max_complexity
]
```

`adjusted_complexity(estimated, category)` clamp'ится в `[0, 1]`. Без posterior evidence — bias=1.0 (no correction).

---

## Resonance reinterpretation

Beta-prior CI band (existing infrastructure: posterior `variance`) получает physics-correct semantic:

> Узкий CI (Δ < 0.1) → высокая Q-факторность, точная настройка
> Широкий CI (Δ > 0.3) → низкая Q-факторность, расфокус
> Средний (0.1..0.3) → settling, идёт калибровка

Это **не новая метрика**, другой lens на existing observable. Calibration — это процесс сужения полосы резонанса до того момента когда CI достаточно узкий чтобы решения были confident.

---

## Что было раньше (закрыто)

- **W16.3 few-shot cold-start** (2026-04-30): юзер ставил оценки 5 reference tasks per category, linear fit → bias saved в `data/calibration.json`. UI ⚖ modal в `/` cmd menu.
- **Phase 3.1 long-term loop** (planning/calibration/calibration-tasks.md): отдельный compute step через `surprise_at_start / estimated_complexity` ratio.

Оба absorbed в **Slice 0e** (2026-05-01): per-category PersonalState posteriors заменили offline EMA + JSON storage. `data/calibration.json` удалён, REFERENCE_TASKS + `/tasks/calibrate` routes сняты, calibration UI modal убран. Continuous Bayesian update through task feedback — нет separate calibration phase.

---

## Связанное

- [docs/architecture-rules.md § Правило 9](architecture-rules.md) — substrate parameters это posteriors (фундамент Slice 0)
- [planning/continuous-substrate.md § Slice 0e](../planning/continuous-substrate.md) — task feedback flow
- [docs/task-tracker-design.md](task-tracker-design.md) §Калибровка сложности — место в Action Memory
- [src/storage/calibration.py](../src/storage/calibration.py) — реализация
- [src/storage/tasks.py](../src/storage/tasks.py) `complete_task` + `select_tasks_for_briefing`
