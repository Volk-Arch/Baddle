# Task Complexity Calibration — bias correction loop

> Phase 3 of [task-tracker-design.md](../docs/task-tracker-design.md). Spec
> предполагал «через месяц use'а — данные для сравнения» — этот документ
> детализирует mechanism + phase rollout + open вопросы.

---

## Идея

Пользователь оценивает сложность задачи **при создании** (`estimated_complexity ∈ [0, 1]`). Это субъективная оценка, **систематически смещённая**:

- Большинство людей **недооценивают** работу (planning fallacy, Buehler 1994).
- Под-оценка не равномерна — work tasks underестимируются сильнее чем food.
- Bias меняется со временем (опыт + контекст).

Без коррекции — auto-scheduling (зона → max_complexity порог) ведёт юзера к перегрузке. С коррекцией — порог становится **realistic** для конкретного юзера.

**Контракт:**

```
realistic_complexity(t) = estimated_complexity(t) × bias_coefficient(user)

где bias_coefficient = mean(surprise_at_start) / mean(estimated_complexity)
                       по последним N completed tasks
```

`surprise_at_start` (фактическая PE из РГК на момент activity start) — независимое измерение «насколько задача оказалась сложнее или проще ожидаемого».

---

## Data inputs (готовы)

| Поле | Где пишется | Когда |
|------|-------------|-------|
| `task.estimated_complexity` | `tasks.add_task` или `update_task_complexity` (retro prompt) | при создании или вечернее ретро |
| `activity.surprise_at_start` | `activity_log.start_activity` snapshot из `_rgk.project("user_state")["imbalance"]` | при старте activity (linked к task через `_task_id`) |
| `activity.surprise_at_stop` | `activity_log.stop_activity` snapshot | при stop |
| `activity.surprise_delta` | computed в `_replay()` | derived |
| `activity.task_id` | `start_activity(_task_id=...)` | при manual stop / auto-link |

**W12 part А polish (2026-04-30) добавила:**
- Estimate prompt в evening retro для tasks без `estimated_complexity`.
- `update_task_complexity` API + endpoint.
- Auto-link manual activity → existing task → activity.task_id заполняется автоматически.

После 1-2 мес use → собирается достаточно (estimated, surprise_at_start) пар для статистически значимого bias compute.

---

## Phase rollout

### Phase 3.1 — Bias compute (`compute_user_bias()`) ⏳ pending data

```python
def compute_user_bias(min_samples: int = 30) -> Optional[float]:
    """Returns coefficient или None если samples < min_samples.

    Pairs: tasks с estimated_complexity != None и linked activity с
    surprise_at_start. Bias = mean(actual / estimated).

    actual = activity.surprise_at_start (PE при старте — proxy для
    «как задача ощущалась когда взялся»).
    estimated = task.estimated_complexity (что юзер думал когда создавал).

    Bias = 1.0 — нет смещения. > 1.0 — недооценивает (multiplier > 1).
    < 1.0 — переоценивает.
    """
    pairs = []
    state = tasks._replay()["tasks"]
    activities = activity_log._replay()
    for t in state.values():
        if t.get("estimated_complexity") is None:
            continue
        # Find linked activity
        linked = [a for a in activities.values()
                  if a.get("task_id") == t["id"]]
        if not linked:
            continue
        actual = max(a.get("surprise_at_start", 0) for a in linked)
        if actual <= 0:
            continue
        pairs.append((actual, t["estimated_complexity"]))

    if len(pairs) < min_samples:
        return None
    ratios = [a / e for a, e in pairs if e > 0.05]
    return sum(ratios) / len(ratios) if ratios else None
```

**Cap:** clamp в `[0.5, 2.0]` чтобы единичные outliers не двигали.

### Phase 3.2 — Per-category bias (опц)

Если accumulated data позволит — bias per category (`work` / `food` / `health` / ...). Spec phase 1 — global, phase 2 — categorical.

```python
def compute_user_bias_by_category() -> dict[str, float]:
    """{category: coefficient}. `_global` ключ для default."""
```

### Phase 3.3 — Apply correction в auto-scheduling

`select_tasks_for_briefing` сейчас filterит по `estimated_complexity ≤ max_complexity`. После Phase 3 — сначала умножает на bias:

```python
def _adjusted_complexity(task: dict, bias: float) -> float:
    raw = task.get("estimated_complexity") or 0.5
    return min(1.0, raw * bias)

# В select_tasks_for_briefing:
bias = compute_user_bias() or 1.0
filtered = [t for t in candidates
            if _adjusted_complexity(t, bias) <= cfg["max_complexity"]]
```

### Phase 3.4 — Periodic recompute (cron)

`compute_user_bias` дёргается раз в неделю — slow value, не нужен per-tick. Cache в `data/calibration.json`:

```json
{
  "global_bias": 1.34,
  "by_category": {"work": 1.5, "food": 0.9, "_global": 1.34},
  "computed_at": 1717603200,
  "samples_count": 47
}
```

**Cron:** `_check_calibration_recompute` в bookkeeping (раз в неделю или после N новых completed tasks).

### Phase 3.5 — UI signal (опц)

В backlog показывать «realistic» complexity — `🟡 0.5 → 🔴 0.7 (×1.4)` для transparency. Опц tooltip объясняет «учитываем твою историю недооценки».

---

## Open questions

1. **`surprise_at_start` как proxy для actual complexity** — аппроксимация. PE снимок в момент start ≠ полная сложность задачи. Но это лучшее объективное измерение которое у нас есть.
2. **Min sample size** — 30 точек = ~1 мес use при 1 task/day. Можно начать с 20 для earlier feedback, но больше шум.
3. **Outlier handling** — единичные huge surprise events двигают mean. Median? Clamp на ratio?
4. **Drift over time** — bias может меняться (новый job, life context). Окно последних 60 дней, не all-time?
5. **Bootstrap confidence interval** — показывать `bias = 1.34 ± 0.2` чтобы UI не переоценивал коррекцию при малой выборке.

---

## Estimate

- Phase 3.1 (compute_user_bias) — ~1ч + tests
- Phase 3.2 (per-category) — ~30 мин
- Phase 3.3 (apply в select_tasks_for_briefing) — ~20 мин
- Phase 3.4 (cron + persistence) — ~30 мин
- Phase 3.5 (UI signal) — ~30 мин

**Total ~3ч,** но **блокирует pending data** — реалистично делать после 4-6 недель use'а с estimate-prompt'ом каждый вечер. До тех пор: passive accumulation, инфра готова.

---

**Связано:** [task-tracker-design.md](../docs/task-tracker-design.md) §Калибровка сложности, [capacity-design.md](../docs/capacity-design.md) §Дневная метрика, [src/storage/tasks.py](../src/storage/tasks.py) `update_task_complexity` + `list_needing_estimate`.
