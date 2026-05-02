# Три уровня: цель / задача / действие

> Зачем: разделить **намерение** (что хочется), **план** (что собираемся делать) и **факт** (что произошло). Без этой границы любые попытки автоматически связать «вёрстку» с «работать 8ч в день» превращаются в гадание. С ней — три ясных слоя с одним каналом записи прогресса.

---

## Три слоя

| Слой | Storage | Семантика | Lifecycle |
|---|---|---|---|
| **Цель** (goal) | [`data/goals.jsonl`](../src/storage/goals_store.py) | Что хочется добиться или удержать. Долгоживущая. | `kind ∈ {oneshot, recurring, constraint}`. oneshot закрывается `complete/abandon`. recurring всегда open — instances копятся. constraint всегда open — violations копятся. |
| **Задача** (task) | [`data/tasks.jsonl`](../src/storage/tasks.py) | Конкретный work-item с estimated complexity / duration / Power inputs. План на «что именно сделаем». | `backlog → scheduled → in_progress → done / deferred / abandoned`. Имеет `parent_goal_ids: list[str]` — какие цели задача декларативно покрывает. |
| **Действие** (activity) | [`data/activity_log.jsonl`](../src/storage/activity_log.py) | Реальный trace «что я сейчас делаю». Ground truth времени и категорий. | `start → switch / stop`. Имеет `task_id?` если запущена через `tasks.start_task`. |

---

## Связи

```
                  (declares intent)              (records event)
   GOAL  ◀──── task.parent_goal_ids ──── TASK    ◀──── activity.task_id ──── ACTIVITY
     ▲                                                                            │
     │                                                                            │
     └─────────── record_instance / record_violation (LLM match by name) ─────────┘
                       (records progress, primary path)
```

Ключевое правило: **goal progress пишется ТОЛЬКО из activity_log** через два моста:

1. `try_match_recurring_instance(activity_name)` — на каждый `/activity/start` LLM сравнивает имя с `kind=recurring` целями. При confidence ≥ 0.7 → `record_instance(goal_id)`.
2. `try_detect_constraint_violation(activity_name)` — параллельно LLM-скан против `kind=constraint`. Match → `record_violation(goal_id)`.

`task.parent_goal_ids` — **декларация намерения**, не канал прогресса. Field живёт для UI badges, отчётности «эту задачу я завёл ради цели X», и future analytics («какие задачи реально закрывают какие цели»). Сам факт `complete_task` **не** инкрементит recurring goal.

---

## Use case: вёрстка

| Слой | Запись |
|---|---|
| Цель | «работать 8 часов и не больше» — `kind=constraint` (cap), либо `kind=recurring` (target) |
| Задача | «сделать вёрстку» с `parent_goal_ids=[work-cap-id]`, V/U/contours оценены |
| Действие | «делал вёрстку» — `start_activity` → `task_id` ссылка на задачу |

Что попадает в goal:
- При `start_activity("делал вёрстку")` через `tasks.start_task`:
  - LLM match по имени → если matches recurring цель «работать 8 часов» — `record_instance` (минута учитывается через duration на stop)
  - LLM scan → если constraint cap нарушен (текущий day_total > 8h) — `record_violation`
- Через `task.parent_goal_ids` — UI badge (`♻ работать 8ч`) для display.

---

## Use case: «поужинал роллами» (без задачи)

| Слой | Запись |
|---|---|
| Цель | «кушать 3 раза в день» (recurring) + «здоровое питание» (constraint) |
| Задача | — (нет, ad-hoc) |
| Действие | `start_activity("поужинал роллами")` |

Что попадает в goal:
- `try_match_recurring_instance` → matches «кушать 3 раза» → `record_instance`
- `try_detect_constraint_violation` → matches «здоровое питание» → `record_violation`

Цели обновляются **без участия task** — direct path activity → goal. Это ключевая фича модели: **не каждый прогресс требует предварительной задачи**.

---

## Зачем `parent_goal_ids` если goal progress идёт через activity

Три причины:

1. **UI affordance.** Badge на task показывает «эту задачу я завёл ради этих целей». Без линка — забывается зачем.
2. **Будущий LLM-bypass.** Если task имеет explicit `parent_goal_ids` — можно skip LLM match при start_activity (goals уже известны). Сейчас не реализовано (см. § Deferred).
3. **Аналитика.** «Какие задачи реально продвигают какую цель» — даёт сигнал «эта задача формально под целью X, но closing её не двигает цель → плохая декомпозиция».

---

## Multi-goal: одна задача / одно действие → несколько целей

После todo-20: `parent_goal_ids: list[str]` — задача может одновременно покрывать несколько целей.

Пример: «приготовить ужин для семьи» → `[goal-eat-3x, goal-healthy-food, goal-family-time]`. Три типа: recurring + constraint + recurring. UI показывает три badge.

LLM-extension `/tasks/suggest-power` (todo-20) при classify возвращает `{covers: [ids], violates: [ids]}` относительно текущих open целей — pre-fills multi-select + warning chip.

Activity-level `try_match_recurring_instance` пока возвращает **один** matching goal_id (первый ≥ conf 0.7) — это **gap** (см. § Deferred). При unified multi-goal world activity тоже должна fan-out на несколько recurring целей.

---

## Жизненный цикл синхронизации

```
[user types task in UI]
   ↓
add_task(text, parent_goal_ids?, ...)         declarative intent saved
   ↓
[user clicks ▶ / activity start]
   ↓
tasks.start_task(tid)
   ↓
activity_log.start_activity(name=task.text, task_id=tid)
   ↓
LLM match → record_instance / record_violation     progress recorded
   ↓
[user clicks ✓]
   ↓
tasks.complete_task(tid)
   → emit_task_outcome("complete")     // power/interest substrate
   → emit_task_completion(category)    // recovery tracker (Slice 5d)
   ↓
[task done; goal progress already накоплен через activity-mosты]
```

```
[user types ad-hoc activity]
   ↓
/activity/start { name: "поужинал роллами" }
   ↓
start_activity                          no task_id
   ↓
LLM match → record_instance / record_violation     progress recorded
```

В обоих сценариях finальная точка одна и та же: `record_instance` / `record_violation` на goal. Это и есть **единый канал прогресса**.

---

## Правила (контракт для будущих изменений)

1. **Goal progress пишется только из activity_log layer.** Никаких прямых `record_instance` из `tasks.complete_task` или checkin-ов. Если нужно засчитать прогресс — это **факт**, его место в activity_log.
2. **Task lifecycle не влияет на goal progress.** Task `done` без activity = «передумал, ничего не сделал». Если был activity — прогресс уже учтён через мост.
3. **`parent_goal_ids` — статическая декларация.** Меняется через `set_task_goals(tid, ids)`. Не записывается в goals.jsonl как прогресс.
4. **Activity без task — first-class citizen.** Вся LLM-bridge работает одинаково для linked/unlinked activity. Не требуется создавать «фантомную task» чтобы зарегистрировать прогресс.
5. **Никаких goal_id в RGK observations.** Substrate тренируется по category-level (`personal_categories[cat]`), не goal-level. Goals слишком долгоживущие/изменчивые, чтобы на них учиться.

---

## Симметрия start (start activity = start task для default flow)

**По умолчанию `/activity/start` создаёт task если matching task не найден.** Это симметрия: если жмёшь ▶ на task → активность создаётся; если пишешь имя в activity tracker → task создаётся. Один и тот же state в backlog после Start.

Lookup chain в `/activity/start`:

1. **Exact match** — `find_active_task_by_text(name)` (lowercase trimmed) → линкуем в существующую task.
2. **Fuzzy match** — `find_active_task_fuzzy(name, threshold=0.75)` через `difflib.SequenceMatcher`. «Приготовил ужин» матчится на «ужин с семьёй».
3. **Auto-create** — иначе создаётся новая task с этим name + category, стартуется через `tasks.start_task`.
4. **Skip auto-create** если:
   - Caller передал явный `auto_create_task=false`, ИЛИ
   - `is_break_activity(name)` = True (паузы/перерывы — не tasks; keyword check `пауз / перерыв / отдых / кофе / break / pause / rest / coffee`).

UI checkbox `+ в backlog` теперь **checked by default**. User может снять для break-activity которые auto-detect не поймал.

**Что это даёт user'у:** consistent state — каждое реальное «делание» имеет task запись, без необходимости отдельно planning перед start. Activity без task остаётся возможным для пауз и quick-logs (например через explicit uncheck).

---

## Deferred — gaps закрытые на будущее

| Gap | Что | Когда закрывать |
|---|---|---|
| **Multi-recurring fan-out** | `try_match_recurring_instance` возвращает один matching goal. При перекрывающихся recurring («кушать 3 раза» + «семейный ужин») — записывается только один. | Когда появятся реальные перекрывающиеся recurring у user'а. Тривиальное расширение на list. |
| **Bypass LLM при explicit links** | `start_activity` через task с `parent_goal_ids` — всё равно делает LLM match. Лишний call + риск false positive когда intent явный. | Когда LLM call станет узким местом (~латентность активити). Pure optimization. |
| **Constraint cap detection** | «работать 8 часов и не больше» — это cap. `try_detect_constraint_violation` сравнивает с keyword'ами constraint, не с aggregate (day_total). Нужен separate detector «cumulative cap exceeded». | Когда cap-style constraints появятся в user goals. |
| **Task ↔ goal coverage analytics** | Нет аггрегата «какой % done tasks с linked goal X реально записал goal instance через activity». Полезно для «эта декомпозиция работает / не работает». | Когда накопится 1-2 месяца data. |

---

## Связано

- [task-tracker-design.md](task-tracker-design.md) — task layer detail
- [storage.md § Goals](storage.md) — goal layer detail
- [src/storage/activity_log.py § try_match_recurring_instance](../src/storage/activity_log.py) — LLM bridge
- [src/process/intent_router.py](../src/process/intent_router.py) — LLM classifier который вызывается из bridge
- [docs/power.md](power.md) — Power inputs (V/U/interest/contours) — orthogonal layer на task
