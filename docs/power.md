# Power — единая ось измерения нагрузки и стоимости

Любое действие в Baddle — задача, ответ на сообщение, прочтение briefing'а, выполнение чек-ина — имеет **энергетическую стоимость**. Сейчас она моделируется отдельными скалярами: `estimated_complexity` для tasks, `cognitive_load_today` для capacity, `urgency` для signals, hardcoded `budget=5/hour` для dispatcher. Все они описывают **одно** явление, но без общей основы.

Power — **единая ось измерения** (что считаем) этих скаляров. Не product-feature, а **дисциплина measurement**: одни оси, одни inputs, один substrate.

> **Status (2026-05-01):** концепции зафиксированы; форма реализации перерабатывается под Правило 8 в continuous feedback-loop architecture. Текущая страница описывает concepts (что измеряем) и connection с substrate. Migration spec — [planning/continuous-substrate.md](../planning/continuous-substrate.md). Старая multiplicative-формула `Power = U × V × P × interest × chem_modulator` (история раздела ниже) — устарела как форма, концепты внутри неё остаются.

---

## Концепции (что Power измеряет)

Это **направления измерения**, primitive проекта. Bio-обоснованы, не калибруются — они и есть ground truth.

| Концепция | Что измеряет | Почему важно |
|---|---|---|
| **V (Volume / объём)** | Сколько шагов / переключений / контента нужно для completion | Большая задача физически тяжелее малой. Independent от сложности per-step. |
| **U (Uncertainty / неизвестные)** | Сколько неизвестных требует prediction в процессе | ВНС реагирует на неопределённость. Высокая U = высокая cogload даже при низкой V. |
| **P (Time pressure / сроки)** | Насколько сжаты сроки относительно норм | Compressed deadline активирует NE → стресс-loop. Open-ended цели → P нет. |
| **interest (мотивация)** | Engagement multiplier — сопротивление vs тяга | DA-related drive. Снижает субъективную стоимость в flow; повышает через procrastination в low-interest. |
| **chem_state (состояние юзера)** | Текущая ёмкость / усталость / chem-профиль | Та же задача в green vs red zone имеет разную реальную cost. Distributed effect. |
| **3 контура (phys / affect / cogload)** | Куда задача бьёт | Marathon vs reading code vs argument — разные контуры. Cost — vector, не скаляр. |
| **daily_spent (накопление)** | Что юзер реально потратил во времени | Activity log → integration of cost. Замыкает energy economy на уровне дня. |

**Каждая концепция — observable substrate'а**, не free parameter. Меняется только форма комбинирования.

---

## Векторность по контурам

3 контура capacity ([capacity-design.md](capacity-design.md)) уже даны: `phys / affect / cogload`. Power — **vector** по этим контурам, не скаляр:

```
Power_dev = (phys_dev, affect_dev, cogload_dev)  — отклонение от baseline per-contour
```

Готовка курицы по-французски:
- `phys_dev` высокий (моторика, многозадачность)
- `affect_dev` низкий (нет emotional load)
- `cogload_dev` средний (planning, timing)

Программирование сложного фичера:
- `phys_dev` минимальный (только сидение)
- `affect_dev` средний (frustration на bugs)
- `cogload_dev` высокий (deep mental work)

Per-контурный вердикт даёт точечные рекомендации: красный по cogload, зелёный по phys → разгрузить голову через моторику. Не «вы устали → ничего не делайте», а **где именно** перегружено.

---

## Форма (как Power концепции живут в continuous architecture)

### Что было (multiplicative chain) — устаревшая форма

Изначальная спецификация (2026-04-27):

```
Power = (U × V × P × interest_factor × chem_modulator)
P = max(1, (T_norm / T_actual)^γ)
```

С коэффициентами `γ ≈ 1.5-2.0`, `category_weights {phys: 0.3, affect: 0.5, cogload: 0.8}`, `chem_modulator()` с 8+ if/coeff, отдельным `bias_per_category EMA decay=0.9`. Эта форма — **архитектурный долг по Правилу 8** ([architecture-rules.md](architecture-rules.md)): требует калибровки коэффициентов, hardcoded thresholds, multiplicative chain без physical reason.

### Что станет (continuous feedback graph)

Концепции сохраняются, форма меняется:

| Концепт Power | Старая форма | Новая форма |
|---|---|---|
| V — объём задачи | scalar в произведении | continuous `V_dev ∈ [0, 1]` (отклонение от daily baseline), узел в feedback graph |
| U — неизвестные | scalar в произведении | continuous `U_dev` + `trend` (растёт ли неопределённость?) |
| P — time pressure | `(T_norm/T_actual)^γ` с free γ | continuous `P_dev` + linear weight + `active_if` gate (active при `deadline_near`) |
| interest | multiplier 0.5..1.5 | узел `interest_dev`, участвует в R1_Flow loop (`interest↑ → drive → progress↑`) |
| chem_state | `chem_modulator()` 8+ if/coeff | distributed edge gain modulation на edges feedback graph (а не multiplier на финальный скаляр) |
| 3 контура | `category_weights` hardcoded | 3 параллельных feedback graph с одинаковой топологией (один концепт, три substrate'а) |
| daily_spent | `_check_activity_cost` collector + Power.cogload aggregation | observable substrate'а `cogload_consumed_today`, loops читают directly |
| bias_per_category | offline EMA с `decay=0.9` | initial seed + continuous adaptation через `B4_Calibration` петлю |

**Каждая концепция → узел в feedback graph** с continuous `dev ∈ [0, 1]` + `trend ∈ [-1, 1]`. Связи между узлами — signed weighted edges с structural priors. Решения — competition доминантной петли + policy table.

Полный design — [planning/continuous-substrate.md § Slice 5](../planning/continuous-substrate.md). Кратко: 5 петель (R1_Flow / R2_Stress / B1_Homeostasis / B3_Recovery / B4_Calibration) определяются через weighted sum + `tanh`. POLICY_TABLE даёт `{filter, tone, suggest, budget_mode}` per dominant loop.

---

## Connection с substrate

Power концепции **выводятся из substrate** (РГК + cone), не из отдельных Power-полей:

| Power концепт | Substrate source | Где |
|---|---|---|
| V (объём) | task fields + activity_log integration | `tasks.estimated_complexity` × duration estimate |
| U (uncertainty) | LLM-классификация + `surprise_at_start` | `_check_user_surprise` в substrate |
| P (time pressure) | `task.deadline` + `time_remaining / work_remaining` | derived при start |
| interest | `valence` EMA + accept rate per category + explicit chip | `rgk.valence`, action memory scoring |
| chem_state | RGK 5-axis + balance + capacity_zone | `rgk.user.gain/hyst/aperture/...`, `rgk.balance()`, `rgk.project("capacity")` |
| 3 контура | capacity computation | `rgk.project("capacity")` per-contour |
| daily_spent | `_check_activity_cost` collector | substrate `cogload_consumed_today` observable |

**Никакого отдельного Power.state.** Все inputs — continuous observables substrate'а; loop activations читают их directly через `activate_loops(cone, rgk)`.

---

## Calibration — continuous, не offline

Старая форма требовала offline accumulation: `bias_per_category EMA` с `decay=0.9`, ожидание 20+ done tasks per category для convergence. Это **архитектурный долг** (Правило 8).

Новая форма: `B4_Calibration` петля **continuously модулирует sensitivity** loops через `sync_error trend`. При росте sync_error edge weights ведущих к рассинхрону drift'ят вниз; ведущих к компенсации — вверх. Нет «фазы калибровки» — есть continuous topological adaptation.

**Reference tasks library (W16.3)** остаётся — но как **initial seed weights** для loop activations per category (median-person prior), не как separate calibration concept. См. [calibration.md](calibration.md).

---

## Closure с dispatcher budget

Сейчас `Dispatcher.budget_per_window = 5/hour` — arbitrary константа.

В новой форме:

```
dominant_loop = select_dominant(activate_loops(cone, rgk))
budget = BUDGET_MAP[POLICY_TABLE[dominant_loop]["budget_mode"]]
```

`BUDGET_MAP` — декларативная таблица (expanded / derived / minimal / recovery / adaptive). Не magic constant, а derived от dominant loop. В R1_Flow → expanded; в R2_Stress → minimal; в B3_Recovery → recovery_only.

---

## Closure с capacity zones

Per-contour vector cost (P_phys, P_affect, P_cogload) сравнивается с continuous `capacity_dev` per contour (не bucket green/yellow/red в decision layer):

```
filter_strictness[contour] = tanh(2 × capacity_pressure[contour] - 1)  # smooth gradient
```

UI всё ещё показывает color через nearest-zone label (proximity к anchors), но **decisions** делаются на continuous gradient.

---

## Прогностическая сила (testable claims)

Если concepts корректны — наблюдаемые corollary остаются:

1. **HRV recovery × overnight insights** (W14.10 REM scout): хороший сон → больший workspace integration → утром `capacity_dev` низкий → больше signals пропускается через loose filter.

2. **Bias coefficient ≠ 1 per category** — predictable patterns user'а. После 2 мес use seed weights drift'ят к user-specific values через `B4_Calibration`.

3. **Workspace overflow** = sum of P_dev > capacity_pressure. Detector → suggest defer one task / break batch.

4. **balance() out of corridor** correlates с increased subjective cost — distributed edge gain modulation повышает loop activation на R2_Stress / B3_Recovery. Validation через `data/prime_directive.jsonl`.

---

## Storage = task lifecycle events

Из [task-tracker-design.md](task-tracker-design.md): `data/tasks.jsonl` append-only. Каждый event несёт substrate snapshot:

```jsonl
{"ts": ..., "action": "create", "id": ..., "text": ...,
 "category": ..., "U_dev": 0.6, "V_dev": 0.4, "P_dev": 0.3,
 "interest_dev": 0.7, "rgk_snapshot": {balance: 1.0, capacity_dev: 0.3}}
{"ts": ..., "action": "start", "id": ..., "rgk_snapshot": {...},
 "surprise_at_start": 0.42}
{"ts": ..., "action": "progress", "id": ..., "progress": 0.4,
 "drift": 0.85, "loop_activations": {R1_Flow: 0.6, ...}}
{"ts": ..., "action": "done", "id": ..., "actual_total_min": 80,
 "surprise_at_stop": 0.65, "loop_dominant_at_close": "B1_Homeostasis"}
```

Replay даёт текущий backlog + accumulated edge weights. Нет отдельного `Power.calibration` хранилища.

---

## Не только tasks — events

Power применима к любому event в системе. Каждый event имеет vector cost и contour:

| Event type | V source | U source | P source | Контур |
|---|---|---|---|---|
| `task` create | LLM или explicit | LLM or similar tasks | `T_norm/T_actual` (continuous) | category profile |
| `assist_reply` outgoing | response complexity | response uncertainty | depends on user state | cogload |
| `alert` push | dedup confidence | event surprise | `expires_at - now` | cogload |
| `briefing` morning | num sections | digest variance | `wake_window` | cogload + affect |
| `checkin` request | low | low | `time_to_evening` | cogload |
| `breathing_session` | low | low | low | phys + affect |
| `decision_prompt` | high | high (decision uncertainty) | depends on user | cogload + affect |

**Closed energy economy:**

```
event arrival → estimate Power (V/U/P/contour) от substrate
              → loop activations consider cost
              → policy filter emit/drop
emitted event → consumed budget = Power × time_to_attend
end of day → sum(Powers committed) ≈ cognitive_load_today
            → sync_error continuous calibration через B4
```

Это **closed energy economy** в Baddle — то что старые arbitrary скаляры приближали через 5 disconnected formulas.

---

## Что это **не**

- **Не отдельная подсистема.** Переинтерпретация existing observables через единую ось.
- **Не точная shipping-формула.** Loop weights — структурные приоры (bio-обоснованные), continuous adaptation через `sync_error` без отдельной калибровочной фазы.
- **Не product feature «оценка сложности» в UI.** Measure под капотом, влияет на dispatcher / scheduling / workspace. Юзер видит только последствия (briefing предложил 3 задачи вместо 5; alert не отправлен в high cogload_pressure).
- **Не замена manual estimation.** Юзер может выставить U/V/interest explicitly; chem_state + P считаются от substrate.
- **Не калибровка коэффициентов.** Структура feedback graph — bio-обоснованный prior, sync_error continuously модулирует edge weights в рантайме.

---

## История раздела

**2026-04-27.** Эволюция мысли (Игорь): «формула сложности задачи... по идее это разница между ожиданием и реальностью по Фристону. А вообще это чистая формула сколько энергии требуется за какой период».

**Первая форма:** multiplicative chain `Power = U × V × P × interest × chem_modulator` с γ exponent + chem_modulator() function + bias_per_category EMA. См. git history до 2026-05-01 — была попыткой быстро отмапить концепты на implementation. Содержала артефакты Правила 8 (free coefficients требующие калибровки).

**2026-05-01.** Игорь увидел: «количество пунктов "подождать данные откалибровать" — это не темп калибровки, это архитектурный долг». Sparked Правило 8 ([architecture-rules.md](architecture-rules.md)) и project-wide refactor от discrete buckets к continuous decision layer ([planning/continuous-substrate.md](../planning/continuous-substrate.md)). Power концепции остались как primitive проекта; форма перешла в continuous feedback graph.

---

## Связано

- [planning/continuous-substrate.md](../planning/continuous-substrate.md) — project-wide migration spec, Power formula → loop engine как Slice 5
- [docs/architecture-rules.md § Правило 8](architecture-rules.md) — discrete buckets как архитектурный долг
- [task-tracker-design.md](task-tracker-design.md) — storage layer (tasks.jsonl), создание/выполнение задач
- [capacity-design.md](capacity-design.md) — 3 контура (phys/affect/cogload) — Power vector mapping
- [rgk-spec.md](rgk-spec.md) — РГК-axes (DA/5HT/NE/ACh/GABA) — distributed edge gain modulation
- [friston-loop.md](friston-loop.md) — prediction error как driver автономного поведения; Power = power demand prediction
- [action-memory-design.md](action-memory-design.md) — calibration через accumulated bias-coefficient (reinterpreted как seed + continuous drift)
- [workspace.md](workspace.md) — batch-planning через cumulative power vs capacity
- [calibration.md](calibration.md) — W16.3 reference anchors как initial seed для loop weights
