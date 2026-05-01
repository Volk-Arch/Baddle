# Power — единая ось измерения нагрузки и стоимости

Любое действие в Baddle — задача, ответ на сообщение, прочтение briefing'а, выполнение чек-ина — имеет **энергетическую стоимость**. Сейчас она моделируется отдельными скалярами: `estimated_complexity` для tasks, `cognitive_load_today` для capacity, `urgency` для signals, hardcoded `budget=5/hour` для dispatcher. Все они описывают **одно** явление, но без общей основы.

Power — **единая ось измерения** (что считаем) этих скаляров. Не product-feature, а **дисциплина measurement**: одни оси, одни inputs, один substrate.

> **Status (2026-05-01, обновлено):** концепции зафиксированы; форма реализации под двумя правилами — [Правило 8](architecture-rules.md) (continuous decision layer) и [Правило 9](architecture-rules.md) (substrate parameters это personal posteriors, не stored constants). Текущая страница описывает concepts (что измеряем) и connection с personal substrate. Migration spec — [planning/continuous-substrate.md](../planning/continuous-substrate.md). Старая multiplicative-формула `Power = U × V × P × interest × chem_modulator` (история раздела ниже) — устарела как форма, концепты внутри неё остаются.

**Two-layer split реализации:**
- **Power inputs (data layer)** — V, U, P, interest, contours как task fields в `data/tasks.jsonl`. Не зависит от continuous-substrate refactor. Реализуется первым (≈3-4ч).
- **Power activation (logic layer)** — loop engine, dispatcher integration, cost projection vs personal capacity. Зависит от continuous-substrate Slice 0 (PersonalState) + Slice 5 (loop engine). После шага.

Inputs выживают любой refactor — V/U/P/interest/contours концептуально правильны независимо от формы activation. Не пишем activation в multiplicative форме как fallback — это закрепит подгонки.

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

### Что станет (continuous feedback graph + personal posteriors)

Концепции сохраняются, форма меняется:

| Концепт Power | Старая форма | Новая форма |
|---|---|---|
| V — объём задачи | scalar в произведении | continuous `V_dev ∈ [0, 1]` (отклонение от **personal** daily baseline), узел в feedback graph |
| U — неизвестные | scalar в произведении | continuous `U_dev` + `trend` (растёт ли неопределённость?) |
| P — time pressure | `(T_norm/T_actual)^γ` с free γ | continuous `P_dev` + linear weight + `active_if` gate (active при `deadline_near`) |
| interest | multiplier 0.5..1.5 | узел `interest_dev`, участвует в R1_Flow loop (`interest↑ → drive → progress↑`) |
| chem_state | `chem_modulator()` 8+ if/coeff | distributed edge gain modulation на edges feedback graph через PersonalState substrate |
| 3 контура | `category_weights` hardcoded | 3 параллельных feedback graph с одинаковой топологией; **personal_capacity per contour** |
| daily_spent | `_check_activity_cost` collector + Power.cogload aggregation | observable substrate'а `cogload_consumed_today`, normalized к personal_capacity |
| bias_per_category | offline EMA с `decay=0.9` ожидание 2 нед | initial seed → continuous Bayesian posterior update; absorbed в PersonalState |

**Каждая концепция → узел в feedback graph** с continuous `dev ∈ [0, 1]` + `trend ∈ [-1, 1]`. Substrate inputs приходят **personal-normalized** через PersonalState ([Rule 9](architecture-rules.md), Slice 0). Связи между узлами — signed weighted edges с **initial seed weights** (не fixed); адаптация через `B4_Calibration` пропорционально `sync_error trend`. Решения — competition доминантной петли + policy table.

Полный design — [planning/continuous-substrate.md § Slice 5](../planning/continuous-substrate.md). Кратко: 5 петель (R1_Flow / R2_Stress / B1_Homeostasis / B3_Recovery / B4_Calibration) определяются через weighted sum + `tanh` от **personal-normalized substrate inputs**. POLICY_TABLE даёт `{filter, tone, suggest, budget_mode}` per dominant loop.

---

## Connection с personal substrate

Power концепции **выводятся из substrate** (РГК + cone), но substrate сам — **personal posterior**, не absolute. Та же task имеет разную effective cost у бабушки vs парня — не через подгонку category_weights, а через personal-normalized substrate values.

| Power концепт | Substrate source | Personal layer |
|---|---|---|
| V (объём) | task fields + activity_log integration | normalized к `personal_capacity` (peak observed daily throughput) |
| U (uncertainty) | LLM-классификация + `surprise_at_start` | personal_baseline для surprise threshold |
| P (time pressure) | `task.deadline` + `time_remaining / work_remaining` | personal_τ adaptation (бабушкина «достаточно времени» ≠ парня) |
| interest | `valence` EMA + accept rate per category + explicit chip | personal valence baseline + range |
| chem_state | RGK 5-axis posteriors | `personal_baseline / range / τ` per axis (Rule 9) |
| 3 контура | capacity computation | `personal_capacity` per contour (phys/affect/cogload) |
| daily_spent | `_check_activity_cost` collector | normalized к personal_capacity_today |

**Никакого отдельного Power.state.** Все inputs — continuous observables substrate'а через PersonalState wrapper; loop activations читают их directly через `activate_loops(cone, rgk, personal)`.

**Никакого global capacity baseline.** «Усталость» = `dev > personal_threshold`, где threshold derived from personal variance (`δ = 2σ_personal`), не fixed `0.5` для всех.

---

## Calibration — continuous Bayesian, не offline

Старая форма требовала offline accumulation: `bias_per_category EMA` с `decay=0.9`, ожидание 20+ done tasks per category для convergence. Это **архитектурный долг** (Правила 8 и 9).

Новая форма — **два встроенных уровня** continuous adaptation:

1. **Substrate level (Rule 9, Slice 0):** PersonalState `(mean, var, evidence)` обновляется online Bayesian update'ом по любым доступным sensor channels. Posterior CI сужается с evidence — drift_rate автоматически замедляется. Cold start = median-person prior из public norms (`data/median_person.json`); convergence к personal через 7-30 дней без явной calibration phase.

2. **Loop weights level (Slice 5):** `B4_Calibration` петля continuously модулирует sensitivity loops через `sync_error trend`. При росте sync_error edge weights ведущих к рассинхрону drift'ят вниз; ведущих к компенсации — вверх. Нет «фазы калибровки» — continuous topological adaptation.

**Reference tasks library (W16.3)** переинтерпретирована: **initial seed для PersonalState'ов** (median-person prior per substrate axis), не отдельный calibration concept. См. [calibration.md](calibration.md).

**Self-knowledge property:** system **знает где не уверена** через variance posterior. Compensation triggers conservative при wide CI (низкая evidence) — не дёргается на шуме первую неделю; tight gate когда CI узкий — быстрая реакция когда уверены. UI может показывать «calibration confidence» как `1 - normalized_variance`.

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

Per-contour vector cost (P_phys, P_affect, P_cogload) сравнивается с continuous `capacity_dev` per contour, **personal-normalized** (не bucket green/yellow/red в decision layer):

```
capacity_pressure[contour] = (current_consumed[contour] - personal_baseline[contour])
                             / personal_range[contour]
filter_strictness[contour] = tanh(2 × capacity_pressure[contour] - 1)
```

`personal_baseline` и `personal_range` per contour приходят из PersonalState (Rule 9, Slice 0). Бабушкина «полная нагрузка» ≠ парня в absolute, но **одинаковая relative position в personal range**.

UI всё ещё показывает color через nearest-zone label (proximity к anchors **personal**), но **decisions** делаются на continuous personal gradient.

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
- **Не точная shipping-формула.** Loop weights — initial seed (bio prior), continuous adaptation через `sync_error` без отдельной калибровочной фазы.
- **Не product feature «оценка сложности» в UI.** Measure под капотом, влияет на dispatcher / scheduling / workspace. Юзер видит только последствия (briefing предложил 3 задачи вместо 5; alert не отправлен в high cogload_pressure).
- **Не замена manual estimation.** Юзер может выставить U/V/interest explicitly; chem_state + P считаются от substrate.
- **Не калибровка коэффициентов.** Substrate primitives — personal posteriors `(mean, var, evidence)` с Bayesian update'ом. Loop weights — initial seeds адаптируемые через sync_error в рантайме.
- **Не universal под одного user'а.** Persona = statistical signature substrate'а (бабушка vs парень vs девушка) проявляется автоматически через personal posteriors. Без явных полей возраст/пол.

---

## История раздела

**2026-04-27.** Эволюция мысли (Игорь): «формула сложности задачи... по идее это разница между ожиданием и реальностью по Фристону. А вообще это чистая формула сколько энергии требуется за какой период».

**Первая форма:** multiplicative chain `Power = U × V × P × interest × chem_modulator` с γ exponent + chem_modulator() function + bias_per_category EMA. См. git history до 2026-05-01 — была попыткой быстро отмапить концепты на implementation. Содержала артефакты Правила 8 (free coefficients требующие калибровки).

**2026-05-01 (часть 1).** Игорь увидел: «количество пунктов "подождать данные откалибровать" — это не темп калибровки, это архитектурный долг». Sparked Правило 8 ([architecture-rules.md](architecture-rules.md)) и project-wide refactor от discrete buckets к continuous decision layer ([planning/continuous-substrate.md](../planning/continuous-substrate.md)). Power концепции остались как primitive проекта; форма перешла в continuous feedback graph.

**2026-05-01 (часть 2).** Продолжение мысли: «у бабушки и парня разная настройка систем. Разные baseline, разная скорость, разный объём, разная пропускная способность. Polar чаще не будет — система должна сама сходиться постепенно». Sparked Правило 9 ([architecture-rules.md](architecture-rules.md)): substrate primitives — personal posteriors `(mean, var, evidence)`, не stored constants. Multi-source proxy aggregator (HRV когда есть, proxies всегда). Cold start = median-person prior, convergence через online Bayesian update. Power inputs (V/U/P/interest) реализуются early как data layer; Power activation встраивается в continuous-substrate Slice 5 после Slice 0 (PersonalState).

---

## Связано

- [planning/continuous-substrate.md](../planning/continuous-substrate.md) — project-wide migration spec; Slice 0 (PersonalState) фундамент, Slice 5 — Power activation
- [docs/architecture-rules.md § Правило 8](architecture-rules.md) — discrete buckets как архитектурный долг
- [docs/architecture-rules.md § Правило 9](architecture-rules.md) — substrate parameters это distributions, не stored constants
- [task-tracker-design.md](task-tracker-design.md) — storage layer (tasks.jsonl), Power inputs data layer
- [capacity-design.md](capacity-design.md) — 3 контура (phys/affect/cogload) — Power vector mapping; personal_capacity per contour
- [rgk-spec.md](rgk-spec.md) — РГК-axes (DA/5HT/NE/ACh/GABA) — distributed edge gain modulation; substrate primitives как PersonalState
- [friston-loop.md](friston-loop.md) — prediction error как driver автономного поведения; Power = power demand prediction
- [action-memory-design.md](action-memory-design.md) — calibration через accumulated bias-coefficient (reinterpreted как seed + continuous Bayesian update)
- [workspace.md](workspace.md) — batch-planning через cumulative power vs personal capacity
- [calibration.md](calibration.md) — W16.3 reference anchors как initial seed для PersonalState'ов
