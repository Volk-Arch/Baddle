# Continuous substrate — project-wide refactor

> **Status:** черновик 2026-05-01.
> **Триггер:** [architecture-rules.md § Правило 8](../docs/architecture-rules.md) — discrete buckets и hardcoded thresholds в decision layer = архитектурный долг.
> **Заменяет:** [power-implementation.md](power-implementation.md) (sub-waves под старую формулу — устарел).
> **Не реализован.** Этот документ — план перехода project-wide.
> **Эффект:** ожидаемое сокращение кода + единый source of truth (РГК + cone), вместо параллельных bucket-слоёв.

---

## Главная мысль

**Все decision-makers в проекте читают continuous substrate (РГК + cone).** Никаких дискретных bucket'ов в decision layer. Дискретные вещи остаются только как:

- (a) **UI labels** для людей — color/label/region вычисляются как proximity к anchors поверх continuous coordinate
- (b) **Physically bistable structure** с био-обоснованным hysteresis (R/C mode bit, balance corridor)

Все остальное (`capacity_zone == "red"` как gate, `frequency_regime == "short_wave"` как branching condition, `severity == "medium"`, `level: low/med/high`, magic thresholds, `bias_per_category EMA`, multiplicative chains с free coefficients) — **артефакты архитектурного долга**, должны исчезнуть.

---

## Источник правды: РГК + cone (single source)

Substrate уже даёт **continuous представление** всего что нужно для решений:

| Источник | Что даёт | Где |
|---|---|---|
| **РГК 5-axis chem** (DA/5HT/NE/ACh/GABA) | Continuous EMA per axis ∈ [0, 1] | `src/substrate/rgk.py:Resonator` |
| **`balance()`** | Один скаляр гомеостаза, диагностика | `Resonator.balance()` |
| **R/C mode bit** | Bistable режим резонатора с hysteresis | `Resonator.mode` + `update_mode()` |
| **Aux observable** | valence / agency / burnout / hrv_coherence / cognitive_load_today / activity_magnitude / focus_residue | `РГК` properties |
| **`sync_error`** | Prime directive — рассинхрон user vs system | `compute_sync_error(rgk)` |
| **`sync_error_wave`** | Per-axis breakdown amplitudes + phases | `rgk.sync_error_wave()`, `phase_per_axis()` |
| **Cone parameters** | aperture / horizon / orientation | derived from `_rgk.system.aperture` etc |
| **EMA velocities** | Скорости изменений через time-const EMA | `EMA(time_const=...)` |

Всё это уже **continuous**. Не нужно новых subsystems — нужно убрать **discretization layers** которые сейчас стоят между этими signals и decision-makers.

---

## Inventory: что есть в коде

### `_THRESHOLD` constants (большая часть — артефакты)

| Threshold | Где используется | Категория |
|---|---|---|
| `STATE_HIGH_THRESHOLD = 0.55`, `STATE_LOW_THRESHOLD = 0.35` | sync_regime computation | артефакт (continuous level через `dev`) |
| `HYPERRESONANCE_THRESHOLD = 1.5`, `HYPOSTABILITY_THRESHOLD = 0.5` | `is_push_muted`, `is_apathic` | **структурный** (corridor границы) |
| `THETA_ACT = 0.15`, `THETA_REC = 0.08` | R/C mode hysteresis | **структурный** (bistability) |
| `CONTENT_CONFIDENCE_THRESHOLD = 0.3` | consolidation слабые ноды | артефакт (continuous decay weight) |
| `ACTION_SIGNAL_THRESHOLD = 0.05` | actions без сигнала | артефакт |
| `SILENCE_LIGHT_THRESHOLD = 0.4`, `SILENCE_MEDIUM_THRESHOLD = 0.7` | sync_seeking severity buckets | артефакт (continuous severity) |
| `REM_RPE_THRESHOLD = 0.15` | REM эмоциональный эпизод | артефакт |
| `HRV_ACTIVITY_THRESHOLD = 0.5` | физнагрузка vs surprise | артефакт |
| `TEXT_SURPRISE_THRESHOLD = 0.35`, `LLM_SURPRISE_THRESHOLD = 0.5` | event detection | артефакт |
| `STUCK_THRESHOLD = 3` | NAND alternation detection | structural-ish (counter с bistability) |
| `WORKSPACE_QUALITY_THRESHOLD = 0.2`, `MERGE_THRESHOLD = 0.92`, `RELATED_THRESHOLD = 0.7`, `ARCHIVE_THRESHOLD = 0.05` | night cycle phases | артефакты (continuous quality scoring) |
| `ACTIVITY_THRESHOLD = 0.5` (frequency_regime) | classifier | артефакт |

**Итого:** ~13 артефактов, ~3 структурных. После рефакторинга артефакты уходят в weighted sum + tanh, structural остаются.

### Discrete bucket usages

| Bucket | Где | Категория |
|---|---|---|
| `capacity_zone == "red"` | `tasks.py:select_tasks_for_briefing`, `briefings.py:249`, `detectors.py` alert | **артефакт** (decision gate) |
| `cap_zone == "green/yellow/red"` | `chat/commands.py`, `briefings.py` UI | **label OK** (UI как label) |
| `frequency_regime == "short_wave"` | `api_backend.py:141` resonance cap, `chat.py` freq_hint inject | артефакт (decisions) |
| `named_state.key == "..."` | `assistant_exec.py:730` `ns_hint_<key>` LLM injection | артефакт (decisions) |
| `severity == "лёгкий/средний/высокий"` | `cognitive_loop.py:959-960` sync_seeking | артефакт |
| `regime == "flow/protect/rest/confess"` | `chat/commands.py:137` UI kind | label OK |

**Итого:** 5 артефактов в decision layer, 3 label OK для UI.

### Multiplicative chain / free coefficients

| Артефакт | Где |
|---|---|
| `Power = U × V × P × interest × chem_modulator` (плановый) | `docs/power.md` (не реализовано) |
| `γ ≈ 1.5-2.0` (плановый) | `docs/power.md` |
| `category_weights {phys: 0.3, affect: 0.5, cogload: 0.8}` (плановый) | `docs/power.md` |
| `bias_per_category EMA decay=0.9` | реализовано W16.3 calibration |
| `chem_modulator()` 8+ if/coeff (плановый) | `docs/power.md` |
| `dispatcher.budget = 5/hour` magic | `signals.py` |

### EMA decay constants — структурные (остаются)

`Decays.NEURO_DOPAMINE = 0.9`, `USER_SEROTONIN_HRV = 0.9`, etc. — **не калибровка**. Это «инерция в секундах», физически интерпретируется через time-constant primitive. Уходит за пределы Правила 8.

---

## Power концепции — направления, не артефакт

Power даёт **что измерять** — какие оси реально влияют на стоимость задачи и состояние юзера. Это правильно, остаётся:

| Концепция | Что измеряет | Почему правильно |
|---|---|---|
| **V (Volume / объём)** | Сколько шагов / переключений / контента | Большая задача физически тяжелее малой |
| **U (Uncertainty / неизвестные)** | Сколько неизвестных в процессе | ВНС реагирует на неопределённость |
| **P (Time pressure / сроки)** | Насколько сжаты дедлайны | Compressed deadline = NE↑ |
| **interest (мотивация)** | Вовлечённость / сопротивление | DA-related drive |
| **chem_modulator (состояние юзера)** | Текущая ёмкость / усталость | Та же задача в green vs red zone имеет разную cost |
| **3 контура (phys / affect / cogload)** | Куда задача бьёт | Marathon vs reading code vs argument — разные контуры |
| **Vector cost across contours** | Не «устал», а «где именно устал» | Позволяет рекомендовать «переключи контур» |
| **`daily_spent` accumulator** | Что юзер реально потратил | Activity log → integration of cost over time |

Эти **что измеряем** концепции остаются. Меняется только **как комбинируем** (multiplicative chain → continuous feedback graph).

---

## Что меняется (project-wide slices)

### Slice 1 — capacity_zone в decision layer

**Сейчас:**
```python
if capacity_zone == "red":
    return []  # tasks.py:select_tasks_for_briefing
```

**Станет:**
```python
capacity_pressure = compute_capacity_dev(contour)  # ∈ [0, 1]
filter_strictness = tanh(2 * capacity_pressure - 1)  # smooth gradient
```

UI всё ещё показывает color через nearest-zone label.

### Slice 2 — frequency_regime в decision layer

**Сейчас:**
```python
if freq_regime == "short_wave":
    sys_p += freq_hint_short_wave
```

**Станет:**
```python
short_wave_proximity = sigmoid((threshold_low - hrv_coh) * gain)
long_wave_proximity = sigmoid((hrv_coh - threshold_high) * gain)
prompt_modulation = short_wave_proximity * short_wave_hint + long_wave_proximity * long_wave_hint
```

Smooth blending вместо binary classification.

### Slice 3 — named_state branching → proximity vector

**Сейчас:**
```python
ns_key = nearest_named_state(...)  # discrete winner
chem_hint = _p(lang, f"ns_hint_{ns_key}")  # discrete branch
```

**Станет:**
```python
proximities = state_proximities(rgk)  # vec[8] ∈ [0, 1]
chem_hint = blend_hints(proximities)  # weighted blend поверх 8 hints
ns_label = labels[argmax(proximities)]  # для UI только
```

### Slice 4 — severity buckets → continuous score

**Сейчас:**
```python
if silence < SILENCE_LIGHT_THRESHOLD: severity = "лёгкий"
elif silence < SILENCE_MEDIUM_THRESHOLD: severity = "средний"
else: severity = "высокий"
```

**Станет:**
```python
severity_score = sigmoid((silence - 0.5) * 4.0)  # ∈ [0, 1]
# tone gradient через score, не buckets
```

### Slice 5 — Power formula → loop engine (case study, biggest)

**Power концепции остаются** (V, U, P, interest, chem_state, contours, daily_spent).

**Power формы меняются:**

| Старая форма (артефакт) | Новая форма |
|---|---|
| `Power = U × V × P × interest × chem` multiplicative | Weighted sum в feedback loop activation |
| `γ ≈ 1.5-2.0` time pressure exponent | Linear weight + `active_if` condition (continuous gate) |
| `category_weights` hardcoded | 3 параллельных feedback graph (один концепт, три substrate'а) |
| `bias_per_category EMA` separate calibration | `B4_Calibration` continuously через sync_error |
| `chem_modulator()` 8+ if/coeff | Distributed edge gain modulation от cone+rgk geometry |
| `decay = λ × ...` явный параметр | Emerges из 4 структурных механизмов |
| `if level == X` | Weighted sum + tanh |

**5 петель** (определяются weighted sum от cone+rgk):
- **R1_Flow** — стабильный прогресс + ресурс + долгий горизонт
- **R2_Stress** — узкая апертура + низкий баланс + рассинхрон
- **B1_Homeostasis** — дефолт при отсутствии крайностей
- **B3_Recovery** — истощение зоны или падение баланса
- **B4_Calibration** — пропорциональна `sync_error`

**Что коллапсируется:** `chem_modulator()` (8+ if/coeff) → `nt_modulation_map` декларация на edges; `urgency_heuristics` per-detector → `policy["dispatcher_filter"]`; `bias_ema` + cold_start_wait → `B4_Calibration` встроена; `dispatcher.budget = 5.0` magic → `BUDGET_MAP[budget_mode]`.

### Slice 6 — bias_per_category → seed weights + sync_error drift

**Сейчас:**
```python
bias = mean(actual / estimated)  # offline EMA
adjusted = estimated × bias  # apply
```

**Станет:**
```python
weights = seed_from_reference_tasks(category)  # initial seed (W16.3)
weights += dt × sync_error_trend × ∂adjusted/∂weight  # continuous adjust
```

### Slice 7 — surprise/HRV thresholds

`TEXT_SURPRISE_THRESHOLD`, `LLM_SURPRISE_THRESHOLD`, `HRV_ACTIVITY_THRESHOLD` → continuous score для event detection вместо binary.

### Slice 8 — consolidation thresholds

`CONTENT_CONFIDENCE_THRESHOLD`, `ACTION_SIGNAL_THRESHOLD`, `WORKSPACE_QUALITY_THRESHOLD`, `MERGE_THRESHOLD`, `RELATED_THRESHOLD`, `ARCHIVE_THRESHOLD` — переоценить. Большая часть — артефакты, переходят на continuous quality score.

---

## Что preserved (структура, не артефакт)

| Component | Почему остаётся |
|---|---|
| **РГК substrate (5-axis EMA)** | Continuous primitive, инерция через EMA |
| **R/C mode bit + hysteresis** | Physically bistable резонатор. Primitive РГК. |
| **balance corridor `[0.5, 1.5]`** | Био-обоснованные boundaries health'а |
| **EMA time constants** | Primitive «инерция в секундах», физически интерпретируется |
| **`sync_error` как prime directive** | Continuously модулирует edge weights |
| **Beta-prior infrastructure** | Bayesian inference primitive |
| **Reference tasks library (W16.3)** | Median-person prior как initial seed для loop weights |
| **Power concepts (V, U, P, interest, chem_state, contours)** | Направление измерений — правильное |
| **8-region map + named_state labels** | UI labels поверх continuous coordinate |
| **sync_regime FLOW/REST/PROTECT/CONFESS** | Уже derived label (W8 closure) — keep as label |

---

## Формальные требования к continuous substrate consumption

### 1. State — `dev ∈ [0, 1]`
```
dev = clamp((current - baseline) / scale, 0, 1)
```

### 2. Velocity — `trend ∈ [-1, 1]`
```
trend = EMA(derivative, time_const=300s)
```

### 3. Activation — weighted sum + tanh
```
activation = tanh( Σ w_i × (dev_i + β × trend_i) ) ∈ [0, 1]
```

### 4. Competition — softmax с lateral inhibition
```
dominant = argmax(activations) если max - second_max > 0.15 else fallback
```

### 5. Decay emerges (4 структурных механизма)
- Stimulus disappearance — нет драйвера → активация → 0
- Resource depletion — высокая активность ест зону, B-петли набирают relative weight
- Substrate homeostasis — `balance()`, `aperture`, `horizon` дрейфуют через EMA к baseline
- Sync_error feedback — `B4_Calibration` снижает gain на edge'ах ведущих к рассинхрону

### 6. Calibration — sync_error directly модулирует edge weights
Continuous adaptation. Нет фазы калибровки.

### 7. Labels вычисляются как proximity к anchors
`label = anchors[argmax(proximities(state))]` — для UI, не для decisions.

---

## Migration plan (slice-by-slice)

Не одной волной — параллельная замена bucket-by-bucket. Каждый slice — отдельный коммит, parallel run где возможно, `sync_error` как metric.

| Slice | Estimate | Что меняется |
|---|---|---|
| 1. capacity_zone in decisions | 2-3ч | tasks.py / briefings / alert detectors |
| 2. frequency_regime in decisions | 1-2ч | _fastpath_chat / execute_deep / api_backend resonance cap |
| 3. named_state branching | 2ч | assistant_exec.py:730 ns_hint injection blending |
| 4. severity buckets | 1-2ч | cognitive_loop.py sync_seeking severity |
| 5. Power formula → loop engine | 8-12ч | src/capacity/loop_engine.py + policy_router.py |
| 6. bias_per_category | 1ч | W16.3 reinterpret as seed |
| 7. surprise/HRV thresholds | 1-2ч | detectors.py event detection |
| 8. consolidation thresholds | 1-2ч | night_cycle.py + consolidation.py |
| 9. final audit | 2ч | grep оставшихся артефактов |

**Total estimate:** 20-30ч project-wide refactor (vs 16-22ч было только W15 Power formula).

---

## Validation strategy

### Per slice
- Parallel run 2-3 дня для каждого slice
- `sync_error_ema_slow` baseline vs new — should not be worse
- pytest зелёный, pyflakes чисто
- UI smoke (browser) — labels всё ещё корректны

### Project-wide
- Через 2-3 нед после полного refactor — distribution `sync_error` для validation Testable Claim 8
- Code metrics: ожидается ~−400-600 LOC (59 thresholds + bucket branches + multiplicative chains + bias EMA)
- Subjective: «нет фаз ожидания калибровки» — каждое изменение substrate сразу влияет на decisions

---

## Risks

1. **Slice ordering** — некоторые slices зависят друг от друга. Capacity_zone используется во многих местах; если поменять до Power slice, dispatcher может временно работать на mix bucket+continuous. Mitigation: fallback paths в parallel run.
2. **Validation требует baseline** — нужен `sync_error_ema_slow` измеренный до начала refactor для сравнения.
3. **Smooth blending vs binary inject** — для prompt injection (named_state, freq_hint) blending может давать «шумный» prompt. Нужен тест с реальным LLM.
4. **W16.2 analogy probes** использует `named_state` как `target_state_key`. Может остаться как label, логика «прибиз к target после probe» уже использует embedding-based resonance — не затронется. Но нужен audit.
5. **Discrete labels в jsonl logs** — capacity_zone в `prime_directive.jsonl` пишется как label. Сохранить (replay-compatibility) — labels для UI же остаются, decisions считают на continuous.

---

## Open questions

1. **R/C mode bit как binary** — Защищено как структурное (bistability mirror ProtectiveFreeze). `THETA_ACT=0.15` / `THETA_REC=0.08` — исторический prior, не калибрация. Можно ли вынести как смягчённый sigmoid вместо bistable bit? Это physically менее правильно (нейрональный switch это и есть bistability). **Решение:** оставляем bistable.

2. **Reference tasks library (W16.3) — judgment call:** anchors как initial seed loop weights. Continuous adaptation через `B4_Calibration`. **Trade-off:** seed нужен где-то, иначе cold start = bias=1.0 (тоже свободный выбор). Median-person prior — самое честное.

3. **`active_if` conditions на edges** — могут содержать discrete check (`frequency_regime == "short_wave"`). Можно ли continuous? **Решение:** `active_if` как continuous gate `gate ∈ [0, 1]` вместо bool, edge weight модулируется gate'ом.

4. **`docs/power.md` судьба** — переписать под loop approach / архивировать / удалить?

5. **`bias_per_category` end state** — observable label vs управляющий параметр? **Текущий план:** observable label для UI tooltip, decisions через continuous loop activations.

6. **STUCK_THRESHOLD = 3 в NAND** — counter с bistable detection (выходим из stuck pattern после N итераций). Это **structural-ish** — счётчик одинаковых эмиссий, biological аналог: synaptic depression / habituation. Оставляем.

---

## Связь

- [docs/architecture-rules.md § Правило 8](../docs/architecture-rules.md) — корневое обоснование
- [docs/power.md](../docs/power.md) — устаревшая спецификация формы (subject of replacement) — **концепты Power правильные**, redesign про форму
- [calibration/calibration-tasks.md](calibration/calibration-tasks.md) — long-term loop spec для tasks (Phase 3.1) — может быть absorbed в `B4_Calibration`
- [docs/synchronization.md](../docs/synchronization.md) — W16 substrate (cone+rgk) уже даёт inputs для всех slices
- [roadmap.md § W15](roadmap.md) — wave entry, теперь становится один slice из 9
- [docs/calibration.md](../docs/calibration.md) — W16.3 — будет дополнен после Slice 5
