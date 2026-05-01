# Continuous substrate — project-wide refactor

> **Status:** черновик 2026-05-01.
> **Триггеры:**
> - [architecture-rules.md § Правило 8](../docs/architecture-rules.md) — discrete buckets и hardcoded thresholds в decision layer = архитектурный долг.
> - [architecture-rules.md § Правило 9](../docs/architecture-rules.md) — substrate parameters это distributions, не stored constants. Personal через данные, не подгонку.
> **Заменяет:** [power-implementation.md](power-implementation.md) (sub-waves под старую формулу — устарел).
> **Не реализован.** Этот документ — план перехода project-wide.
> **Эффект:** ожидаемое сокращение кода + единый source of truth (РГК + cone), вместо параллельных bucket-слоёв и stored tuning constants.

---

## Главная мысль

**Все decision-makers в проекте читают continuous substrate (РГК + cone). Все substrate primitives хранят personal posteriors (mean+variance), не stored constants.** Два слоя одного принципа:

- **Rule 8** — никаких дискретных bucket'ов в decision layer. Continuous observable → weighted sum + smooth nonlinearity → competition.
- **Rule 9** — никаких stored tuning constants в substrate. Personal posteriors с multi-source proxy → online Bayesian update → convergence через evidence.

Дискретные / численные вещи остаются только как:

- (a) **UI labels** для людей — color/label/region вычисляются как proximity к anchors поверх continuous coordinate.
- (b) **Physically bistable structure** с био-обоснованным hysteresis (R/C mode bit, balance corridor).
- (c) **Physical boundaries** `[0, 1]` / `[-1, 1]` — нормализация, не tuning.
- (d) **Topology signs** `±1` на edges — направление связи, structural.
- (e) **Bayesian primitives** (Beta `α/β`, Gaussian `σ`) — математика, не калибрация.
- (f) **Median-person prior seed** — cold start из public norms, drift'ит к personal через evidence.

Все остальное (`capacity_zone == "red"` как gate, `frequency_regime == "short_wave"` как branching condition, `severity == "medium"`, `level: low/med/high`, magic thresholds в decision layer, fixed `Decays.X = 0.9` для substrate axes, hardcoded `baseline = 0.5`, one-sensor-per-axis маппинг, `bias_per_category EMA`, multiplicative chains с free coefficients) — **артефакты архитектурного долга**, должны исчезнуть.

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

**Что не закрыто:** primitives хранятся как **fixed EMA с фиксированным decay** — один global `Decays.X = 0.9` для всех. По [Правилу 9](../docs/architecture-rules.md) substrate primitive должен быть `(mean, var, evidence)` posterior с personal scale, не fixed point. См. ниже Personal substrate layer.

---

## Personal substrate layer (Rule 9)

### Идея

Бабушка vs парень vs девушка — разный absolute baseline (бабушкин HRV ~20ms RMSSD, парня ~40ms), разные time-constants recovery, разный объём capacity, разная пропускная способность. Если substrate primitives хранятся как fixed EMA с одним global `decay=0.9` — system либо overfit'ит под одного user'а, либо underfit'ит для всех остальных.

**Personal layer = четыре observable per substrate axis**, все measured (не tuned):

| Personal primitive | Что описывает | Form |
|---|---|---|
| `personal_baseline` | Точка возврата substrate'а у этого user'а | Long-window posterior (target 7-30d) |
| `personal_range` | Границы нормализации `[0, 1]` для этого user'а | Rolling min/max (target 90d) |
| `personal_τ_recovery` | Скорость возврата к baseline после deviation | Median observed recovery time |
| `personal_capacity` | Объём / пропускная способность per контур | Peak observed daily throughput |

Хранятся как **posterior distribution** `(mean, variance, evidence_count)`, не point estimate. Cold start = median-person prior из public norms (HRV, RT distribution); convergence к personal через online Bayesian update пропорциональный evidence quality.

### Multi-source proxy chains

Polar (HRV) **не всегда доступен**. Substrate должен работать на partial sensing с graceful degradation. Каждый axis — **weighted aggregate из всех доступных каналов**:

| Substrate axis | Primary (когда есть) | Proxy channels (всегда) |
|---|---|---|
| `gain` (DA / drive) | engagement signal | feedback accept/reject ratio, plan completion rate, response speed, valence trend |
| `hyst` (5HT / stability) | HRV coherence (Polar) | response latency variance, sentiment volatility, inter-interaction regularity |
| `aperture` (NE / focus) | HRV stress (Polar) | rapid input bursts, mode switching frequency, urgency phrasing in chat |
| `plasticity` (ACh / learning) | — (no direct sensor) | strategy switches, surprise frequency, novelty events |
| `damping` (GABA / recovery) | — (no direct sensor) | rest periods, low-activity intervals, calm sentiment streaks |

**Reliability weights:** primary sensor → вес 1.0 (доминирует), proxy → 0.3-0.6 (зависит от noise level). HRV есть → narrow CI быстро. HRV нет → proxies держат axis с wider CI, system **знает что не уверена** и держится консервативнее (compensation triggers требуют большего deviation для активации).

### Convergence как emergent

Никаких calibration phases. Никаких «wait 2 weeks» UI notices. С первого тика — work на median-person prior; posterior shrinks с evidence:
- **Day 0-7:** prior dominates, behavior как «средний человек»
- **Day 7-30:** evidence накапливается, CI сужается на axes с reliable feeds
- **Day 30+:** prior weight < 5%, full personal model

Drift_rate автоматически замедляется по мере уверенности (wide CI → быстрая адаптация, narrow CI → стабильность). Compensation `δ = 2 × personal_σ` — derived, не fixed.

### Что preserved из existing infrastructure

- **Beta-prior layer на confidence** ([Правило 3](../docs/architecture-rules.md)) — Bayesian primitive уже в коде, расширяется на substrate primitives.
- **`hrv_base_tod`** ([rgk.py](../src/substrate/rgk.py)) — baseline per time-of-day (24h окно). Расширяется на 7-30d personal_baseline window per axis.
- **W16.3 Reference tasks library** — переинтерпретация: median-person prior **per substrate axis** (не только per task category). `data/median_person.json` — public norms (HRV nominal, reaction time, baseline activity counts).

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

### EMA decay constants для substrate axes — артефакты по Rule 9

`Decays.NEURO_DOPAMINE = 0.9`, `USER_SEROTONIN_HRV = 0.9`, `Decays.USER_NOREPINEPHRINE_HRV = 0.9`, etc. — fixed для всех users. По [Правилу 9](../docs/architecture-rules.md) — артефакты: бабушкина recovery τ ≠ парня. Должны стать `personal_τ` derived from observed recovery times.

**Структурные decays (остаются fixed):** не все decays под Rule 9. NAND iteration counters, technical timeouts (e.g. `_idle_multiplier` time-const), UI animation timings — **architectural**, не biological. Они описывают «как часто система проверяет себя», не «как user восстанавливается». Эти остаются global constants.

**Граница:** decay описывает **substrate axis dynamics** (как user адаптируется) → personal. Decay описывает **system-level cadence** (как часто loop tick) → structural fixed.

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

### Slice 0 — Personal substrate layer (Rule 9)

**Фундамент под все остальные slice'ы.** Без него loop_engine читает substrate без CI — не знает где не уверена.

**Сейчас:**
```python
# rgk.py — fixed EMA для всех users
self.gain = EMA(0.5, decay=0.95)
self.hyst = EMA(0.5, decay=0.9)  # USER_SEROTONIN_HRV
# Один HRV → один axis маппинг
def u_hrv(self, coherence=None, stress=None):
    if coherence is not None:
        self.user.hyst.feed(coherence)  # only HRV → only hyst
```

**Станет:**
```python
# personal_state.py — posterior per axis
class PersonalState:
    mean: float        # current posterior estimate
    variance: float    # CI = 2√var
    evidence_count: int
    sensor_weights: dict[str, float]  # multi-source aggregator

    def update(self, observations: dict):
        # Bayesian update only on available channels
        # primary (HRV) → weight 1.0, proxy → 0.3-0.6
        ...

# rgk.py
self.gain_state = PersonalState(prior=median_person.gain, ...)
# Multi-source feed
def feed_drive_signals(self, observations: dict):
    # observations может содержать engagement, feedback_ratio,
    # response_speed, valence — любые доступные
    self.gain_state.update(observations)
```

**Что добавляется:**
- `src/substrate/personal_state.py` (~80 LOC) — `PersonalState` wrapper с posterior
- `src/substrate/proxy_aggregator.py` (~60 LOC) — sensor → axis weighted aggregate
- `data/median_person.json` — public norms (HRV nominal, RT distribution, etc.) как cold-start prior
- `personal_baseline / personal_range / personal_τ / personal_capacity` per substrate axis (5 axes × 4 = 20 personal primitives)

**Что коллапсируется:**
- Fixed `Decays.NEURO_DOPAMINE / USER_SEROTONIN_HRV / USER_NOREPINEPHRINE_HRV` для substrate axes → `personal_τ` derived
- `hrv_base_tod` → расширяется на `personal_baseline` 7-30d window
- One-sensor-per-axis маппинг в `u_hrv()` / `u_engage()` / `u_chat()` → multi-source aggregator
- W15.4 calibration phase concept (W15 устарел, но idea «wait 2 weeks for bias») → built-in B4_Calibration петля

**Tests:**
- Synthetic «бабушка» (slow HRV target=20ms RMSSD, narrow range, slow recovery τ=600s) vs «парень» (fast all) → одинаковый код, разные posteriors, **те же compensation петли** срабатывают пропорционально personal deviation.
- HRV missing (Polar отключен) → proxies берут управление, system не падает, CI шире на hyst/aperture, но work continues.
- Cold start (день 0) → median-person prior работает с первого тика, behavior как «средний человек».
- After 30 days simulated evidence → posterior CI < 5% от prior dominance.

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
- **B1_Homeostasis** — дефолт при отсутствии крайностей (default attractor)
- **B3_Recovery** — истощение зоны или падение баланса
- **B4_Calibration** — пропорциональна `sync_error`

**Веса в loop activation — initial seed, не fixed (Rule 9):** `r1 = w_d × dev_drift + w_h × dev_horizon + ...` где `w_*` — initial seed из bio prior, **обновляются через `B4_Calibration`** пропорционально `sync_error trend`. Не stored constants. Substrate inputs (`dev_drift`, `dev_horizon`) — **personal-normalized** через PersonalState (Slice 0): отклонение от **personal_baseline**, scaled через **personal_range**.

**Что коллапсируется:** `chem_modulator()` (8+ if/coeff) → `nt_modulation_map` декларация на edges; `urgency_heuristics` per-detector → `policy["dispatcher_filter"]`; `bias_ema` + cold_start_wait → `B4_Calibration` встроена; `dispatcher.budget = 5.0` magic → `BUDGET_MAP[budget_mode]`.

**Зависимость:** Slice 5 потребляет PersonalState (Slice 0). Без personal layer loop activations будут калиброваться под одного user'а (overfit).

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

| Component | Почему остаётся | Расширение по Rule 9 |
|---|---|---|
| **РГК substrate (5-axis EMA infrastructure)** | Continuous primitive, инерция через EMA | EMA → PersonalState posterior per axis |
| **R/C mode bit + hysteresis** | Physically bistable резонатор. Primitive РГК. | — (structural) |
| **balance corridor `[0.5, 1.5]`** | Био-обоснованные boundaries health'а | — (structural physiological) |
| **EMA time constants для system cadence** | NAND tick rate, idle multipliers — architectural | — (system-level fixed) |
| **EMA time constants для substrate axes** | Primitive «инерция» — но **personal**, не fixed | `Decays.X` для axes → `personal_τ` derived |
| **`sync_error` как prime directive** | Continuously модулирует edge weights | — |
| **Beta-prior infrastructure** | Bayesian inference primitive | Расширяется на substrate primitives |
| **Reference tasks library (W16.3)** | Median-person prior | Расширяется: prior per substrate axis, не только per task category |
| **Power concepts (V, U, P, interest, chem_state, contours)** | Направление измерений — правильное | Personal capacity per contour |
| **8-region map + named_state labels** | UI labels поверх continuous coordinate | — |
| **sync_regime FLOW/REST/PROTECT/CONFESS** | Уже derived label (W8 closure) — keep as label | — |
| **`hrv_base_tod` per time-of-day** | Personal baseline 24h окно | Расширяется на 7-30d window per axis |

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

### 8. Substrate primitive — posterior `(mean, var, evidence)` (Rule 9)
```
substrate_axis = PersonalState(
    mean = posterior estimate,
    variance = uncertainty (CI = 2√var),
    evidence_count = total observations,
    sensor_weights = {primary: 1.0, proxy_a: 0.5, ...}
)
```
Не один float. Compensation triggers, loop activations, dispatcher policies читают **mean** и адаптируют **conservativeness** через **variance** (wide CI → cautious; narrow CI → confident).

### 9. Compensation `δ` derived from variance
```
δ = k × √variance,  k ≈ 2 (≈ 95% baseline tolerance)
```
Не fixed. Wide CI → wide compensation gate (avoid spurious activation на noisy data); narrow CI → tight gate (быстрая реакция когда уверены).

### 10. Multi-source aggregator для feeds
```
observation_aggregate = Σ (sensor_value_i × reliability_weight_i)
posterior_update = bayesian_update(prior, observation_aggregate, evidence_strength)
```
Не one-sensor-per-axis. Любой подмножество доступных каналов — graceful degradation.

---

## Migration plan (slice-by-slice)

Не одной волной — параллельная замена bucket-by-bucket. Каждый slice — отдельный коммит, parallel run где возможно, `sync_error` как metric.

**Slice 0 идёт первым** — это фундамент под все остальные. Без personal posteriors loop_engine не знает где не уверен.

### Slice 0 sub-slices (Rule 9 — substrate layer)

| Slice | Status | Commit | Что |
|---|---|---|---|
| **0a** PersonalState primitive + median_person.json | ✅ | `8999e8a` | `(mean, var, evidence)` posterior, Bayesian update, multi-source aggregator |
| **0b** РГК integration | ✅ | `e90f145` | u_hrv / u_engage / u_feedback / u_plan / u_chat hooks + serialize |
| **0c** Proxy extractors | ✅ | `162c3bf` | latency variance, sentiment volatility, mode switch frequency, etc. |
| **0d** All РГК-level sources | ✅ | `29d88ad` | u_apply_checkin / u_apply_surprise / u_ach_feed / u_gaba_feed / p_conflict / p_tick / s_outcome |
| **0e** Task feedback loop | ✅ | `1afa1df` | complete/abandon/revise → personal_categories; replaces W16.3 calibration.json |
| **0f** activity_log signals | ✅ | `1fb89b3` | session_duration / rest_gap → personal posteriors |
| **0g** Personal τ recovery tracker | ✅ | `8611284` | Sustained-signal state machine; observable `personal_tau_s` |
| **0h** Sync_error feedback (B4-style) | ⏳ deferred | — | Откладывается в Slice 5 (B4_Calibration loop) — feedback живёт там естественно |
| **0g+** Replace `Decays.X` для substrate axes EMAs | ⏳ deferred | — | Invasive: ~50 feed call sites + переход на time_const mode. `personal_tau_s` сейчас observable; loop_engine может потреблять его без замены EMA infrastructure |

### Decision-layer + downstream slices

| Slice | Status | Estimate | Что меняется |
|---|---|---|---|
| **1. capacity_zone in decisions** | ✅ done | — | См. ниже § Slice 1 deferred |
| **2. frequency_regime in decisions** | ✅ done | — | См. ниже § Slice 2 deferred |
| **3. named_state branching** | ✅ done | — | См. ниже § Slice 3 deferred |
| **4. severity buckets** | ✅ done | — | См. ниже § Slice 4 deferred |
| **5. Power formula → loop engine** | ✅ done | — | Phase A: `src/capacity/` standalone (21 tests). Phase B: loop fields в `prime_directive.jsonl`. Phase C: `Dispatcher.dispatch(..., policy=...)` urgency floor + budget override (10 tests). Phase D: `_project_task_cost` + `can_take_task` per Power inputs + `select_tasks_for_briefing(rgk=)` vector cost filter (17 tests). Phase E: audit-only — detector gates `pressure>=0.66` keep как semantic protection, не redundant с dispatcher floor. См. ниже § Slice 5 deferred |
| 6. bias_per_category | ✅ via 0e | — | absorbed в Slice 0e — `РГК.personal_categories` |
| **7. surprise/HRV thresholds** | ✅ done | — | См. ниже § Slice 7 deferred |
| **8. consolidation thresholds** | ✅ audit-only | — | См. ниже § Slice 8 audit |
| **9. final audit** | ✅ done | — | См. ниже § Slice 9 final audit |

**Total estimate** на оставшиеся (2-5, 7-9): ~14-20ч.

### Convention: каждый closed slice фиксирует deferred items

Чтобы избежать «параллельных слоёв без явного учёта» — каждая closed wave
фиксирует список того, что **сознательно отложено** или **legitimate UI/log
duplication**. Иначе долг копится тихо.

#### Slice 0a-g deferred

- **`personal_tau_s` без consumer.** Tracker observable, никто не читает. Consumer = Slice 5 loop_engine (loops могут использовать personal time-constants).
- **Aux EMAs остались** для valence/agency/burnout (signed [-1,1] OR usage-driven), `Decays.USER_DOPAMINE_FEEDBACK / USER_VALENCE_* / USER_AGENCY / USER_BURNOUT_ENERGY`. Это **observables не substrate axes**; Rule 9 не требует posterior. Если в будущем валenco также станет primary substrate — будет отдельный refactor.
- **`Decays.CHECKIN_*` декей constants** для aux EMAs остались. Same reason.
- **`hrv_base_tod` per time-of-day baseline** — 24h окно. Personal_baseline 7-30d window не реализовано (заменило бы это). Deferred — потенциально Slice 0g++ когда Slice 5 потребует.

#### Slice 0e (task feedback) deferred

- **`task_estimation_ratio = clamp(ratio/2, 0, 1)`** — `2.0` denominator implicit assumption «2× = max meaningful bias». Magic. Future: derive from observed std-dev of ratios.
- **`BIAS_MIN/MAX = 0.5/2.0`** в calibration.py — safety bounds на bias factor. Per Rule 9 § Physical boundaries acceptable, но граница «2.0» произвольна.

#### Slice 0g+ replacement deferred

- **System side остаётся `Resonator(_SYS_DECAYS)` EMA-based**. System axes (gain/hyst/aperture/plasticity/damping) описывают **graph dynamics**, не biological state юзера. Decay constants `NEURO_DOPAMINE = 0.9` и подобные остаются. Если позже захотим personal-aware system side — отдельный refactor.

#### Slice 1 (capacity_zone → pressure) deferred

- **Параллельная UI logic.** `capacity_zone` (green/yellow/red) всё ещё computed в `project("capacity")` через 3 booleans (`phys_ok` / `affect_ok` / `cogload_ok`) и сохраняется в `serialize_user` dump. Read by:
  - `chat/commands.py:114-123` — UI emoji + title для `/state` chip
  - `briefings.py:101-108` — UI emoji + title для briefing capacity section
  - `cognitive_loop.py:846-847` — informational status text
  - `bookkeeping.py:359/509` — log entries (label-only)
  - `prime_directive.py` — categorical histogram in jsonl
  - `io/routes/chat.py:1056` — context dump
  - `io/state.py:227-229` — UI metrics dump
  
  **Decisions** теперь `pressure`, **labels/logs** через `zone`. Single source: zone мог бы быть **derived от pressure** (`<0.33 green / <0.66 yellow / else red`) — сейчас два независимых compute (n_ok из booleans vs pressure из sigmoids). Future: collapse to one.

- **`phys_ok` / `affect_ok` / `cogload_ok` booleans** в `project("capacity")` output остаются. Used только для UI labels (`io/state.py:227-229`). Можно убрать через label derive из `*_pressure < 0.5`.

- **Magic coefficients в `select_tasks_for_briefing`**: `1 - 0.7 × pressure` (max_complexity), `4 × (1 - pressure)` (max_count). Структурные mapping coefficients (не подгоняемые offline), но не выводятся из substrate. Future: parametrize или absorb в loop engine policy (Slice 5).

- **Magic threshold `0.66`** в `detect_capacity_red_state` / `detect_low_capacity_heavy` для emit gate. Smooth alternative: emit always с urgency proportional pressure (no threshold). Stays на сейчас потому что dispatcher всё ещё дискретный.

- **`CAPACITY_PHYS_COHERENCE_MIN` / `BURNOUT_MAX` / `AFFECT_SEROTONIN_MIN` / `DOPAMINE_MIN` / `COGLOAD_MAX` constants** в `user_state.py` — physiological thresholds для sigmoid distance. Хардкоды, в спецификациях capacity-design.md помечены как «physical boundaries». Acceptable per Rule 9 § Physical boundaries, но конкретные значения произвольны.

#### Slice 2 (frequency_regime → proximities) deferred

- **`frequency_regime()` discrete label остаётся**. Computed через 4-way branching (`if hrv > 0.6 and rmssd > 30 and ne < 0.5: long_wave; if hrv < 0.4 or ne > 0.75: short_wave; ...`) и читается:
  - `serialize_user` dump (line 927) — UI/log
  - `bookkeeping.py:360` — log entry
  - `prime_directive.py` — categorical histogram
  - `routes/chat.py:1057` — context dump (insight_bookmark)
  - `user_state.py:475` — facade @property
  
  **Decisions** теперь `frequency_proximities()` (sigmoid blends), **labels/logs** через `frequency_regime()`. Two compute paths — `regime` мог бы быть derived label из proximities (`short_wave if sw_p > 0.5 and sw_p >= lw_p else long_wave if lw_p > 0.5 else mixed/flat`).

- **Magic threshold `0.5` для emit hint** в 3 sites (`assistant_exec.py`, `routes/chat.py`, `cognitive_loop.py`). Sustained-signal gate для не-emit'а в mixed/border state. Smooth alternative: emit с `intensity = sw_p` встроенным в hint template — потребует prompt rewrite, deferred.

- **Magic constants `0.6 / 30ms / 0.5 / 0.4 / 0.75`** в `frequency_proximities()` для sigmoid centers. Те же physiological thresholds что в legacy `frequency_regime()` — Rule 9 § Physical boundaries acceptable, но конкретные значения произвольны (`docs/hrv-design.md` reference только).

- **`api_backend._aperture_cap` lerp** между `raw` и `min(0.4, raw)` пропорционально `sw_proximity` — `0.4` magic absolute cap. Rule 9 § Physical boundary (deep response aperture upper bound при стрессе) — acceptable, но конкретное значение `0.4` произвольно.

- **`heuristic_tone` selection в `cognitive_loop.py`** всё ещё имеет цепочку `elif silence > 0.7 / elif hrv_hint == "напряжён"` после frequency-driven branches. Эти — **не frequency-related deferred** (это severity bucket / discrete signal), отдельная Slice 4 / 7 чистка.

#### Slice 3 (named_state → proximities) deferred

- **`nearest_named_state()` discrete winner остаётся.** Computed через L2-min к 8 anchors и читается:
  - `serialize_user` dump (line 925) — UI/log (`{key, label, advice, emoji}`)
  - `bookkeeping.py:511` — log entry (named field)
  - `briefings.py:76` — UI emoji + label для briefing chip
  - `chat/commands.py:126` — UI chip
  - `routes/chat.py:1066` — context для insight_bookmark
  
  **Decisions** теперь `proximities` (softmax vector), **labels/logs** через `key`. Two compute paths внутри одной `project("named_state")` (winner + proximities) — single source но два consumer'а.

- **Magic threshold `0.30` для emit hint** в 2 sites (`assistant_exec.py`, `cognitive_loop.py`). Significantly-above-uniform-0.125 gate, sustained-signal. Smooth alternative: emit все hints с intensity = proximity × hint_template — потребовало бы prompt template с placeholder для intensity, deferred.

- **Magic `scale = 0.3` в `named_state_proximities()`** — softmax temperature. Малый scale → almost one-hot; большой → uniform-ish blend. 0.3 эмпирически выбрано — typical L2 в 5D ∈ [0.3, 1.5]. Не подгоняемая (структурная hyperparameter), но конкретное значение произвольно.

- **8 anchor coordinates в `_STATES`** в user_state_map.py — целевой профиль для каждого state (DA, 5HT, NE, ACh, GABA). Эти **physical anchors** (per docs/neurochem-design.md), Rule 9 § Median-person prior acceptable, но конкретные значения 0.7/0.85/etc выбраны по «среднему юзеру».

- **`_NAMED_TO_TONE` mapping в cognitive_loop.py** — discrete state → tone label. 6 of 8 anchors mapped (flow / focus / explore / overload / apathy / burnout / insight; stable не имеет mapping). Mapping keep — это label-to-label translation, не decision threshold. Slice 4/7 может пересмотреть когда переходим tone selection целиком на continuous activations.

#### Slice 4 (severity buckets → continuous score) deferred

- **3 anchor centers `_SILENCE_ANCHORS = {лёгкий: 0.2, средний: 0.55, высокий: 0.85}`** в cognitive_loop.py — proximity-anchored Gaussian для weighted fallback selection. Per Rule 8 § labels via proximity acceptable, но конкретные значения 0.2/0.55/0.85 произвольны (исторические bucket centers). Будущее: derive anchors из observed silence distribution или absorb в loop policy (Slice 5).

- **`_SILENCE_ANCHOR_SIGMA = 0.15` Gaussian width** для weighted pool. Структурный hyperparameter (controls sharpness of blending), но конкретное значение произвольно.

- **3 fallback message lists** в `prompts.py` (`sync_seeking_fallback_лёгкий / средний / высокий`) остаются как «прокси-anchors» для proximity weighted pool. Если переходим на единый pool — удалить bucket suffix в keys (deferred — touches translation files).

- **`severity_score` в LLM prompt — numeric `{:.0%}`** placeholder. LLM сам калибрует тон под numeric «уровень молчания 65%» — relies on LLM understanding. Альтернатива: signed labels-with-intensity или separate intensity argument. Stays simple.

- **Other discrete severity bucket places**: проверка `severity_label_high == True` etc. остались только в `workspace.py:317` (alert severity = node["severity"] or "info") — это **alert routing**, не silence severity. Отдельная Slice (когда alerts всех типов переходят на continuous urgency).

#### Slice 7 (surprise/HRV thresholds → continuous strength) deferred

- **`_threshold_strength(score, threshold, gain)` helper** — ReLU-like + asymptotic saturation. Strict zero ниже threshold, smooth approach к 1 above. Параметр `gain` (default 6.0) — структурный hyperparameter (controls sharpness), но default value произвольно.

- **`HRV_THRESHOLD_SIGMA = 1.5`, `HRV_MIN_DROP_MS = 5.0`, `TEXT_SURPRISE_THRESHOLD = 0.35`, `LLM_SURPRISE_THRESHOLD = 0.5`** — anchor points для `_threshold_strength`. Physical thresholds (z-score sigma, RMSSD ms, regex score, LLM score scale) — Rule 9 § Physical boundaries acceptable, но конкретные значения произвольны.

- **`HRV_ACTIVITY_THRESHOLD = 0.5` removed** — replaced by tanh attenuation `activity_factor = exp(-2.0 × activity)`. activity 0 → factor 1.0; 0.5 → 0.27; 1.0 → 0.07. Strength multiplied by factor (smooth gating вместо binary cutoff).

- **Sub-noise gate `strength < 0.1`** в `bookkeeping._check_user_surprise` — skip processing если signal слишком слабый. Magic threshold (suppresses log/record на quiet signals). Без него: каждый event с tiny strength будет logged + recorded → noise. Smooth alternative: emit always с u_ach_feed(novelty=strength) который уже no-op при 0 — но record_action / log spam остаются.

- **`boost = strength > 0.5`** в `u_ach_feed` call — discrete decision threshold для fast-decay override. Smooth alternative: variable decay rate proportional к strength. Pragmatic stays simple.

- **`active = [name for name, s in channels if s >= composite * 0.5]`** в composite source — derived label «which channels contributed». 0.5 of max — conservative threshold for «significantly active». UI/log only, не decision.

- **`text_surprise_score` weights** (`+0.45 / +0.30 / +0.15 / +0.25`) для regex match buckets — это feature engineering (Rule 8/9 не покрывает feature extractor design). Stays.

- **`LLM_BORDERLINE_HIGH = 0.45 / LLM_MIN_TEXT_LEN = 15`** — LLM call gate (skip LLM при confident regex). Cost optimization, не decision threshold. Stays.

#### Slice 8 (consolidation thresholds) — audit-only

После audit обнаружено что все 6 candidate constants — **physical floors / identity anchors / quality bounds**, не decision-layer Rule 8 artifacts. Continuous score не имеет смысла для бинарных structural actions (delete / merge / archive). Все остаются под Rule 9 § Physical boundaries exception.

**Classification:**

- **`CONTENT_CONFIDENCE_THRESHOLD = 0.3`** (consolidation.py) — quality floor для prune candidate. Confidence < 0.3 + age > 30d → prune. Bookended structural decision: «delete or keep». Continuous interpretation не имеет смысла (нельзя «частично удалить»). **Stays as quality floor.**

- **`ACTION_SIGNAL_THRESHOLD = 0.05`** (consolidation.py) — noise floor для action-signal archiving. |delta_sync_error| < 0.05 = noise. **Physical noise floor.** Stays.

- **`WORKSPACE_QUALITY_THRESHOLD = 0.2`** (night_cycle.py) — urgency floor для workspace-to-LTM integration. urgency < 0.2 → soft-archive. **Quality floor.** Stays.

- **`MERGE_THRESHOLD = 0.92`** (night_cycle.py) — cosine similarity threshold для «essentially identical» merge. **Identity threshold** (semantically defines what counts as «duplicate»). Stays as physical anchor.

- **`RELATED_THRESHOLD = 0.7`** (night_cycle.py) — cosine threshold для weak related-edge link. **Semantic anchor**. Bucket `[0.7, 0.92)` = related, `≥0.92` = merge. Bucketing structural — alternative requires graph schema change (continuous edge weights). Deferred.

- **`ARCHIVE_THRESHOLD = 0.05`** (night_cycle.py) — confidence floor near zero для soft-archive. **Quality floor near noise.** Stays.

- **`REM_RPE_THRESHOLD = 0.15`** (cognitive_loop.py / night_cycle.py) — emotional intensity floor для REM episode pump. |rpe| < 0.15 = emotional noise. **Physical intensity floor.** Stays. Plus episodes уже sorted desc by `|rpe|` + top-N taken — natural priority без threshold.

**Why audit-only:** Slice 8 plan name suggested «continuous quality score» replacement. После audit — все 7 constants describe **structural facts о graph contents** (что считается «identical», «noise», «too low quality to keep»), не decision under uncertainty. Replacing с continuous score менял бы graph schema (edge weights) — invasive, отдельная wave если станет нужно. Сейчас принимается как **legitimate Rule 9 § Physical boundaries**.

**What changed:** docstrings classification only. No code change in this slice.

#### Slice 5 deferred (closed wave)

- **Phase E (detector cleanup) — audit-only.** Spec предлагал `detect_capacity_red_state` / `detect_low_capacity_heavy` читать `dominant_loop == "B3_Recovery"` вместо `pressure >= 0.66`. После audit: gate в детекторе **semantic protection**, не redundant. detect_capacity_red_state emit'ит `urgency = 0.5 + 0.4 × pressure` ∈ [0.5, 0.9]; при `pressure = 0` urgency = 0.5 что эмитилось бы для B1 (adaptive floor 0.5) даже когда нет «red state» — это noise. Dispatcher policy floor (Phase C) дополнительный filter на urgency, не замена detector semantic gate. Detector gate keep, no code change.
- **Initial weights bio-prior** — coefficient'ы `2.0 * drift + 1.5 * lw_p + ...` в activation funcs выбраны из spec (bio-обоснованы качественно, конкретные значения произвольны). Calibration через B4 future Slice 5b. До observation jsonl — distribution dominant_loop неизвестна.
- **Loop transition smoothness** — sharp R1→R2 при one observation pulse может cause UX whiplash. EMA на dominant_loop переход (require sustained N ticks) — defer to v2.
- **B4 как always-on signal** — текущий choice: `select_dominant` исключает B4, parallel signal через `is_calibrating`. Альтернатива (B4 dominant если sync_error > 0.6) deferred.
- **Phase C: `int(BUDGET_MAP[mode])` floor** — float→int conversion для compatibility с `budget_per_window: int`. R2_Stress: 1.5 → 1; B3_Recovery: 0.5 → 0 (only critical bypass). Semantically OK (нельзя emit 1.5 alerts/window), но фактически расширяет default 5 → variable {8, 5, 4, 1, 0}. Future: переключить `budget_per_window` на float если нужно «soft» rate (probabilistic emit per tick). Deferred.
- **Phase C: policy не affects accumulating path.** Workspace accumulating signals идут через workspace.add(accumulate=True), bypass'ят dispatcher counter-wave + budget gate. Loop policy (urgency_floor + budget) не применяется к accumulating. Per Rule 7: workspace.select сам применяет throttling. Spec § «Dispatcher rewrites accumulating signals path» — deferred (не v1 scope).
- **`is_calibrating` consumer.** B4_Calibration сейчас logged через `loop_activations` dict но боевой consumer (UI / weight adjustment) ещё не wired. Future Slice 5b: B4 trend модулирует loop weights (sync_error_slow → reduce contributing input weights в R/B activations).
- **Phase D: `select_tasks_for_briefing(rgk=None)` остаётся optional.** Все existing callers кроме `briefings.py:_briefing_tasks` не передают rgk → backward compat. Если хотим vector cost universal — sweep callers и сделать rgk required. Не блокирует функциональность.
- **Phase D: `_project_task_cost` math константы.** `(0.5 + 0.5×U)` U-modulation, `(2.0 - interest)` interest-anti-modulation — multiplicative form chosen для preserving spec. Per Rule 8 это уже weighted blend, не if/branch — но конкретные коэффициенты эмпирические. Будущая calibration через B4 sync_error feedback может tune.
- **Phase D: `_DEFAULT_CONTOURS_PER_CATEGORY` median-person prior.** 5 hardcoded distributions (work cogload-heavy, health phys-heavy, etc.). Per Rule 9 § Median-person prior acceptable, но конкретные значения произвольные. Future: posterior per user (как `personal_categories` в Slice 0e — но для контуров). Deferred — не блокирует, fallback ОК.

- **Slice 5c — Action attribution reverse engineering.** «Какая петля dominated когда action была успешной» для long-term per-loop calibration. Sketch: action close с positive outcome → bump weight подкормивший R/B activations в момент start; negative → reduce. Требует action-memory close events + dominant_loop history join (jsonl). Future после Slice 5b weights baseline.

- **Slice 5d — Per-task personal_τ_recovery integration.** Task scheduling может учитывать «через какое время user обычно recovers после похожей задачи». `select_tasks_for_briefing` / morning briefings смотрят personal_tau_s от категории task'а + время с last completion → block если recovery не закончен. Требует личной accumulator per category (Slice 0g personal_τ уже есть, но per-axis, не per-category). Future после Slice 0g+ если станет полезным.

- **Push-mute interaction redundancy.** `is_push_muted(rgk)` (mode=='C' OR balance>1.5) понижает urgency push-style сигналов на 0.3 — в `signals.py`. С dominant_loop policy floor (B3_Recovery=0.9, R2_Stress=0.75) часть push-mute behavior дублируется. Возможный refactor: push_muted derived от `dominant_loop in {B3_Recovery, R2_Stress}` вместо отдельного `mode/balance` check. Не приоритет — оба paths сейчас идут параллельно без конфликта; deferred decision на later observation.

- **Workspace.select() loop-aware integration.** `workspace.select()` имеет own selection logic для accumulating signals (cross-process, urgency sort). Dominant_loop policy могла бы влиять: promote ratio в R1_Flow (больше суmmaries/ideas), suppress в B3_Recovery (только critical). v1 не trogaет — workspace path bypass'ит dispatcher policy полностью (см. accumulating note выше). Future Slice 5e если workspace ratios нужно адаптировать.

- **`Dispatcher.budget_per_window = 5` default kept.** Spec предлагал «удалить — становится derived от policy». Сейчас default fallback оставлен для backward compat (callers без `policy=`). Strict mode (требовать policy у всех callers) → отдельный sweep + удаление default. Deferred.

#### Slice 9 (final audit) — 2 fixes + classification всех остальных constants

Систематический grep `_THRESHOLD` constants + `if X == "label"` decision branching после Slices 0-4, 7-8.

**Real fixes applied:**

1. **`HRV_ACTIVITY_THRESHOLD = 0.5` (detectors.py)** — DEAD constant. Slice 7 заменил binary gate на tanh attenuation (`exp(-2*activity)`). Constant был не used после Slice 7 (только docstring). Удалён.

2. **`io/routes/chat.py:585`** — `if capacity.get("zone") == "red"` decision branch для emit warning (low_capacity warning в response context). Slice 1 missed это место (UI route, выглядит как UI label code но реально decision). Replaced на `pressure >= 0.66` (same threshold as detect_capacity_red_state).

**Classification всех оставшихся constants (acceptable per Rule 8/9 exceptions):**

| Constant | Location | Classification |
|---|---|---|
| `STATE_HIGH_THRESHOLD = 0.55` | user_state.py | Anchor для derived label `sync_regime`. Rule 8 § Labels via proximity acceptable |
| `STATE_LOW_THRESHOLD = 0.35` | user_state.py | Same anchor pair с STATE_HIGH |
| `HYPERRESONANCE_THRESHOLD = 1.5` | user_state.py | Structural — balance corridor (Rule 8 § Bistable structure) |
| `HYPOSTABILITY_THRESHOLD = 0.5` | user_state.py | Same — balance corridor lower bound |
| `ACTIVITY_THRESHOLD = 0.5` | rgk.py:1203 (внутри activity_zone) | Anchor для derived label `activity_zone.key` |
| `STUCK_THRESHOLD = 3` | nand.py:515 | Structural — counter с bistable detection (synaptic depression analog) |
| `TEXT_SURPRISE_THRESHOLD = 0.35` / `LLM_SURPRISE_THRESHOLD = 0.5` | detectors.py | Anchors для `_threshold_strength` (Slice 7) |
| `CONTENT_CONFIDENCE_THRESHOLD = 0.3` etc. (5 consolidation) | consolidation.py / night_cycle.py | Physical floors / identity (Slice 8) |
| `REM_RPE_THRESHOLD = 0.15` | cognitive_loop.py | Emotional intensity floor (Slice 8) |

**Discrete-label decision dispatchers (legitimate per Rule 8 exception):**

- `detect_regime_state` (detectors.py:188-217) — `if regime == "rest" / "protect" / "confess"` → emit corresponding signal type. Sync_regime — derived UI label через STATE_HIGH/LOW anchor proximity; signal types categorically discrete (one alert at a time per regime).

- `detect_activity_zone` (detectors.py:265-284) — `if key == "overload" / "stress_rest"` → emit corresponding signal type. activity_zone.key — derived label через ACTIVITY_THRESHOLD + COHERENCE_HEALTHY anchors.

Эти **NOT** decision-layer artifacts — это label→signal-type mapping (UI/dispatcher routing). Сохраняем как Rule 8 § Labels exception.

**UI label rendering (legitimate UI layer):**

- `chat/commands.py:118-119, 137` — emoji + kind для `/state` chip
- `briefings.py:106` — kind для briefing capacity section header

UI layer чистый — branches на label string для rendering.

**Total Slice 9 changes:** 2 файла modified (~10 LOC delta). 608 passed, pyflakes clean.

Эти не входят в основную migration timeline, но fixed как archived items. Поднимаются если станут load-bearing.

### Graph schema: continuous edge weights (deferred)

**Триггер:** Slice 8 audit обнаружил что `MERGE_THRESHOLD = 0.92` / `RELATED_THRESHOLD = 0.7` — bucket assignment в `night_cycle.py:402,419`. Сейчас:
- `sim ≥ 0.92` → merge (бинарное «duplicate»)
- `0.7 ≤ sim < 0.92` → related-edge link
- `sim < 0.7` → ничего

**Continuous альтернатива:** edge weight = cosine similarity directly. Все edges с sim ≥ некоторого quality floor сохраняются с numeric weight; downstream consumers (recall, sort, visualize) используют weight directly. Никакой bucket assignment в decision layer.

**Required changes:**
- Graph edge schema: добавить `weight: float` field на related edges
- `_add_related_edge` принимает weight argument
- Recall / sort / synthesis consumers читают edge weight
- Merge logic: высокий weight (>0.92) → evidence bump on parent (current behavior preserved через consumer logic, не через threshold check)

**Why not now:** invasive (graph schema change + ~10 callers + storage migration). Не блокирует Slice 5. Поднимаем когда graph queries реально потребуют smooth similarity gradient (например для node embedding visualization или semantic search ranking).

### Continuous urgency для alerts (deferred)

**Триггер:** Slice 4 deferred mentioned `workspace.py:317 alert severity = node["severity"] or "info"` — alert routing использует discrete severity labels. Continuous альтернатива: всё alerts emitted с numeric urgency (already the case в Signal), severity label derived через proximity к anchors (info < 0.4 < warn < 0.75 < alert). Workspace consumer читает urgency directly для prioritization.

**Why not now:** workspace + dispatcher integration уже работают на urgency continuous; severity label — UI-only artifact. Поднимаем когда workspace selection rules станут более sophisticated и потребуют smooth severity gradient.

### Power frontend (data layer ready, UI pending)

| Wave | Status | Estimate | Что |
|---|---|---|---|
| **Power inputs UI** | pending | 2-3ч | Frontend chips/sliders для V/U/interest/contours при `add_task` + post-factum revision UI на `/tasks/<id>/estimates`. Backend готов (Power inputs commit `1b8b8b4`). |

См. [docs/power.md § Two-layer split](../docs/power.md) — backend инвалидирует data layer без UI; UI Pulls посterior через адаптированные briefing/dispatcher hooks (Slice 5).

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

1. **Slice ordering** — некоторые slices зависят друг от друга. **Slice 0 первый** (фундамент), потом 1-4 параллельно, 5 после 0+1, 6-9 в конце. Capacity_zone используется во многих местах; если поменять до Power slice, dispatcher может временно работать на mix bucket+continuous. Mitigation: fallback paths в parallel run.
2. **Validation требует baseline** — нужен `sync_error_ema_slow` измеренный до начала refactor для сравнения.
3. **Smooth blending vs binary inject** — для prompt injection (named_state, freq_hint) blending может давать «шумный» prompt. Нужен тест с реальным LLM.
4. **W16.2 analogy probes** использует `named_state` как `target_state_key`. Может остаться как label, логика «прибиз к target после probe» уже использует embedding-based resonance — не затронется. Но нужен audit.
5. **Discrete labels в jsonl logs** — capacity_zone в `prime_directive.jsonl` пишется как label. Сохранить (replay-compatibility) — labels для UI же остаются, decisions считают на continuous.
6. **Slice 0 cold-start risk:** до накопления evidence (~7 дней) `personal_τ` / `range` posterior'ы держат wide CI. Compensation triggers conservative — system может пропустить сигналы первую неделю. Mitigation: median-person prior достаточно informative для baseline behavior; sync_error metric покажет если prior systematically off.
7. **Slice 0 proxy correlation drift:** weights между primary (HRV) и proxy (response latency) выводятся из observed covariance. Если у user'а поменялась life situation (новая работа → другие patterns) — старые correlations стали wrong. Mitigation: rolling window для covariance estimation (~30d), не lifetime EMA.

---

## Open questions

1. **R/C mode bit как binary** — Защищено как структурное (bistability mirror ProtectiveFreeze). `THETA_ACT=0.15` / `THETA_REC=0.08` — исторический prior, не калибрация. Можно ли вынести как смягчённый sigmoid вместо bistable bit? Это physically менее правильно (нейрональный switch это и есть bistability). **Решение:** оставляем bistable.

2. **`active_if` conditions на edges** — могут содержать discrete check (`frequency_regime == "short_wave"`). Можно ли continuous? **Решение:** `active_if` как continuous gate `gate ∈ [0, 1]` вместо bool, edge weight модулируется gate'ом.

3. **`docs/power.md` судьба** — переписан под personal posterior + loop activation principle (2026-05-01). Концепты V/U/P/interest/contours preserved, форма реализована через PersonalState + loop engine.

4. **STUCK_THRESHOLD = 3 в NAND** — counter с bistable detection (выходим из stuck pattern после N итераций). Это **structural-ish** — счётчик одинаковых эмиссий, biological аналог: synaptic depression / habituation. Оставляем.

5. **Median-person prior data source (Rule 9 Slice 0):** откуда брать public norms для `data/median_person.json`? Кандидаты:
   - HRV: Shaffer & Ginsberg 2017 (RMSSD norms by age/sex), широко цитируемое
   - Reaction time: Woods et al. 2015 (visual RT distributions by age)
   - Activity counts: NHANES daily steps median by demographic
   **Trade-off:** более точный prior (per age/sex) требует self-report user'а на onboarding (compromises «нет enum возраст/пол» idea); generic median работает с первого тика без onboarding. **Текущий план:** generic median, evidence сужает posterior быстро для active users.

6. **Proxy weights для multi-source aggregator (Rule 9 Slice 0):** sensor reliability weights (primary=1.0, proxy=0.3-0.6) — это сами не подгонки? **Ответ:** weights derived from observed correlation между proxy и primary sensor когда оба доступны. Если у user'а 2 недели был Polar, аккумулировано covariance(HRV_coh, response_latency_var) → weight = correlation strength. Cold-start: literature priors (response latency variance ↔ HRV coherence типичный r ≈ 0.3-0.5). Не free.

7. **Personal `δ` validation:** `δ = 2σ` биологически обосновано (95% baseline tolerance), но требует надёжной estimation σ. Минимум evidence для reliable σ — ~30 observations (CLT). До этого `δ = max(2σ_personal, δ_prior)` где prior широкий. **Trade-off:** consistent с «system знает что не знает» — wide δ при low evidence = conservative compensation.

---

## Связь

- [docs/architecture-rules.md § Правило 8](../docs/architecture-rules.md) — discrete decision layer как долг
- [docs/architecture-rules.md § Правило 9](../docs/architecture-rules.md) — substrate parameters это distributions, не stored constants. Rule 9 фундамент Slice 0
- [docs/power.md](../docs/power.md) — concepts V/U/P/interest/contours preserved, форма как Power inputs (data layer) + Power activation (loop engine, Slice 5)
- [calibration/calibration-tasks.md](calibration/calibration-tasks.md) — long-term loop spec для tasks (Phase 3.1) — absorbed в `B4_Calibration` + Slice 0 personal_baseline
- [docs/synchronization.md](../docs/synchronization.md) — W16 substrate (cone+rgk) уже даёт inputs; Beta-prior infrastructure расширяется на Slice 0
- [roadmap.md § W15](roadmap.md) — wave entry, теперь Slice 5 (после Slice 0)
- [docs/calibration.md](../docs/calibration.md) — W16.3 reference tasks → median-person prior per substrate axis (Slice 0)
