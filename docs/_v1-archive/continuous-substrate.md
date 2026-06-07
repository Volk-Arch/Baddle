# Continuous substrate — live reference

> Operationalizes [architecture-rules § Правило 8](architecture-rules.md) (никаких discrete buckets / hardcoded thresholds в decision layer) + [§ Правило 9](architecture-rules.md) (substrate primitives — posteriors с personal scale, не stored constants).
>
> **Status:** все 17 slices ✅ closed (substrate-stack 0a-0h ✅; decision-layer 1-9 ✅). 0g+ formulation устарела — user-side substrate axes уже posteriors (не EMA), system side preserved by design. Future work — Slice 5d personal_tau consumer (in roadmap). Migration history — git log (commits `8999e8a`..`8a62417`).
>
> **Terminology под single-resonator paradigm (2026-05-11):** «user-side substrate axes» = **input-driven facet** of Baddle's resonator (axes shaped by user input as forcing function). «System side» = **intrinsic facet** (axes shaped by graph / system dynamics). Both are facets of one resonator, not separate tracked objects. См. [wave-paradigm.md § Single resonator architecture](wave-paradigm.md). Math / structure intact; semantics shifted from «user mirror + system mirror» к «two facets of one resonator».
>
> Этот файл — concept + per-slice rubric + live deferred items (acceptable Rule 8/9 exceptions). План реализации (historical) — drop'нут с `planning/continuous-substrate.md` 2026-05-02.

---

## Принцип

**Все decision-makers читают continuous substrate (РГК + cone). Все substrate primitives хранят personal posteriors (mean+variance), не stored constants.** Два слоя одного принципа:

- **Rule 8** — никаких дискретных bucket'ов в decision layer. Continuous observable → weighted sum + smooth nonlinearity → competition.
- **Rule 9** — никаких stored tuning constants в substrate. Personal posteriors с multi-source proxy → online Bayesian update → convergence через evidence.

Дискретные / численные вещи остаются только как:

| # | Categorie | Пример |
|---|---|---|
| (a) | **UI labels** | `zone = green/yellow/red` derived from pressure proximity к anchors |
| (b) | **Physically bistable structure** | R/C mode bit с hysteresis; balance corridor `[0.5, 1.5]` |
| (c) | **Physical boundaries** | `[0, 1]` / `[-1, 1]` нормализация |
| (d) | **Topology signs** | `±1` на edges — направление связи, structural |
| (e) | **Bayesian primitives** | Beta `α/β`, Gaussian `σ` — математика, не калибрация |
| (f) | **Median-person prior seed** | Cold start из public norms (`data/median_baddle.json`), drift'ит к personal через evidence |

Все остальное (`capacity_zone == "red"` как gate, `regime == "short_wave"` как branching, `severity == "medium"`, magic thresholds в decision layer, fixed `Decays.X = 0.9` для substrate axes, hardcoded `baseline = 0.5`, one-sensor-per-axis маппинг, `bias_per_category` EMA, multiplicative chains с free coefficients) — **архитектурный долг**, должны исчезнуть.

---

## Personal substrate layer (Rule 9)

Бабушка vs парень vs девушка — разный absolute baseline (HRV ~20ms RMSSD vs ~40ms), разные time-constants recovery, разный capacity. Если substrate primitives хранятся как fixed EMA с одним global `decay=0.9` — overfit под одного user'а.

**Personal layer = 4 observable per substrate axis,** все measured (не tuned):

| Personal primitive | Что описывает | Form |
|---|---|---|
| `personal_baseline` | Точка возврата substrate'а | Long-window posterior (target 7-30d) |
| `personal_range` | Границы нормализации `[0, 1]` | Rolling min/max (target 90d) |
| `personal_τ_recovery` | Скорость возврата к baseline | Median observed recovery time |
| `personal_capacity` | Объём / пропускная способность per контур | Peak observed daily throughput |

Хранятся как `(mean, variance, evidence_count)` posterior. Cold start = median-person prior; convergence к personal через online Bayesian update.

**Multi-source proxy chains** — Polar (HRV) не всегда доступен. Каждый axis = weighted aggregate из всех доступных каналов:

| Substrate axis | Primary | Proxy channels |
|---|---|---|
| `gain` (DA) | engagement | feedback ratio, plan completion, response speed, valence trend |
| `hyst` (5HT) | HRV coherence | response latency variance, sentiment volatility, regularity |
| `aperture` (NE) | HRV stress | rapid bursts, mode switching, urgency phrasing |
| `plasticity` (ACh) | — | strategy switches, surprise frequency, novelty events |
| `damping` (GABA) | — | rest periods, low-activity intervals, calm streaks |

Reliability weights: primary → 1.0, proxy → 0.3-0.6. Без primary → wider CI, system **знает что не уверена** и держится консервативнее.

**Convergence как emergent.** Day 0-7: prior dominates. Day 7-30: CI сужается. Day 30+: full personal model. Drift_rate автоматически замедляется (wide CI → быстрая адаптация, narrow CI → стабильность).

Implementation: [src/substrate/personal_state.py](../src/substrate/personal_state.py) + [src/substrate/median_baddle.json](../src/substrate/median_baddle.json).

---

## 10 формальных требований к continuous substrate consumption

1. **State** — `dev = clamp((current - baseline) / scale, 0, 1)`
2. **Velocity** — `trend = EMA(derivative, time_const=300s)` ∈ [-1, 1]
3. **Activation** — `activation = tanh(Σ w_i × (dev_i + β × trend_i))` ∈ [0, 1]
4. **Competition** — `dominant = argmax(activations)` если `max - second_max > 0.15` else fallback
5. **Decay emerges** — 4 структурных механизма (stimulus disappearance / resource depletion / substrate homeostasis / sync_error feedback). Не explicit `decay = λ × ...`.
6. **Calibration** — `sync_error` directly модулирует edge weights. Continuous adaptation, нет фазы калибровки.
7. **Labels** — `label = anchors[argmax(proximities(state))]`. Для UI, не для decisions.
8. **Substrate primitive** — posterior `(mean, var, evidence)`. Compensation triggers / loop activations / dispatcher policies читают **mean** и адаптируют **conservativeness** через **variance**.
9. **Compensation `δ` derived from variance** — `δ = k × √variance, k ≈ 2`. Не fixed.
10. **Multi-source aggregator для feeds** — `posterior_update = bayesian_update(prior, weighted_observation, evidence_strength)`. Не one-sensor-per-axis.

---

## Per-slice closure rubric

### Substrate stack (Rule 9)

| Slice | Closed | Что |
|---|---|---|
| 0a PersonalState primitive | ✅ `8999e8a` | `(mean, var, evidence)` posterior, Bayesian update, multi-source aggregator |
| 0b РГК integration | ✅ `e90f145` | u_hrv / u_engage / u_feedback / u_plan / u_chat hooks + serialize |
| 0c Proxy extractors | ✅ `162c3bf` | latency variance, sentiment volatility, mode switch frequency |
| 0d All РГК-level sources | ✅ `29d88ad` | u_apply_checkin / u_apply_surprise / u_ach_feed / u_gaba_feed / p_conflict / s_outcome |
| 0e Task feedback loop | ✅ `1afa1df` | complete/abandon/revise → personal_categories; replaces W16.3 calibration.json |
| 0f activity_log signals | ✅ `1fb89b3` | session_duration / rest_gap → personal posteriors |
| 0g Personal τ recovery tracker | ✅ `8611284` | Sustained-signal state machine; observable `personal_tau_s` |
| 0h Sync_error feedback (B4-style) | ✅ via Slice 5 | Absorbed в `B4_Calibration` loop ([src/capacity/loop_engine.py:_activate_b4_calibration](../src/capacity/loop_engine.py)) |
| 0g+ Replace `Decays.X` для substrate axes EMAs | ⚪ moot (formulation устарела) | User-side substrate axes уже **не EMA** — они `_UserAxisProjection` posteriors через PersonalState (Slice 0a-h). `Decays.USER_*` для substrate axes уже removed. Что осталось: (a) `_SYS_DECAYS` system side — design decision keep (graph dynamics, не biological state); (b) aux EMAs (valence/agency/burnout/u_exp/hrv_base_tod) — observables, Rule 9 не требует posterior. Реальный future work — **Slice 5d** (personal_tau consumer, см. Slice 5 deferred ниже) |

### Decision layer (Rule 8)

| Slice | Closed | What collapsed |
|---|---|---|
| **1 capacity_zone** | ✅ 2026-05-02 | UI labels (`phys_ok` / `affect_ok` / `cogload_ok` / `zone` / `reasons`) derived from per-channel `*_pressure < 0.5`; equivalence через `max(a,b)<0.5 ⇔ a<0.5 AND b<0.5` (AND-семантика). Decision sites (`detect_physical_strain_probe`, `chat.py:585`) на pressure threshold. Frontend fallback derive dropped. См. [src/substrate/rgk.py:project("capacity")](../src/substrate/rgk.py) |
| **2 frequency_regime** | ✅ 2026-05-02 | `frequency_regime()` derived из `frequency_proximities()`: `long_wave > 0.5 → "long_wave"; elif short_wave > 0.5 → "short_wave"; else mixed`. Equivalence `min(sigmoids)>0.5 ⇔ all > 0.5`, `max(sigmoids)>0.5 ⇔ any > 0.5`. Идентично old 4-way branching. См. [src/substrate/rgk.py:frequency_regime](../src/substrate/rgk.py) |
| **3 named_state** | ✅ 2026-05-02 | `nearest_named_state()` + `named_state_proximities()` через общий `_compute_distances(target)` helper. argmin(L2) ⇔ argmax(softmax) — monotonic equivalence. См. [src/substrate/user_state_map.py](../src/substrate/user_state_map.py) |
| **4 severity buckets** | ✅ 2026-05-02 | Unified `sync_seeking_fallback` pool с per-message `severity` field (12 entries). `_SILENCE_ANCHORS` dict removed; anchor живёт в data, не в bucket key suffix. См. [src/process/cognitive_loop.py](../src/process/cognitive_loop.py) |
| **5 Power → loop engine** | ✅ done | 5 петель + Dispatcher policy + per-task vector cost. Live arch: [docs/loop-engine.md](loop-engine.md) |
| 6 bias_per_category | ✅ via 0e | Absorbed в Slice 0e — `РГК.personal_categories` |
| **7 surprise/HRV thresholds** | ✅ done | `_threshold_strength(score, threshold, gain)` helper — ReLU + asymptotic saturation. См. [src/process/detectors.py](../src/process/detectors.py) |
| **8 consolidation thresholds** | ✅ audit-only | Все 7 candidate constants — physical floors / identity anchors / quality bounds (Rule 9 § Physical boundaries exception). См. § Live deferred ниже |
| **9 final audit** | ✅ done | 2 real fixes (`HRV_ACTIVITY_THRESHOLD` removed; `chat.py:585` zone→pressure) + classification всех остальных constants как Rule 8/9 exceptions |

---

## Live deferred items (acceptable Rule 8/9 exceptions)

Per-slice: что **сознательно** preserved как physical boundary / structural / cold-start prior, не technical debt.

### Slice 0a-g

- **`personal_tau_s` без consumer** — Tracker observable, никто не читает. Future Slice 5d может использовать per-category personal_τ для task scheduling.
- **Aux EMAs остались** для valence/agency/burnout/checkin (signed `[-1, 1]` OR usage-driven). Это **observables не substrate axes**; Rule 9 не требует posterior. `Decays.USER_DOPAMINE_FEEDBACK / VALENCE / AGENCY / BURNOUT_ENERGY / CHECKIN_*` stay.
- **`hrv_base_tod` 24h окно** — personal_baseline 7-30d window не реализовано. Deferred — потенциально Slice 0g++.

### Slice 0e (task feedback)

- **`task_estimation_ratio = clamp(ratio/2, 0, 1)`** — `2.0` denominator. Stays — это normalization scale для observation feeding posterior, не decision threshold. Personal-aware adaptation работает через accompanying `RatioStats` (Slice 5g).
- **`BIAS_MIN/MAX = 0.5/2.0`** — Slice 5g closed 2026-05-02: bounds derived from per-category log-ratio Welford stats (`category_bias_bounds`). Identity (hardcoded 0.5/2.0) до min_samples (5); после — geometric ±2σ_log bounds, capped к hard_max=5.0. См. [src/substrate/personal_state.py:RatioStats](../src/substrate/personal_state.py).

### Slice 0g+ (design decisions, formulation устарела)

User-side substrate axes уже posteriors (Slice 0a-h); 0g+ как «replace Decays.X для substrate axes» больше не имеет work. Что осталось — design decisions:

- **System side `Resonator(_SYS_DECAYS)` остаётся EMA-based.** System axes (gain/hyst/aperture/plasticity/damping) описывают graph dynamics, не biological state юзера. `NEURO_DOPAMINE = 0.9` etc. — structural fixed. Если позже захотим personal-aware system side — отдельный refactor.
- **Aux EMAs (valence / agency / burnout / u_exp / hrv_base_tod)** остаются с `Decays.USER_*`. Это **observables**, не substrate axes; Rule 9 не требует posterior.

### Slice 1 (capacity)

- **Magic coefficients в `select_tasks_for_briefing`** — `1 - 0.7 × pressure` (max_complexity), `4 × (1 - pressure)` (max_count). Структурные mapping coefficients. Future: parametrize или absorb в loop engine policy.
- **Magic threshold `0.66`** в `detect_capacity_red_state` / `detect_low_capacity_heavy` для emit gate. Smooth alternative deferred — dispatcher всё ещё дискретный.
- **`CAPACITY_PHYS_COHERENCE_MIN` / `BURNOUT_MAX` / `AFFECT_SEROTONIN_MIN` / `DOPAMINE_MIN`** — Slice 5h closed 2026-05-02: personal-derived через [`personal_threshold(posterior, fallback, direction)`](../src/substrate/personal_state.py). `mean ± spread_k × safe_ci_width` как «below/above typical» line; identity (hardcoded fallback) до evidence_count >= CLT minimum (30). Coherence/sero/dopamine — `direction="below"` (low values bad); burnout — `direction="above"` (high values bad).
- **`CAPACITY_COGLOAD_MAX`** остаётся hardcoded — это session accumulator, не chemical posterior axis. Future: per-day cogload distribution → personal p80 baseline.

### Slice 2 (frequency_regime)

- **Magic threshold `0.5` для emit hint** в 3 sites. Sustained-signal gate; smooth alternative требует prompt rewrite.
- **Magic constants `0.6 / 30ms / 0.5 / 0.4 / 0.75`** в `frequency_proximities()` для sigmoid centers. Те же physiological thresholds (`docs/hrv-design.md`).
- **`api_backend._aperture_cap` lerp с `0.4` magic absolute cap** — Rule 9 § Physical boundary (deep response aperture upper bound при стрессе).
- **`heuristic_tone` цепочка** в `cognitive_loop.py` — `elif silence > 0.7 / elif hrv_hint == "напряжён"` — это severity bucket / discrete signal, отдельная Slice 4 / 7 территория.

### Slice 3 (named_state)

- **Magic threshold `0.30` для emit hint** в 2 sites. Significantly-above-uniform-0.125 gate.
- **Magic `scale = 0.3`** в `named_state_proximities()` softmax temperature. Структурный hyperparameter.
- **8 anchor coordinates в `_STATES`** — physical anchors per `docs/neurochem-design.md`, Rule 9 § Median-person prior acceptable.
- **`_NAMED_TO_TONE` mapping** — 6 of 8 anchors. Label-to-label translation, не decision threshold.

### Slice 4 (severity)

- **`_SILENCE_ANCHOR_SIGMA = 0.15`** Gaussian width — структурный hyperparameter (controls sharpness of blending).
- **`severity_score` numeric `{:.0%}` placeholder в LLM prompt** — LLM сам калибрует тон. Stays simple.
- **`workspace.py:317` alert severity = node["severity"] or "info"** — alert routing (не silence severity). Отдельная Slice если alerts перейдут на continuous urgency.

### Slice 5 (loop engine)

- **Slice 5b — B4 adaptive weight calibration** ✅ implemented 2026-05-02. [`LoopCalibration`](../src/capacity/loop_engine.py) — Welford running stats `(activation × Δsync_err)` per main loop. После CLT minimum (30 obs) `weight_multiplier()` boost'ит loops снижавшие sync_err / suppress'ит увеличивавшие. Identity (1.0) до CLT — same pattern как Open Q #6/#7.
- **Slice 5c — Action attribution reverse engineering** ✅ implemented 2026-05-02. [`LoopCalibration.attribute_outcome(outcome, attribution_strength)`](../src/capacity/loop_engine.py) — explicit positive/negative outcome → bump через Welford accumulator (re-uses `observe`). [`РГК.attribute_action_outcome(loop_name, outcome)`](../src/substrate/rgk.py) — hook для callers. Wired в `/assist/feedback`: accepted=+1, rejected=-1 → `_latest_dominant_loop` calibration bump. Approximation: dominant_loop now ≈ dominant_loop в момент reply emit (короткий timespan).
- **Slice 5d — Per-task personal_τ_recovery integration** ✅ implemented 2026-05-02. [`РГК.emit_task_completion(category)`](../src/substrate/rgk.py) tracks inter-completion gaps per category; `category_recovery_factor(category, now) ∈ [0, 1]` — readiness gradient. `select_tasks_for_briefing` sorts filtered tasks по recovery factor desc — recently-completed категории идут в конец. Identity (1.0) до min_samples (3 gaps).
- **Slice 5e — Workspace.select() loop-aware integration** — promote ratio в R1_Flow, suppress в B3_Recovery. v1 не trogает (workspace path bypass'ит dispatcher policy).
- **Phase D `_project_task_cost` math константы** — `(0.5 + 0.5×U)`, `(2.0 - interest)` multiplicative. Future calibration через B4 (Slice 5b теперь живёт; будет влиять как накопится data).
- **Phase D `_DEFAULT_CONTOURS_PER_CATEGORY`** — Slice 5f closed 2026-05-02: per-category contour distribution posterior через `DistributionPosterior` (Welford 3D normalized vector). `_default_contours_for_category(category, rgk=...)` reads posterior, identity (hardcoded prior) до min_samples (5). См. [src/substrate/personal_state.py:DistributionPosterior](../src/substrate/personal_state.py).

### Slice 7 (surprise)

- **`_threshold_strength` `gain=6.0` default** — структурный hyperparameter (sharpness).
- **`HRV_THRESHOLD_SIGMA = 1.5` / `HRV_MIN_DROP_MS = 5.0` / `TEXT_SURPRISE_THRESHOLD = 0.35` / `LLM_SURPRISE_THRESHOLD = 0.5`** — anchor points для `_threshold_strength`. Physical thresholds, конкретные значения произвольны.
- **Sub-noise gate `strength < 0.1`** в `bookkeeping._check_user_surprise` — magic threshold (suppresses noise log/record на quiet signals).
- **`boost = strength > 0.5`** в `u_ach_feed` — discrete decision threshold для fast-decay override. Pragmatic stays simple.
- **`text_surprise_score` weights `+0.45 / +0.30 / +0.15 / +0.25`** — feature engineering (Rule 8/9 не покрывает feature extractor design).
- **`LLM_BORDERLINE_HIGH = 0.45 / LLM_MIN_TEXT_LEN = 15`** — LLM call gate. Cost optimization.

### Slice 8 (consolidation) — audit-only

Все 7 candidate constants — **physical floors / identity anchors / quality bounds**, не decision-layer artifacts. Continuous score не имеет смысла для бинарных structural actions (delete / merge / archive).

| Constant | Classification |
|---|---|
| `CONTENT_CONFIDENCE_THRESHOLD = 0.3` | Quality floor для prune candidate |
| `ACTION_SIGNAL_THRESHOLD = 0.05` | Noise floor для action-signal archiving |
| `WORKSPACE_QUALITY_THRESHOLD = 0.2` | Quality floor для workspace-to-LTM integration |
| `MERGE_THRESHOLD = 0.92` | Identity threshold (semantic «duplicate») |
| `RELATED_THRESHOLD = 0.7` | Semantic anchor для weak related-edge |
| `ARCHIVE_THRESHOLD = 0.05` | Confidence floor near zero |
| `REM_RPE_THRESHOLD = 0.15` | Emotional intensity floor для REM episode |

---

## Constants kept hardcoded by design (не auto-calibrate, rationale)

После Slice 5b/c/d/f/g/h closure все reasonable auto-calibration кандидаты implemented (см. § Per-slice rubric). Что осталось hardcoded — **сознательное решение** per group ниже. Каждая категория имеет explicit re-trigger condition если paradigm shift.

### A. Physical floors / boundaries (нормализация, не tuning)

`[0, 1]` clamping, `±1` topology signs на edges, sigmoid input centering — это **математические primitives**, не data-driven. Replacing их auto-calibration не имеет смысла (не «free parameter» что подгоняется к user'у).

| Constant | Где | Что |
|---|---|---|
| `[0, 1]` clamps | везде | Physical normalization |
| `±1` edge signs | graph_logic | Topology direction |
| `BIAS_MIN/MAX` clamping bounds (ceiling 5.0) | calibration.py / RatioStats | Sanity ceiling даже на personal-derived (no 10× bias) |
| `_DISTRIBUTION_MIN_SAMPLES = 5`, `_RATIO_MIN_SAMPLES = 5`, `_CLT_MIN_EVIDENCE = 30` | personal_state.py | CLT-light minimums — statistical theory, not tuning |

**Re-trigger:** never (physical primitives).

### B. Structural hyperparameters (sharpness controls)

Параметры что управляют **shape** функции, не **value**. Подгонка возможна но low value (sharpness — design choice, не personal trait).

| Constant | Где | Что |
|---|---|---|
| `gain = 6.0` в `_threshold_strength` | detectors.py | ReLU sharpness → asymptotic saturation |
| `_SILENCE_ANCHOR_SIGMA = 0.15` | cognitive_loop.py | Gaussian width для weighted pool |
| `scale = 0.3` в `named_state_proximities` | user_state_map.py | Softmax temperature для blending |
| `spread_k = 0.5` в `personal_threshold` | personal_state.py | Multiplier для safe_ci_width в derived threshold |
| `_LOOP_CAL_LEARNING_RATE = 0.1` | loop_engine.py | Welford update step для loop weights |
| `_LOOP_CAL_MULTIPLIER_MIN/MAX = 0.5/2.0` | loop_engine.py | Loop never disabled полностью / runaway prevention |

**Re-trigger:** observation что user-specific sharpness needed (e.g. некоторые users отзываются на чёткие emit'ы, другие на gradient — нужна A/B).

### C. Emit gate thresholds (Slice 5i — explicitly skipped)

`pressure >= 0.66`, `proximity >= 0.5`, `proximity >= 0.30` для emit decisions в detectors. Auto-calibration **сознательно не делается**:

| Constant | Где | Rationale |
|---|---|---|
| `0.66` red gate | `detect_capacity_red_state`, `detect_low_capacity_heavy`, `detect_physical_strain_probe` | Sustained-signal protection: short pressure spikes ≠ red state |
| `0.5` для freq_hint emit | `assistant_exec.py` / `routes/chat.py` / `cognitive_loop.py` | Mixed/border state — не emit; smooth alternative требует prompt template rewrite |
| `0.30` для named_state hint | `assistant_exec.py` / `cognitive_loop.py` | Significantly-above-uniform 0.125 gate |

**Why not auto:** **emit gate semantics ≠ tunable parameter** — это «threshold за которым state становится emit-worthy», design choice. Personal sensitivity already feeds через **Slice 5b/c LoopCalibration** (loop weight multipliers + dispatcher policy adapts indirectly). Direct adaptation gates marginal value поверх existing feedback path.

**Re-trigger:** если 5b/c per-loop adaptation окажется недостаточным granularity (нужна per-detector calibration, не per-loop) — extend на percentile-of-history per detector. До тех пор — gates structural.

### D. Feature engineering weights

Параметры feature extractor'ов (regex match scores, LLM cost gates). Это design extractor'а, не data-driven calibration.

| Constant | Где | Что |
|---|---|---|
| `text_surprise_score` weights `0.45 / 0.30 / 0.15 / 0.25` | detectors.py | Regex marker categories (strong/medium/soft/burst) |
| `LLM_BORDERLINE_HIGH = 0.45` | detectors.py | Cost gate — skip LLM при confident regex |
| `LLM_MIN_TEXT_LEN = 15` | detectors.py | Min text length для LLM call (cost optimization) |

**Re-trigger:** Feature extractor redesign (заменить regex на embeddings, etc.) — auto-calibration не применима к этим constants in current form.

### E. Median-person prior seed values

Cold-start значения для PersonalState posteriors. **By design** — drift'ят к personal через evidence (это и есть Rule 9 § Cold start prior).

| Constant | Где | Что |
|---|---|---|
| `mean=0.5, var=0.04` per axis в `median_baddle.json` | substrate/median_baddle.json | Cited norms (Shaffer 2017 / Woods 2015 / NHANES) — Open Q #5 closed |
| `_DEFAULT_CONTOURS_PER_CATEGORY` | tasks.py | Cold-start prior per category — Slice 5f reads posterior после accumulation |
| `_FALLBACK_CONTOURS = {phys: 0.20, affect: 0.30, cogload: 0.50}` | tasks.py | Fallback для unknown category |
| `_STATES` 8 anchor coordinates | user_state_map.py | Physical anchors per neurochem-design.md |
| Sensor reliability priors в `median_baddle.json` | substrate/median_baddle.json | Literature priors — observed correlation overrides через `effective_sensor_weight` (Open Q #6) |

**Re-trigger:** never as constants (это by design priors). Re-trigger для **values themselves** — обновление literature norms (e.g. new HRV population study).

### F. Operational / structural decisions (не behavior)

| Constant | Где | Что |
|---|---|---|
| `_SYS_DECAYS` для system Resonator | rgk.py | System axes describe graph dynamics, не biological state — design decision keep EMA-based |
| Aux EMAs (`Decays.USER_VALENCE` / `AGENCY` / `BURNOUT_ENERGY` / `CHECKIN_VALENCE`) | ~~rgk.py~~ | **Retired Slice 0g++ TD #19 (2026-05-04)** — aux axes мигрированы на posterior projection (`_AuxAxisProjection`). Same Rule 9 pattern что chem axes |
| `_NAMED_TO_TONE` mapping (6 of 8 anchors) | cognitive_loop.py | Label-to-label translation, не decision threshold |
| Magic coefficients в `select_tasks_for_briefing` (`1 - 0.7×p`, `4×(1-p)`) | tasks.py | Structural mapping — pressure → max_complexity / max_count gradient |
| `_project_task_cost` shape `(0.5+0.5×U)`, `(2.0-interest)` | tasks.py | Multiplicative shape function — auto-calibration требует gradient descent, low priority |

**Re-trigger:** Personal-aware system Resonator (если хотим mirror personal на system side); или Power formula tuning через completed task feedback gradient.

### G. Identity / quality bounds (Slice 8 audit-only)

7 consolidation thresholds — **physical floors / identity anchors / quality bounds**, не decision artifacts. См. § Slice 8 audit table выше.

**Re-trigger:** Graph schema change (continuous edge weights) — заменит bucket thresholds.

---

## Что preserved (структура, не артефакт)

| Component | Почему остаётся | Расширение по Rule 9 |
|---|---|---|
| **РГК substrate (5-axis EMA infrastructure)** | Continuous primitive, инерция через EMA | EMA → PersonalState posterior per axis |
| **R/C mode bit + hysteresis** | Physically bistable резонатор | — (structural) |
| **balance corridor `[0.5, 1.5]`** | Био-обоснованные boundaries health'а | — (structural physiological) |
| **EMA time constants для system cadence** | NAND tick rate, idle multipliers — architectural | — (system-level fixed) |
| **EMA time constants для substrate axes** | Primitive «инерция» — но **personal**, не fixed | `Decays.X` для axes → `personal_τ` derived (Slice 0g+) |
| **`sync_error` как prime directive** | Continuously модулирует edge weights | — |
| **Beta-prior infrastructure** | Bayesian inference primitive | Расширяется на substrate primitives |
| **Reference tasks library (W16.3 → personal_categories Slice 0e)** | Median-person prior | Расширяется: prior per substrate axis, не только per task category |
| **Power concepts (V, U, P, interest, chem_state, contours)** | Направление измерений правильное | Personal capacity per contour |
| **8-region map + named_state labels** | UI labels поверх continuous coordinate | — |
| **sync_regime FLOW/REST/PROTECT/CONFESS** | Уже derived label (W8 closure) — keep as label | — |
| **`hrv_base_tod` per time-of-day** | Personal baseline 24h окно | Расширяется на 7-30d window per axis |

---

## Open questions — resolutions

| # | Вопрос | Status | Resolution |
|---|---|---|---|
| 1 | R/C mode bit как binary | ✅ implemented | **Bistable kept** — neuronal switch это bistability. `THETA_ACT=0.15` / `THETA_REC=0.08` ([rgk.py:_UserSubstrateProjection](../src/substrate/rgk.py)) |
| 2 | `active_if` conditions с discrete check | ⚪ moot | Concept никогда не материализован — loop_engine activations используют tanh weighted sum без discrete gating. `active_if` живёт только как planned form в [docs/power.md](power.md). Resolution `gate ∈ [0, 1]` остаётся guidance если когда-либо появятся |
| 3 | `docs/power.md` судьба | ✅ implemented | Переписан 2026-05-01 под personal posterior + loop activation. Концепты V/U/P/interest/contours preserved |
| 4 | `STUCK_THRESHOLD = 3` в NAND | ✅ implemented | **Structural** — counter с bistable detection (synaptic depression / habituation analog) |
| 5 | Median-person prior data source | ✅ implemented 2026-05-02 | Cited norms добавлены в [median_baddle.json `_meta.citations`](../src/substrate/median_baddle.json) — Shaffer & Ginsberg 2017 (HRV), Woods et al. 2015 (RT), NHANES 2005-2006 (activity). Per-axis source комментарии mapped к references. `_meta.review_status` removed — placeholder TODO closed |
| 6 | Proxy weights — сами не подгонки? | ✅ implemented 2026-05-02 | [`SensorCorrelationTracker`](../src/substrate/personal_state.py) — Welford online Pearson correlation между всеми sensor pairs, accumulated в РГК. `effective_sensor_weight(sensor, axis, tracker) = max(literature_prior, |observed_correlation|)` после CLT minimum (30 paired samples). Floor от prior — proxy не disable'ится noisy correlation на маленькой выборке. Persistence через serialize_user / load_user |
| 7 | Personal `δ` validation | ✅ implemented 2026-05-02 | [`PersonalState.safe_ci_width(k=2.0)`](../src/substrate/personal_state.py) — `max(k×σ_personal, k×σ_prior)` до `evidence_count >= 30` (CLT minimum). После — pure posterior σ. `is_confident(threshold)` использует safe_ci_width — system не считает себя confident на early evidence даже при случайно low variance |

---

## Связь

- [docs/architecture-rules.md § Правило 8](architecture-rules.md) — discrete decision layer как долг
- [docs/architecture-rules.md § Правило 9](architecture-rules.md) — substrate parameters это distributions, не stored constants
- [docs/loop-engine.md](loop-engine.md) — Slice 5 live implementation (5 петель + dispatcher policy + per-task vector cost)
- [docs/power.md](power.md) — concepts V/U/P/interest/contours preserved + Power inputs (data layer) + Power activation (loop engine)
- [docs/synchronization.md](synchronization.md) — W16 substrate (cone+rgk) + Beta-prior infrastructure
- [docs/calibration.md](calibration.md) — median-person prior как seed
