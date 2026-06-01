> ⚠️ **V1-АРХИВ — не актуально для V2.** Описывает удалённую RGK-парадигму
> (`РГК` / `distinct()` / `loop_engine` / `sync_error`-прайм-директива; код в `v1/`).
> V2 заменил субстрат на волны + нейрохимию — актуальное в
> [../how-baddle-works.md](../how-baddle-works.md) · [../paradigm.md](../paradigm.md) ·
> [../role-map.md](../role-map.md). Сохранено как историческая ссылка; внутренние ссылки могут быть битыми.

# Архитектурные правила Baddle

> Десять правил, на которые проект коллапсирует. Каждая фича — выражение одного из них; новый тип логики — расширение конкретного правила, не отдельная подсистема.

---

## Зачем правила

При feature-burst разработке проект растёт как 20+ параллельных подсистем — каждая со своим throttle, decay, persistence. Структурно большая часть TODO — выражения 5-7 простых паттернов, которые проще вынести как абстракции один раз.

Аудит реальности (2026-04-25): 60% `src/` — каркас семи правил, 39% — inherent IO (104 Flask routes + persistence), ~10% — bespoke pockets подлежащие cleanup. Реалистичный floor проекта ~22-23k LOC. Правила не дают «5k LOC silver bullet», они дают **низкий barrier на новую фичу** (добавить декларацию, не строить подсистему) и **читаемую архитектуру** (один контракт = один файл, не разбросано по 5 файлам).

---

## Правило 1 — Любое событие к юзеру это Signal

**Контракт:** `Signal(type, urgency, content, expires_at, dedup_key, source)`. Детектор — pure-function `(ctx) -> Optional[Signal]`. Один dispatcher с attention-budget per window решает что эмитить, что дропнуть в `data/throttle_drops.jsonl`.

**Каркас:** [src/process/signals.py](../src/process/signals.py) — `Dispatcher` + `Signal`. [src/process/detectors.py](../src/process/detectors.py) — 21 pure-function детектор с urgency-эвристиками (3 state indicators + 4 simple + 5 medium + 4 heavy + 5 analogy probes). Подключение: `cognitive_loop._loop` → собирает кандидаты → `dispatcher.dispatch(candidates, now, push_muted=..., policy=...)` → `_emit_alert` для emitted.

**Что коллапсируется:** 21 throttle-каскад, 15+ `*_INTERVAL` констант, `_log_throttle_drop`, `SUGGESTIONS_MAX_PER_DAY`, per-detector quiet logic — всё либо встроено в dispatcher (budget/dedup/expires), либо умирает.

**Связано:** [alerts-and-cycles.md](alerts-and-cycles.md) — полная карта детекторов и throttling math.

---

## Правило 2 — Любая производная метрика это EMA

**Контракт:** `EMA(initial, decay=...)` или `EMA(initial, time_const=...)`. Один primitive, один файл констант (`Decays`/`TimeConsts`).

**Каркас:** [src/ema.py](../src/ema.py) — `EMA`/`VectorEMA` + `Decays`/`TimeConsts`. После Phase D `Resonator` ([src/substrate/rgk.py](../src/substrate/rgk.py)) хранит 5 chem-параметров как EMA-атрибуты, feeders explicit (`feed_acetylcholine(novelty, boost=False)`), без event-routing layer.

**Что коллапсируется:** 20+ `update_from_*` методов → explicit `feed_*` методы на Resonator/UserState. Scattered decay constants → один `Decays` namespace. 3D legacy vector (DA, 5HT, NE) → `Resonator.vector()`. Capacity (3 параллельных контура) — derived поверх Resonator.

**Связано:** [neurochem-design.md](neurochem-design.md) — реализация пяти модуляторов.

---

## Правило 3 — Любое знание это нода графа

**Контракт:** `record(type, content, refs=[])` — нода с типом и ссылками. Поиск через `nodes_where(type=...)`/`nodes_near(embedding=...)`. Связи через `distinct()` (см. Правило 4).

**Каркас:** [src/memory/graph_logic.py](../src/memory/graph_logic.py) — операции над графом. [src/graph_store.py](../src/graph_store.py) — persist. Производные: `state_graph` (история тиков), `solved_archive` (RAG over solved goals), `consolidation` (REM/прорастание).

**Что коллапсируется (условно — правило спорное):** часть `goals_store.py` / `recurring.py` / `activity_log.py` / `patterns.jsonl` могла бы стать filter'ами над графом. Trade-off: goals имеют transactional семантику (atomic `record_instance`) — append-only граф при crash даёт half-states. Компромисс — `goal_instance` как нода с ref в goals_store, не замена store'а. Параллельные хранилища допустимы там, где transactional семантика реально нужна.

**Beta-prior sidecar на confidence:** каждая нода держит `alpha/beta` (Beta-distribution) рядом со scalar `confidence`. Confidence остаётся authoritative из `_bayesian_update_distinct` (γ-modulation + RPE feedback). alpha/beta — independent evidence accumulator: total = alpha+beta растёт монотонно с каждым observation через `_bump_evidence(node, supports, strength)`. UI получает `confidence_total` + `confidence_ci` (95% credible interval) — отличает «пусто 0.5» от «conflicting 0.5». См. [src/memory/graph_logic.py](../src/memory/graph_logic.py) `_beta_*` helpers + Outcome Calib tab.

**Связано:** [ontology.md](ontology.md) — схемы node-типов; [storage.md](storage.md) — persistence формат.

---

## Правило 4 — distinct() единственный примитив рассуждения

**Контракт:** `d = distinct(A, B) ∈ [0, 1]` — мера различия двух идей. Все операции (SmartDC, Pump, Novelty, Embedding-first) — надстройки над `distinct`. Зоны (`τ_in=0.3`, `τ_out=0.7`) разбивают d на согласие / исследование / конфликт.

**Каркас:** [src/main.py:distinct_decision](../src/main.py) + [src/process/nand.py](../src/process/nand.py). Адаптивная чувствительность `γ = 2.0 + 3.0·NE·(1−S)` — байесовское обновление в логарифмическом пространстве: `new_logit = old_logit − γ·d + log(prior)` → softmax с температурой T (адаптивна по KL между тиками).

**Дисциплина:** не писать cosine_similarity мимо `distinct()`. Один путь к мере различия — один файл констант — один трейс отладки.

**Связано:** [nand-architecture.md](nand-architecture.md) — почему один примитив + три зоны вместо булевой логики.

---

## Правило 5 — PE единственный драйвер автономного поведения

**Контракт:** 5 PE-каналов (`user_pe`, `agency_gap`, `hrv_pe`, `self_pe`, plus optional channels) → max → `imbalance_pressure` (EMA) → `_idle_multiplier` (замедляет циклы при перегрузе) и intensity для alerts. Всё что система делает «сама» — отсюда.

**Каркас:** агрегация в [`РГК.combined_imbalance()`](../src/substrate/rgk.py) — `max(user_pe, self_pe, agency_gap, hrv_pe)`. [cognitive_loop._advance_tick](../src/process/cognitive_loop.py) → `r.combined_imbalance()` → `r.p_tick(dt, sync_err, imbalance)` обновляет pressure layer. `_rgk.imbalance_press` peak'ит когда модель stale → idle slowdown сохраняет budget.

**Что коллапсируется:** мета-controller decisions (когда замедлить, когда гасить, когда тревожить) — все из одной величины. Новые PE-каналы добавляются в max, поведение наследуется.

**Связано:** [friston-loop.md](friston-loop.md) — canonical PE layer; «отсутствующий объект» (PE=0 при молчании юзера) → замкнутый контур → руминация.

---

## Правило 6 — Состояние = один резонатор, всё остальное проекции

**Контракт:** один `Resonator` (5 chem axes — gain/hyst/aperture/plasticity/damping = DA/5HT/NE/ACh/GABA + R/C bit + balance()). `РГК` = single resonator с двумя facets (input-driven + intrinsic) + auxiliary state (valence/agency/burnout, predictive baselines, pressure accumulators). Всё остальное — проекции через `project(domain)`. Math invariant; previously framed bilaterally («user mirror + system mirror»), теперь single resonator под companion paradigm (см. [wave-paradigm.md § Single resonator architecture](../docs/wave-paradigm.md)).

**Каркас:** [src/substrate/rgk.py](../src/substrate/rgk.py) — `Resonator` + `РГК` + `project()`. Singleton `get_global_rgk()`: production bootstrap shares один объект (каскад зеркал — один резонатор, не три). После B5 + W10 facades удалены: `Neurochem` (W4), `ProtectiveFreeze` (W3), `UserState` class shim (W10, 2026-05-04) — всё в `_rgk` напрямую. `src/substrate/baddle_observation.py` остался как module-level helpers (`compute_sync_error/regime`, balance gates).

**Балансовая формула:** `balance = (DA · NE · ACh) / (5HT · GABA)`. Корридор `[0.3, 1.5]` маркирует здоровый резонанс. Diagnostic скаляр для долгосрочного здоровья системы.

**Дисциплина:** не плодить parallel state-контейнеры. Если новое поле — это chem axis, расширяем Resonator. Если derived от chem — projector в `RGK.project()`. Если bespoke (sensor passthrough, aggregate) — поле РГК, но прямое чтение/запись через property proxy.

**Связано:** [neurochem-design.md](neurochem-design.md) — 5 модуляторов и balance(). [resonance-model.md § 5 axioms](resonance-model.md) — теоретическая основа.

---

## Правило 7 — Не давить, а инвертировать

**Контракт:** R/C bit на резонаторе через гистерезис (`Resonator.MODE_ACT=0.15 / MODE_REC=0.08` — численно совпадают с `_rgk.FREEZE_*` thresholds, физически одно явление с разных точек зрения). Mode `R` (passive resonance) — пассивный приёмник, следует за полем. Mode `C` (counter-wave) — генератор инверсной волны, разрывает деструктивный аттрактор. При `user.mode == 'C'` ИЛИ `user.balance() > 1.5` (гиперрезонанс — мания/срыв) push-style сигналы (sync_seeking, recurring_lag, observation_suggestion, morning_briefing) понижают urgency на 0.3 — не усиливают давление. Disjunction формализована в `is_push_muted(rgk)` — counter-wave (mode bit) и гиперрезонанс (chem balance) сходятся в одну подавляющую логику.

**Каркас:** `Resonator.update_mode(perturbation)` — гистерезисный flip. `cognitive_loop._advance_tick` вызывает каждый tick с `sync_err` (input-driven facet) и `combined_imbalance` (intrinsic facet). `signals.py` определяет `COUNTER_WAVE_PUSH_TYPES`; `Dispatcher.dispatch()` принимает `push_muted: bool` параметр (caller вычисляет через `is_push_muted(rgk)`).

**Три способа инверсии (без давления):**
- **Инверсия частоты** — генерировать сигнал противоположный фундаментальной гармонике паттерна (парадоксальная интенция Франкла).
- **Рассинхронизация задержкой** — пауза в цикле обратной связи. `suppress observation_suggestion` при `last_input < 10min`.
- **Смена несущей** — сменить канал/тон/модальность так, чтобы старый аттрактор физически не поддерживался. Tone choice в `_generate_sync_seeking_message` (caring/curious/reference/simple).

**Критерий для новых детекторов:** если сигнал усиливает паттерн юзера (через осуждение, моральное давление, повтор «ты должен») — давит, отрицательная обратная связь. Если разрывает резонанс через инверсию/паузу/смену несущей — корректирует, система переходит в новый аттрактор.

**Связано:** [resonance-model.md § Две роли одного резонатора](resonance-model.md). Аналоги в психотерапии: парадоксальная интенция Франкла, парадоксальное предписание Вацлавика, «Po» де Боно.

---

## Правило 8 — Discrete buckets и hardcoded thresholds = архитектурный долг

**Контракт:** в decision layer все substrate readers потребляют **continuous signals**. Если код branch'ит на дискретный bucket (`if zone == "red"`, `if level == "high"`) или сравнивает с hardcoded threshold (`if balance > 1.5`) для **принятия решения** — это артефакт, не структура. Дискретные вещи допустимы только как (a) UI labels для людей или (b) physically bistable structure с био-обоснованным hysteresis.

**Откуда долг возникает:** параметр не выводится из субстрата — либо free (можно крутить как удобно), либо ad-hoc (удобная точка, не следствие структуры). Признак: «нужно подождать данные и подкрутить» → калибровочная фаза вместо архитектурной convergence.

**Структурные исключения (остаются дискретными):**
- **R/C mode bit + hysteresis** на резонаторе (`THETA_ACT=0.15` / `THETA_REC=0.08`) — physically bistable, mirror ProtectiveFreeze. Это primitive РГК.
- **Balance corridor** (`[0.5, 1.5]`) — boundaries health'а, био-обоснованы (гиперрезонанс/гипостабильность).
- **EMA time constants** — `decay=0.9` означает «инерция в секундах», физически интерпретируется. Не free coefficient.
- **Beta-prior primitives** (`alpha/beta/CI`) — bayesian inference primitive, не калибрация.
- **Reference anchors как seed** (W16.3 median-person prior) — initial baseline, далее continuous adaptation.
- **`sync_error` как prime directive** — единственная метрика ценности. Continuously модулирует edge weights в decision layer.

**Артефакты (формы, должны стать continuous — концепции preserved):**

- Hardcoded thresholds в decision layer (`STATE_HIGH_THRESHOLD = 0.55`, `CAPACITY_*_MIN`, surprise/urgency thresholds, etc.) — пороги артефакт, observable continuous остаётся
- Discrete buckets над continuous observable (`capacity_zone: green/yellow/red`, `severity: light/medium/severe`, `level: low/med/high`) — bucket артефакт, underlying continuous signal остаётся
- Discrete classifiers как input для решения (`frequency_regime: short_wave/long_wave/mixed/flat`) — classifier артефакт, HRV signals continuous остаются
- Branching на дискретный label (`if regime == "stress": ...`, `if named_state.key == "overload": ...`) — branching артефакт, состояние continuous остаётся
- Multiplicative chains с free coefficients как форма (`Power = U × V × P × interest × chem_modulator`) — **форма (произведение скаляров с фиксированными γ/weights) артефакт; концепции V/U/P/interest/chem_state остаются** (направление измерений)
- Magic budgets (`budget = 5/hour`) — magic constant артефакт, budget концепт остаётся (derived от dominant loop)
- Decay parameters как free variables (`λ` в leaky integrator) — λ артефакт, decay как явление emerges из substrate
- `bias_per_category EMA` как separate calibration loop — separate offline pass артефакт, концепт «личная систематическая ошибка» остаётся (continuous adaptation через sync_error)

**Принцип:** в каждой паре артефакт/концепция — концепция (что измеряем / какое явление) остаётся; артефакт (форма реализации) меняется на continuous.

**Что замена даёт:**
- `dev ∈ [0, 1]` (отклонение от baseline) + `trend ∈ [-1, 1]` (скорость) — состояния
- Weighted sum + smooth nonlinearity (`tanh`) вместо if/else
- Competition (softmax с lateral inhibition) вместо max(scores) с buckets
- sync_error continuously модулирует edge weights — нет offline calibration
- Decay emerges из baseline pull substrate'а + ресурсного истощения + competition R↔B петель
- Labels для UI вычисляются как proximity к anchors (continuous Voronoi)

**Каркас:** не отдельный модуль. Это **filter для всех остальных правил** + **single source of truth = РГК + cone**. Decisions читают continuous substrate. Discrete labels только для UI/логирования.

**Что коллапсируется:** 59 `_THRESHOLD` constants пересматриваются (большая часть удаляется); capacity_zone branching заменяется на `capacity_dev[contour]`; frequency_regime classification — на continuous HRV signals напрямую; named_state branching — на proximity vector; severity buckets — на continuous score; chem_modulator + bias_per_category EMA — на continuous edge gain modulation через sync_error.

**Migration spec:** [docs/continuous-substrate.md](continuous-substrate.md) — project-wide refactor по slice'ам.

**Связано:** [foundation § Метод](foundation.md), [docs/continuous-substrate.md](continuous-substrate.md) (project-wide migration), [docs/synchronization.md](synchronization.md) (cone+rgk как single source).

---

## Правило 9 — Параметры это distributions, не константы

**Контракт:** substrate primitive держит posterior distribution `(mean, variance, evidence_count)` от observations, не stored constant. Personal layer (baseline / range / time-constants / capacity per axis) обновляется online Bayesian update'ом по любым доступным sensor channels (multi-source proxy). Cold start = median-person prior из public norms; convergence к personal через накопление evidence — variance сужается, drift_rate замедляется автоматически.

**Откуда долг возникает:** stored constant в substrate (`decay=0.9`, `baseline=0.5`, `threshold=0.35`, `weight=0.8`) предполагает «средний человек = константа, подкрутим под Igor'а». Реальность: бабушкин HRV baseline ≠ парня; женский цикл ≠ мужского; recovery после стресса — индивидуально. Любая stored constant либо overfit'ит под одного user'а, либо underfit'ит для всех остальных. Признак: «нужно подождать 2 недели и подкрутить» = калибровочная фаза вместо continuous Bayesian convergence.

**Структурные исключения (числа допустимы):**
- **Physical boundaries `[0, 1]` / `[-1, 1]`** — нормализация, physical constraint, не tuning.
- **Topology signs (`±1` на edges)** — направление связи, structural не numeric.
- **Bayesian primitives** (Beta-prior `α/β`, Gaussian `σ`) — математический primitive, не калибрация.
- **Compensation `δ = k × personal_σ`** — derived from variance; `k` обоснован статистически (2σ ≈ 95% baseline tolerance), не free.
- **Median-person prior seed** — initial baseline из public norms (HRV nominal range, RT distribution). Обоснован как «средний человек», не как «средний Igor». Drift'ит к personal по мере evidence.

**Артефакты (формы — должны стать posterior'ами):**

- Fixed `Decays.X = 0.9 / 0.95` для substrate axes — должен быть `personal_τ` derived from observed recovery times после deviation events
- `baseline = 0.5` hardcoded — должен быть `personal_baseline` (long-window EMA 7-30d на каждом sensor)
- `clamp(value, 0, 1)` без personal scale — должен быть `(value - personal_min) / (personal_max - personal_min)` с rolling window
- One-sensor-per-axis маппинг (HRV→hyst, engagement→gain) — должен быть **multi-source weighted aggregate**. Если primary sensor (Polar) отсутствует — proxies (response latency, sentiment volatility, interaction regularity) поддерживают axis с более широким CI
- Loop activation weights `r1 = 0.8 × d + 0.6 × h - ...` — initial seed weights из bio prior; адаптация через `B4_Calibration` пропорциональная `sync_error trend`, не stored constants
- «Calibration phase» как отдельная стадия — заменяется continuous online posterior update с первого тика

**Принцип:** substrate state = `(posterior_mean, posterior_variance, evidence_count)`, не один float. Variance известно — system **знает где она не уверена** и держится консервативнее (compensation triggers conservative при wide CI; prior dominates дольше). Convergence — emergent property Bayesian update, не отдельный step.

**Что замена даёт:**

- Persona = statistical signature substrate'а во времени, не enum. Бабушка / парень / девушка проявляются автоматически через personal posteriors — без явных полей возраст/пол.
- Cold start работает с первого тика на median-person prior; не нужны calibration UI / «wait 2 weeks» notices.
- Sensor-agnostic: HRV есть → narrow CI быстро; HRV нет → proxies держат axis с wider CI, system не падает.
- Bayesian decay: variance сужается с evidence, drift_rate замедляется автоматически — нет ручной подкрутки.
- Self-knowledge: system **знает что не знает** через variance — UI может честно показывать «calibration confidence».

**Каркас:** не отдельный модуль. Это слой над Resonator (substrate primitives) и Power концептами. `PersonalState` wrapper с `(mean, var, sensors_weights, evidence_count)` per primitive. Multi-source aggregator для proxy feeds. Median-person seed из `data/median_baddle.json` (public norms). См. [docs/continuous-substrate.md § Personal substrate layer](continuous-substrate.md).

**Что коллапсируется:** `Decays.NEURO_DOPAMINE = 0.9` фиксированный → `personal_τ` derived; `hrv_base_tod` per time-of-day → расширяется на personal_baseline 7-30d; one-sensor-per-axis → multi-source aggregator; W15.4 calibration phase → встраивается в B4_Calibration петлю; «median-person bias» из W16.3 → переинтерпретация как initial seed для PersonalState'ов.

**Связь с Правилом 8:** Правило 8 говорит «не дискретное в decision layer; continuous observable». Правило 9 идёт глубже: continuous значит **distribution per person**, не stored point. Composable: Rule 8 убирает discrete switch'и, Rule 9 говорит как хранить continuous primitives.

**Связано:** [Правило 8](#правило-8--discrete-buckets-и-hardcoded-thresholds--архитектурный-долг) (composable), [docs/continuous-substrate.md § Personal substrate layer](continuous-substrate.md) (implementation), [docs/synchronization.md](synchronization.md) (Beta-prior infrastructure уже в коде, расширяется на substrate primitives), [docs/calibration.md](calibration.md) (median-person prior как seed).

---

## Правило 10 — Никаких backward-compat fallback'ов

**Контракт:** Baddle в активной разработке (single-user). Никаких backward-compat hacks для legacy state / saves / API contracts / hardcoded defaults «на всякий случай». Чистый break > shim. Старые saves пусть падают / re-init'ятся; deprecated имена удаляются `git mv` + sweep callers, не оставляются как alias; default'ы чьё значение объявляет policy — удаляются, policy required.

**Откуда долг возникает:** «оставлю default чтобы не ломать существующие callers» / «pad из старого формата на случай старых saves» / «alias на старое имя пусть будет». Каждый такой shim — лишний branch в loaders, скрытый предположение в init, mental overhead при чтении кода. Через год — слой shim'ов вокруг чистой формы.

**Anti-patterns:**
- `if old_format: convert; else: use_new` ветки в loaders / state load
- `kwargs.get("legacy_field", default)` на removed поля
- `if hasattr(obj, 'new_attr'): ... else: pad_default` shims
- `def fn(x, policy=None)` с `policy or get_policy("default")` внутри — если policy теперь источник правды, она required; centralized fallback к default policy = тот же hack
- Hardcoded `=5` defaults на параметрах которые теперь должна давать policy
- Re-export deleted symbols из нового module под старым именем

**Структурные исключения:**
- **Defensive try/except runtime stability** — explicit fallback при actual exception (loop engine raised → log + use named default policy explicitly). Это не legacy-compat, это resilience. Granularity важна: один централизованный explicit fallback на named exception ≠ implicit None default «на всякий».
- **Calibration notes** — `# TODO: calibrate after 1-2 mo data` на physical constants OK, это future-pointer не fallback.

**Что замена даёт:**

- Каждое имя в коде — текущая правда, не «может быть старая семантика». Чтение прямое.
- Удаление dead code тривиально (нет `if old_format` ветки которую страшно убрать).
- Migration boundaries чистые: один commit «новая форма + удаление старой», не цепочка «add new → maintain both → eventually remove».
- Loaders/init не несут implicit assumption stack про historical formats.

**Применение:**
- При смене dimension / shape state (3D → 5D vectors, новые поля): не делать graceful pad — старые saves пусть re-init'ятся.
- При rename: `git mv` + sweep callers + удалить старое имя, без alias.
- При удалении endpoint / поля / метода: удалять, не deprecate.
- При смене формул / threshold'ов: заменить полностью, не dual-maintenance.
- При добавлении required parameter (policy после loop engine): убрать default, обновить callers — все, не «пусть кто-то пользуется старым default».
- prime_directive.jsonl и подобные накопления: если formula меняется — trend break OK. Не цеплять scale за старые числа.

**Каркас:** не отдельный модуль — это политика над всеми модулями. Single-user проект делает clean break дешёвым (нет внешних потребителей). Это правило кодифицирует принцип «B5 урок: facade прячет inconsistencies — backward-compat = facade во времени».

**Связано:** [Правило 8](#правило-8--discrete-buckets-и-hardcoded-thresholds--архитектурный-долг) и [Правило 9](#правило-9--параметры-это-distributions-не-константы) (когда новая форма заменяет старую — удаляем старую целиком, не оставляем dual code paths).

---

## Фильтр для новых фич

Любая новая фича проходит через filter:

1. **Это новый детектор в dispatcher?** — OK, написать как Signal-producer (Правило 1).
2. **Это новый derived metric?** — OK, EMA-атрибут на Resonator/UserState + 1 feeder (Правило 2).
3. **Это новый тип ноды графа?** — OK, через `record(type=...)` (Правило 3).
4. **Это новый chem axis?** — OK, добавить в `Resonator.__init__` + `balance()` coverage + 1 feeder (Правило 6).
5. **Branch'ит ли на дискретный bucket / hardcoded threshold для решения?** — **СТОП по Правилу 8**. Reformulate в continuous: `dev ∈ [0,1]` + weighted sum + smooth nonlinearity. Discrete остаётся только как UI label или physically bistable structure (R/C, balance corridor). «Нужно подождать данные подкрутить» = тот же признак — параметр не выводится из субстрата.
6. **Хранит stored constant как substrate parameter (decay / baseline / weight / threshold)?** — **СТОП по Правилу 9**. Reformulate как `PersonalState(mean, var, evidence)` posterior с median-person prior + multi-source observations. Если параметр действительно структурный (physical boundary, topology sign, Bayesian primitive) — задокументировать в exception list.
7. **Оставляет fallback / default / shim для legacy формы или удалённого API?** — **СТОП по Правилу 10**. Clean break: удалить старую форму целиком, sweep callers, ни одного `or default_value` который маскирует removed parameter. Defensive try/except для runtime exception ≠ legacy-compat fallback.
8. **Это что-то что не влезает?** — **СТОП**. Или поверх 1-4 (тогда reformulate), или новое правило (редкий случай — серьёзно думать прежде чем добавлять).

Если через 3+ месяца появляется реальная фича которая **честно не укладывается** — расширяем осознанно: документируем почему не влезло, обсуждаем что добавить (новое правило? изменить существующее?), не делаем bespoke escape hatch «на этот раз». Полу-абстракция хуже consistent bespoke — даёт иллюзию структуры без её гарантий.

---

## Главное

Новая фича = декларация, не подсистема. Каркас один. Если правила соблюдаются — barrier на add/try/remove низкий, цикл итераций быстрый. Если нет — через год снова TODO на 80 пунктов.

---

**Навигация:** [Индекс](README.md) · [nand-architecture](nand-architecture.md) · [resonance-model](resonance-model.md)
