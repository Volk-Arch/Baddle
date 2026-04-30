# TODO

> 🗺 **Где что:**
> - **Эта страница** — что **остаётся сделать**.
> - [docs/](../docs/) — как код работает (по подсистемам).
> - [docs/architecture-rules.md](../docs/architecture-rules.md) — 7 правил архитектуры + фильтр для новых фич.
> - [docs/resonance-model.md](../docs/resonance-model.md) — резонансная оптика, 5 аксиом.
> - [cleanup-plan.md](cleanup-plan.md) — следующий раунд polish (routes audit, docs sync, rgk-spec gaps, file consolidation).
> - [../docs/workspace.md](../docs/workspace.md) + [workspace-design.md](workspace-design.md) — **W14** ✅ done 2026-04-30: рабочая память (STM) между divergent generation и graph (LTM). Scope над графом + cross-кандидатная обработка + 3-фазный sleep cycle (W14.8 integration / W14.10 cross-batch / W14.11 homeostasis).
> - [../docs/power.md](../docs/power.md) + [power-implementation.md](power-implementation.md) — **W15**: единая метрика сложности/нагрузки. Унифицирует estimated_complexity, cognitive_load, urgency, dispatcher.budget через `Power = U × V × P × interest × chem_modulator` (Фристон / Мощность из физики).
> - [breathing-mode.md](breathing-mode.md), [resonance-prompt-preset.md](resonance-prompt-preset.md) — Tier 2 design specs.

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)` — единственная метрика** ценности любого пункта. Если пункт не снижает рассинхрон — низкий приоритет, даже если архитектурно красиво.

**Измерение:** `sync_error_ema_slow` пишется раз в час в [`data/prime_directive.jsonl`](../src/prime_directive.py). Endpoint `GET /assist/prime-directive?window_days=30&daily=1` даёт aggregate + trend verdict.

### Принцип: параметр с теоретической основой не выходит на переговоры

Если механика выводится из физической / биологической / математической модели (Friston, VAD, ВНС, SDT, нейрохимия, РГК) — она **остаётся** и только калибруется на данных. Gate-решения («оставлять или убирать?») — исключительно для ad-hoc механик. Константы вроде `BALANCE_CORRIDOR=[0.3, 1.5]` крутятся молча по мере данных, в TODO не попадают.

---

## 🚦 Calibration (ждём 2 нед данных)

| Что | Источник данных | Что смотреть | Действие когда соберём |
|---|---|---|---|
| Phase B urgency формулы | `data/throttle_drops.jsonl` | доля `reason="budget"` дропов с `urgency≥0.7`; распределение urgency по детекторам | крутка `compute_urgency` в `src/process/detectors.py` (~1ч) |
| Phase C cognitive_load | `day_summary` в `user_state.json` | соответствие `cognitive_load_today` реальному ощущению; распределение по cap'ам | крутка коэффициентов `0.20/0.30/0.30/0.25/0.25`; `CAPACITY_*` thresholds (~1ч) |
| Phase D balance corridor | `prime_directive.jsonl` aggregate | distribution `balance()` user/system; 95%+ ли в `[0.3, 1.5]` | если 95% в [0.4, 0.7] → формула плоская, нужны жёстче feeders (~1-2ч) |
| Phase D ACh/GABA caps | то же | реальный effect cap'ов (10 нод/час, freeze.active boolean) | крутка cap'ов; решение про подключение отложенных feeders |

Корректировка: ~1-2ч на крутку. Не задача для отдельной сессии до накопления данных.

---

## ⚡ Cheap (validation / self-research)

- [x] ~~**Outcome tracking dashboard**~~ ✅ done 2026-04-26. `📊 Outcome` кнопка в Состоянии открывает panel с sync_error EMA daily chart (slow + fast) + 3 distribution bars (capacity_zone / frequency_regime / mode R/C) + trend verdict (improving/stable/worsening). Источник — `data/prime_directive.jsonl` (расширен полями balance_user/balance_system/capacity_zone/frequency_regime/mode). Заменил Sparkline + Sync-график (оба читали state_graph, который heartbeat без chem snapshot — графики были пустые).
- [x] ~~**Insight bookmark**~~ ✅ done 2026-04-26. ⭐ кнопка между `/` и `→` в чат-вводе → modal с textarea + auto-context snapshot (capacity_zone/mode/balance/frequency_regime/named_state). POST `/assist/bookmark` создаёт action-ноду через `workspace.record_committed(actor="user", action_kind="insight_bookmark", context=ctx, extras={session_indices})` (W13 #4 alignment 2026-04-30). Бесплатно для long-term self-research через год.
- [ ] **Insight viewer (⭐ list)** — UI для просмотра сохранённых bookmarks. Без него фича — write-only: сохраняем но не возвращаемся. Spec: GET `/assist/bookmarks?limit=50` отдаёт ноды с `action_kind="insight_bookmark"` (фильтр на graph nodes по этому полю) отсортированные `created_at` desc + `context` (capacity_zone/mode/balance/regime/named_state) + `session_indices` extras. UI — 5-й tab «⭐ Insights» в Outcome panel: timeline list, каждый item = textarea-style card с text + chip-row (`zone · mode · regime · state`) + дата. Опц.: filter по zone/mode, text-search, click → переход к ноде в графе. **~2-3ч.**

---

## 🌊 Tier 2 — фичи (большие, по очереди когда appetite)

### Резонансные

- [ ] **Resonance transfer (W16)** — direction для главного вопроса проекта (как нейросеть быстро попадает в узор нового юзера). ~~`sync_error_wave` per axis~~ ✅ 2026-04-28 (W16.1a + W16.1b — amplitude + phase). **W16.2 — analogy injection layer** (sync deficit detector → probe в чате, не Settings). Empty state probe ⭐ critical first contact (без goals — нечем sync'аться). Like/Dislike segmentation на 👎. **W14 ✅ done 2026-04-30 → разблокирован.** Spec — [cleanup-plan W16.2](cleanup-plan.md). **~3-3.5ч**. W16.3 few-shot bias / W16.4 adiabatic / W16.5 outbound LLM reformulation — отдельные sub-waves. **Validation:** Testable claim 8 в rgk-spec — A/B test, differential ≥3x подтверждает.
- [ ] **Дыхательный режим** — Baddle предлагает 5→5 / 4-4-4-4 / 4-7-8 при рассогласовании frequency_regime. Action Memory cycle закрывает обучение по outcome. Bonus: User GABA boost feeder через breathing detection. Spec — [breathing-mode.md](breathing-mode.md). **~5ч**.
- [ ] **Резонансный промпт-preset** — Chat UI dropdown 🔵/🔴/⚪ + шаблон `[Контекст волны] [Состояние] [Запрос] [Параметры]`. Опционально auto-detect через `frequency_regime`. Spec — [resonance-prompt-preset.md](resonance-prompt-preset.md). **~1-2ч**.
- [ ] **Snapshot-якорь узора при перерыве** — когда юзер прерывает работу (close session, switch context, idle >10мин), фиксировать текущую геометрию конуса + frequency_regime + active session_indices в `data/anchor_snapshots.jsonl`. При возврате — restore-предложение «продолжить узор» с этими параметрами. Идея: вход в поток после перерыва стоит 15-40 мин восстановления — anchor может сократить. A/B измеримо. **~3ч** (backend + UI prompt). Из chat-export 2026-04-22..24.
- [ ] **Cone-viz controls (рычаги конуса как инструмент)** — текущий `baddle-cone-svg` показывает форму как индикатор. Сделать его **управляемым**: ширина (aperture slider), длина (horizon slider), направление (mode dropdown). Юзер видит и управляет геометрией внимания напрямую. Зависит от aperture фичи (cheap). **~2ч** UI после aperture. Из chat-export.

### Memory / RAG

- [ ] **RAG в `execute_deep` и `_fastpath_chat`** — similar past nodes/outcomes через `distinct()` к query, инжект в prompt. Pump/DMN частично делают это, нужно довести до всех путей. **~3-5ч**.
- [ ] **META-вопросы — ночная генерация «что ты не заметил»** — два scout-моста обнаруживают общий абстрактный паттерн → вопрос. Зависит от того что scout реально находит мосты. **~2-3ч**.
- [x] ~~**Beta-prior на confidence**~~ ✅ done 2026-04-26. Sidecar Beta-prior на nodes: `alpha/beta` + cached `confidence_total` + `confidence_ci` рядом с scalar `confidence` (last остался authoritative из `_bayesian_update_distinct` + RPE feedback). `_bump_evidence(node, supports, strength)` обновляет alpha/beta параллельно в evidence path. UI: 5-й tab «📐 Calib» в Outcome dashboard — 95% CI band вокруг `sync_error_ema_slow` daily + verdict («CI узкий — калибровка установилась» / средний / широкий). 7 property tests. Через 2 мес use покажет сужение CI = реальная calibration.
- [ ] **Beta-prior consumers — подключить CI к решениям** — сейчас `confidence_ci` чистый observable. Behavioral change только когда поmkdir consumers:
  - **Action Memory tone-scoring через CI overlap** — `score_action_candidates` сейчас выбирает greedy max. С CI: «два кандидата с overlap'ом → пробуем оба пополам, не winner-take-all». Закладывается exploration на маленьких выборках. **~1-2ч.**
  - **Conservative confidence gate** — где сейчас `if confidence > 0.6` (verify threshold) → `if confidence_ci_lower > 0.6` (примет решение только когда CI узкий И mean высокий). Применимо к auto-promote thought→hypothesis, evidence sufficiency check, suggest-when-confident. Trade-off: slower decisions, точнее. **~2ч.**
  - **CI на UI ноды** — в graph viewer / лаб карточке показать `confidence: 0.7 (±0.05)` вместо просто `0.7`. Тултип объясняет «20 evidence, узкий CI» vs «1 evidence, широкий». **~1ч.**

  **Блок:** 1-2 мес use чтобы CI band у ноды успел стать содержательным.

### Sensors

- [ ] **`PolarH10Adapter`** — `bleak` + `bleakheart` async BLE loop. Push `rr_ms` + accelerometer. Каждые 15с агрегат. **~2-3ч**.
- [ ] **`UserState → sensor stream` migration** — мигрировать `update_from_hrv` на `stream.latest_hrv_aggregate()` + `stream.recent_activity()`. ~15 call-sites. Блокирует реальные адаптеры.
- [ ] **`AppleWatchAdapter`** — через HealthKit export или Shortcuts API. Sparse HR. Confidence 0.8.
- [ ] **HRV-аналитика** — VO2max тест (Cooper / Åstrand / step), HRR (Heart Rate Recovery), «Аварийный режим коробки» детектор (хронический симпатический перегруз).
- [ ] **Event-based HRV compression** — `hrv_events.jsonl` вместо raw RR. События: `rest_baseline_update`, `activity_start/peak/recovery`, `coherence_shift`, `anomaly_spike`, `autonomic_strain`.

### UX / еда / план

- [ ] **Constraint expansion через LLM** — юзер добавил `"лактоза"` → LLM генерит синонимы → сохранить в `profile.categories[cat].constraints_expanded`. **~1-2ч**.
- [ ] **Auto-parse constraints из message** — «не ем / аллергия / без X» в чате → LLM-parse → draft-card. **~2ч**.
- [ ] **`plan.create_from_text`** — «встречу в среду 11:00» → plan-object через LLM. **~2ч**.
- [ ] **Предложение еды без tool-use** — реактивное и проактивное (pattern-detector видит «пропускаешь завтрак по четвергам → energy crash»). **~3ч**.
- [ ] **Specialized card-рендеры для `fan` / `rhythm`** — сейчас оба падают в `deep_research` card. **~3ч**.
- [ ] **Один чат** — убрать legacy entry, оставить единый chat UI. Дублирующая навигация копит cognitive overhead. **~2ч**.

### Эмоциональная модель

- [ ] **Модель Рассела (Valence × Arousal, 2D)** — UI-карта эмоционального состояния поверх существующих `valence` (LLM sentiment EMA) + `norepinephrine` (arousal proxy). Morning briefing раздел с координатой + траекторией за день. Надстройка без новых данных. **~3-4ч**.

### Action Memory расширения

- [ ] **Расширение `score_action_candidates`** на детекторы помимо `detect_sync_seeking` — кандидаты: suggestion-tone, morning-briefing section prioritization, recurring-lag reminder timing.
- [ ] **Dialog pivot detection** в surprise detector — embedding distance между последовательными user-сообщениями. Третий канал OR рядом с HRV+text markers. **~2ч**.

### Capacity полишинг (после Phase C)

- [ ] **`detect_evening_retro` расширить** по 6 observable + progress дня.
- [ ] **`detect_morning_briefing`** добавить causal explanation зоны (какой контур провисает + почему).
- [ ] **`/assist/simulate-day`** переписать на прогноз capacity-зон.

### Desktop / OS

- [ ] **Desktop notifications** — alerts работают только пока вкладка открыта. MVP: `pystray` + `plyer`. **~2-3ч**.

---

## 🛠 Tool-use (отдельная сессия)

- [ ] Слой действий (calendar / weather / web.search / file / rag / permission model) — отдельная сессия когда появится необходимость.

---

## 🤔 Открытые архитектурные вопросы

### #1 Personal capacity — prior, не constant
**Проблема:** capacity thresholds хардкод. Один юзер — физик 14ч/день, другой — бабушка; система обрабатывает одинаково.
**Направление:** Bayesian online EMA на `daily_spent + stop_events + nightly_hrv_rmssd` → per-user `{daily_max, daily_max_by_hour[weekday]}`.
**Критерий:** A/B 2 недели static vs estimated. Принимаем если avg `sync_error` падает >15%.
**Где:** новый `src/capacity_estimator.py`.
**Блок:** минимум 1 мес реальных данных.

### #2 6-я ось — VAD-Dominance уже есть, что после
**Контекст:** 5-axis (DA/5HT/NE/ACh/GABA) реализована Phase D + B0/B4. `UserState.agency` (VAD-Dominance) собирается как aux observable.
**Дилемма:** если данные через 2-3 мес покажут что нужна 6-я ось — тянуть `meaning` / `relatedness` из SDT (Self-Determination Theory) или продолжать на 5-axis. Trade-off: SDT добавляет психометрику без чистого нейрохимического mapping → может разрушить чистоту резонатора.
**Блок:** статистика `mean_pe_agency` за 2-3 мес use.

### #3 Память как ключ настройки vs text + embedding
**Проблема:** Нода хранит `{text, embedding, ...}`. По резонансной оптике (диалог 2026-04-24, источник РГК v1.0) память должна быть **протоколом воспроизведения волны**, не копией: мозг хранит параметры `[частота, фаза, угол, энергия]`, не сам узор. Каждое воспроизведение = новая сборка из текущего шума и контекста, поэтому память **меняется** при каждом recall (фазовый сдвиг от текущего frequency_regime). Embedding близок к «ключу настройки», text — к копии объекта. Возможно дублирование избыточно.
**Направление:** хранить только embedding + контекст для restoration; text восстанавливается LLM при retrieval. Фазовый сдвиг при reconstruction — отдельное явление: измерять и предсказывать когда recall будет искажён (текущий frequency_regime ≠ исходному).
**Блок:** 1-2 мес use, статистика по чтению text + работоспособность LLM-reconstruction.

### #4 Lab-scratch — изолированный граф для экспериментов
**Три варианта:** A. Active pointer; B. Cognitive pause; C. Dual runtime (`_graph` для main, `_lab_graph` для scratch).
**Блок:** понять после 1-2 мес daily-use есть ли реальная потребность.

### #5 Multi-user replication через resonance transfer
**Контекст:** [docs/foundation.md § Origin question](../docs/foundation.md#origin-question--главный-вопрос-проекта). Single-user proof работает (автор, 1.5 мес). Replication для нового юзера — direction найдено через resonance transfer ([docs/synchronization.md](../docs/synchronization.md)).
**Дилемма:** реализация (W16 в Tier 2) проверит экспериментально. Если works (sync convergence у второго юзера за 1-2 нед через analogies) — модель universal. Если нет — переосмысление (что есть universal vs personal в РГК-axes? Возможно нужны pre-trained baseline'ы из corpus).
**Блок:** W14 (workspace) + W15 (Power) реализованы → второй юзер готов попробовать. Это **первое реальное трение проекта** — точка проверки extensibility модели.

---

## 🏗 Edge cases

- [ ] **Attention-weighted PE** — 4 PE-канала normalized + max. Можно ввести precision-weights: шумные каналы получают меньший вес. Классический Фристон. Не блокер; если `mean_pe_hrv` через 2 мес окажется заметно шумнее `mean_pe_user` — precision-gating решит.

---

## 🔬 Research notes (queue.txt 2026-04-27/28)

Из заметок Игоря — направления для исследования, не immediate impl.

- **openmythos-style архитектура** — данные снова и снова прогоняются по слоям (iterative refinement через layered passes). Resonance с W14.5 cross-обработка между similar workspace candidates. Investigate: применимо ли как фоновый pass в DMN cycle?
- **Звуковой интерфейс без текста** — alternative I/O channel. Resonance с резонансной оптикой проекта (другая bandwidth для коммуникации). После реальных HRV adapter'ов и B2C pilot.
- **EEG интеграция** — альтернативный sensor (брат HRV, но для мозга). Подходит к sensors package (W11 #4). Прямо измеряет brain oscillations что в РГК — 5-axis chem (corollary к W16 sync_error_wave).
- **Астроциты как архитектурный pattern** — non-neuronal слой который modulate synapses + housekeeping ночью (глимфатическая clean-up). Resonance с W14.11 synaptic homeostasis. **Возможный architectural insight:** разделить «neurons-слой» (active processing) и «glia-слой» (background cleanup). У нас сейчас всё в одном workspace. Глия = ночной cycle? Investigate.
- **Procrastination на тяжёлых задачах** (низкий DA expected, высокий 5HT cost) — мозг скатывается в простые решения. Detect через РГК-state (low DA + high freeze.imbalance + open heavy goal): предлагать decompose в малые шаги. Counter-wave principle (не давить, разбивать). ~2-3ч когда W15 готов.
- **Evening seed для завтра** — 1-2 конкретных следующих шага вечером перед сном. Снижает morning friction. Расширение `_check_evening_retro`. ~1-2ч.

---

## 💡 Бэклог идей (думать, не делать)

> Не задачи — направления. Оценка P×R = полезность × реалистичность (из 5).
>
> **Метанаблюдение.** Половина идей — вариации «переписать всё через одну абстракцию» (граф = мозг). Это то же искушение что NAND-эксперимент 2026-04-24 (null-result). Unified abstractions приятны для архитектора, но часто проигрывают гибриду.
>
> **Блокер для большей части бэклога:** 1-2 мес реальных данных через прайм-директиву.

### Пакет «Всё через граф»

- **#3 Зачем циклы если всё в графе?** (P5/R3) DMN блуждает по нодам, находит паттерны. *Мнение:* **не делать** — замена предсказуемой системы на stochastic.
- **#5 Recurring = циклический goal-узел** (P4/R3). Только после доказательства #3.
- **#6 Цели дня = 3 узла графа** (P4/R2). *Мнение:* **не делать полную замену** — goals имеют transactional семантику.
- **#7 Узел выполнения** (P3/R4). *Мнение:* **да, быстрый win.** Action Memory делает 80%, остаётся форма + endpoint.
- **#13 Constraints/preferences как узлы графа** (P4/R2). *Мнение:* **не делать** — `profile.json` editable руками, git-backup, viewable.
- **#15 История чата влияет на reasoning** (P4/R3). *Мнение:* **делать** — это Tier 2 RAG в execute_deep.

### Пакет «Эмоциональная модель»

- **#14 Emergent emotions из 2D** (P3/R2). *Мнение:* **не делать.** Дискретизация навязчива, риск psychological harm.

### Пакет «Задачный слой»

- [x] ~~Расширение taskplayer'а~~ ✅ done 2026-04-30 (W12 part А) — `data/tasks.jsonl`, оценка сложности при создании, auto-scheduling через capacity-зону + auto-link manual activity, opt-in auto-create, stop-modal, evening retro estimate prompt. Spec — [docs/task-tracker-design.md](../docs/task-tracker-design.md). Calibration phase 3 — [planning/calibration-design.md](calibration-design.md).

- [ ] **Generic suggestion pipeline + goal→tasks auto-suggest** (~4-5ч) — единый механизм «Baddle предлагает, юзер accept/dismiss/postpone, не повторяемся». Использовать для:
   - **Goal → small tasks** (главное): goal висит open X дней без progress → детектор кидает «декомпозиция: сделать N маленьких tasks?». Iterative — track `suggested_task_ids` per goal, не повторяем accepted/dismissed.
   - **Food suggestions** (existing): mit'грация `food_suggest` action из briefings → unified pipeline.
   - **Observation suggestions** (existing W14.5): pattern-detect → suggestion → `dismissed_topics` blacklist → не повторяем.
   - **Recurring lag reminders**: same pattern.

   **Storage:** `data/suggestions.jsonl` append-only. Events: `propose / accept / dismiss / postpone / expire`. Replay даёт `{suggestion_id: state}` + per-source dedup (`source_kind`+`source_id` → последний propose).

   **Detector:** `detect_goal_decomposition_needed(ctx)` — для каждого open goal: если age > 7 days AND lags AND нет recently dismissed/proposed для этого goal → emit Signal с `kind="goal_task_proposal"` + content `{goal_id, candidate_tasks: [3 LLM-generated subtasks]}`.

   **UX:** carousel в morning briefing «По цели X — попробовать?» + 3 chips: 🟢 add to backlog / ⏭ позже / ✕ dismissed. Click "add" → tasks.add_task(parent_goal_id=X) для каждой.

   **Анти-спам:** ≤1 proposal per goal per week. Auto-expire через 3 дня без response. Suggestion archive в `data/suggestions.archive.jsonl` для post-hoc analytics («какие предложения юзер чаще принимает»).

   **Relation с W14.5 cross-processing:** existing observation_suggestion идёт через workspace.add(accumulate=True) → `synthesize_similar` если ≥3 похожих. Goal-task proposals — opt-in alternative path: scope='workspace', accumulate=False, immediate broadcast в briefing card.

   **Зависимости:** W14 (workspace) ✅ + W12 part А (tasks) ✅. Можно стартовать сейчас.

   **Migration plan для существующих:** `food_suggest` пока остаётся рядом для backward-compat, после A/B через 2-3 нед — переключить.

### Пакет «UX/работа графа»

- **#4 Пересмотр 14 режимов** (P3/R4). *Мнение:* **да, но через месяц use-counts.** Удалить неиспользуемые = −300 LOC в `modes.py`.
- **#8 Визуализация кластеров по типу в Lab** (P2/R4). *Мнение:* **по возможности** — d3/force-layout уже есть.

### Долгосрочно

- **#1 Определение СДВГ и прочих паттернов** (P?/R1). Без корпуса + ethical layer — false positives могут навредить. 6+ мес реальных данных.
