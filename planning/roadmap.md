# Roadmap

> 🗺 **Где что:**
> - **Эта страница** — единый живой план: что в работе, что впереди, что отложено.
> - [docs/](../docs/) — как код работает (по подсистемам).
> - [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 правил архитектуры + фильтр для новых фич.
> - [docs/foundation.md](../docs/foundation.md) — почему проект существует.
> - [docs/positioning.md](../docs/positioning.md) — AHI vs AGI, что это за класс инструмента.
> - [docs/rgk-spec.md](../docs/rgk-spec.md) — физическая модель + 10 testable claims.
> - [docs/workspace.md](../docs/workspace.md) — рабочая память (STM) между divergent generation и graph (LTM). 3-фазный sleep cycle + composite quality(N) + lazy LTM recall queue.
> - [docs/continuous-substrate.md](../docs/continuous-substrate.md) — concept + per-slice rubric + live deferred items (acceptable Rule 8/9 exceptions). Все 17 slices ✅ closed (substrate 0a-0h + decision-layer 1-9); 0g+ единственный deferred (active candidate).
> - [docs/power.md](../docs/power.md) — концепты Power (V/U/P/interest/chem_state/contours) + connection с substrate.
> - [docs/loop-engine.md](../docs/loop-engine.md) — реализация loop engine (5 петель + Dispatcher policy + Power vector cost). Slice 5 closed.
> - [docs/three-levels.md](../docs/three-levels.md) — mental model goal / task / activity + linkage rules + deferred gaps.
> - [breathing-mode.md](breathing-mode.md) — Tier 2 design spec.
> - [card-branching-design.md](card-branching-design.md) — Open arch #5 implementation план: card как primitive ветвления графа (~6-7ч pilot).
> - [../docs/resonance-prompt-preset.md](../docs/resonance-prompt-preset.md) — chat UI 🔵/🔴 preset (✅ done 2026-04-30).

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)` — единственная метрика** ценности любого пункта. Если пункт не снижает рассинхрон — низкий приоритет, даже если архитектурно красиво.

**Измерение:** `sync_error_ema_slow` пишется раз в час в [`data/prime_directive.jsonl`](../src/storage/prime_directive.py). Endpoint `GET /assist/prime-directive?window_days=30&daily=1` даёт aggregate + trend verdict.

### Принцип: параметр с теоретической основой не выходит на переговоры

Если механика выводится из физической / биологической / математической модели (Friston, VAD, ВНС, SDT, нейрохимия, РГК) — она **остаётся** и только калибруется на данных. Gate-решения («оставлять или убирать?») — исключительно для ad-hoc механик. Константы вроде `BALANCE_CORRIDOR=[0.3, 1.5]` крутятся молча по мере данных, в roadmap не попадают.

---

## Active candidates

- **Task progress live tracking** (~2-3ч) — `tasks.update_progress` обновляется через taskplayer heartbeat (каждые 5 мин если task active). UI: optional self-report slider; auto: linear estimate от `T_norm_min`. Drift `actual_progress / expected_progress` пишется в task event log; if drift < 0.8 → workspace metadata escalation alert «может перенести?».
- **Future-scheduled tasks** (~3-6ч) — расширение `scheduled_for: "YYYY-MM-DD"`: добавить `start_after: ts` (lazy не-pickup до даты) + **conditional triggers** `trigger: {kind: "weekend" | "guests_arrive" | "category_done:cat" | ...}`. Briefing/dispatcher проверяет condition при tick; если match → перевод scheduled. *Мнение:* дата — простая +1ч; conditional triggers требуют event resolver (тип triggers нужен registry + matcher). Лучше делать в две фазы: сначала date-based, потом conditional после реального use.
- **Insight viewer (⭐ list)** (~2-3ч) — UI tab для bookmarks. GET `/assist/bookmarks?limit=50` отдаёт graph nodes с `action_kind="insight_bookmark"` desc + context (zone/mode/regime/state). 5-й tab в Outcome panel: timeline list, chip-row context, click → ноду в графе.
- **Adaptive RMSSD baseline** (~1-2ч) — `hrv_to_baddle_state` сейчас hardcoded thresholds (Shaffer & Ginsberg median). По Rule 9 baseline должен быть personal: `stress = 1 − (rmssd / personal_p95)` где p95 derived from `personal["hyst"]` posterior.

## 🌊 Активные волны

### W10 — Optional: UserState shim deletion (2-4ч, low priority)

UserState shim 451 LOC — backward-compat для 132 test refs. Production не использует. Если sweep:

- Все `tests/test_capacity.py`, `test_metric_identity.py`, `test_rgk_properties.py`, `test_rgk_consolidation.py` переписать на `РГК()` + helper-фабрику для `set_capacity(rgk, zone, reasons)` etc.
- Удалить class UserState + module-level `get_user_state/set_user_state`
- `compute_sync_error/regime` остаются module-level (принимают rgk)
- Final user_state.py: ~150 LOC (только helpers + sync constants)

**Не приоритет:** identity preserved через test (как mocking surface). Делать только если shim начнёт мешать.

---

### W17 — Frontend file structure split (3-4ч, medium risk)

**Аналог W18 для frontend.** Сейчас `static/js/assistant.js` — 5445 LOC: чат + рендер карточек + neurochem panel + outcome dashboard + alerts polling + activity tracker + plan + tasks + 3 modals + HRV + header + step-actions + cmd menu + bookmark. Один файл нечитаемый, onboarding нового разработчика заблокирован, touching одной области риcкует другую.

**Чат-flow при этом «тупой»:** backend `/assist` → structured response → JS просто рендерит. Bloat — не от логики чата, а от того что **весь UI главной страницы** живёт в одном файле. Имя `assistant.js` устарело: фактически это `index.js` для всего `templates/index.html` (795 LOC HTML с 7+ панелями/модалями/табами).

**Целевая структура** (~12 файлов вместо 1):

```
static/js/
├── assistant.js          — bootstrap + assistInit (~150 LOC)
├── chat-display.js       — persistence + restore + render msg/card (~280)
├── cards.js              — assistRenderCard (10+ типов) + step actions (~750)
├── neurochem-panel.js    — radar + balance + chips popovers + polling (~500)
├── outcome-dashboard.js  — 5 tabs analytics (~400)
├── alerts.js             — polling + push handling (~300)
├── activity.js           — tracker + timeline + history + edit popup (~700)
├── plan.js               — events + recurring view (~250)
├── tasks.js              — backlog UI (W12 part А) (~250)
├── modals.js             — profile + goals + weekly review (~450)
├── hrv.js                — controls + sim + chart (~250)
├── header.js             — refresh + status + LM badge + mode menu + aperture (~400)
├── chat-commands.js      — / cmd menu + ⭐ bookmark + 📡 presets (~190)
├── sub-tabs.js           — bottom nav (~70)
└── chat.js               — Lab page chat (existing, отдельный — не трогаем)
```

**Не блокирует** другие waves. Параллельно с W15.

**Risk: medium** — global window functions вызываются из inline `onclick=""` handlers в HTML. Два варианта миграции:

- **Phase 1 — extract без breaking** (рекомендуется). Каждый модуль экспортирует свои функции в `window.fn` (или через `<script type="module">` + global re-export). HTML inline handlers продолжают работать. Net diff — только organizational.
- **Phase 2 — gradual migration to addEventListener** (отдельная сессия, не блокер). Заменить inline `onclick="fn()"` на `data-action="fn"` + delegated handler в каждом модуле. Это требует touching templates/index.html (795 LOC).

Для W17 minimum scope = Phase 1. Phase 2 — tier 2 polishing когда appetite.

**Validation:** браузер preview smoke (как W14.6 test) — открыть страницу, кликнуть каждый интерактивный элемент. console errors = 0. Затем pytest (бэкенд не трогается).

**Side benefit:** имя `assistant.js` после split становится bootstrap (~150 LOC) — соответствует роли (как `src/io/routes/__init__.py` после W14.6 split → `assistant_bp` blueprint registration).

---

## ⚡ Cheap (validation / self-research)

- [ ] **Insight viewer (⭐ list)** — UI для просмотра сохранённых bookmarks. Без него фича — write-only: сохраняем но не возвращаемся. Spec: GET `/assist/bookmarks?limit=50` отдаёт ноды с `action_kind="insight_bookmark"` (фильтр на graph nodes по этому полю) отсортированные `created_at` desc + `context` (capacity_zone/mode/balance/regime/named_state) + `session_indices` extras. UI — 5-й tab «⭐ Insights» в Outcome panel: timeline list, каждый item = textarea-style card с text + chip-row (`zone · mode · regime · state`) + дата. Опц.: filter по zone/mode, text-search, click → переход к ноде в графе. **~2-3ч.**

---

## 🌊 Tier 2 — фичи (большие, по очереди когда appetite)

> Resonance transfer protocol реализован (см. [docs/synchronization.md](../docs/synchronization.md)). Резонансные фичи новые приходят сюда.

### Резонансные

- [ ] **Дыхательный режим** — Baddle предлагает 5→5 / 4-4-4-4 / 4-7-8 при рассогласовании frequency_regime. Action Memory cycle закрывает обучение по outcome. Bonus: User GABA boost feeder через breathing detection. Spec — [breathing-mode.md](breathing-mode.md). **~5ч**.
- [ ] **Snapshot-якорь узора при перерыве** — когда юзер прерывает работу (close session, switch context, idle >10мин), фиксировать текущую геометрию конуса + frequency_regime + active session_indices в `data/anchor_snapshots.jsonl`. При возврате — restore-предложение «продолжить узор» с этими параметрами. Идея: вход в поток после перерыва стоит 15-40 мин восстановления — anchor может сократить. A/B измеримо. **~3ч** (backend + UI prompt). Из chat-export 2026-04-22..24.
- [ ] **Cone-viz controls (рычаги конуса как инструмент)** — текущий `baddle-cone-svg` показывает форму как индикатор. Сделать его **управляемым**: ширина (aperture slider), длина (horizon slider), направление (mode dropdown). Юзер видит и управляет геометрией внимания напрямую. Зависит от aperture фичи (cheap). **~2ч** UI после aperture. Из chat-export.

### Memory / RAG

- [ ] **RAG в `execute_deep` и `_fastpath_chat`** — similar past nodes/outcomes через `distinct()` к query, инжект в prompt. Pump/DMN частично делают это, нужно довести до всех путей. **~3-5ч**.
- [ ] **Финальный коллапс — повторы** — сейчас наблюдаются дубли в финальном synthesize (одни идеи перефразированы, не новые). Audit: log raw responses каждого collapse pass, embedding-similarity между frames. Two paths: (a) +1 validation pass с explicit «выкинь повторы и допиши недостающее» — лёгкий fix, всегда дороже на токены; (b) root cause — temperature/diversity_min/seed варьировать между frames через `deep_diversity_min`. *Мнение:* сначала диагностика 30 мин (просто log + посмотреть pattern). Если повторы token-level — temperature/seed. Если semantic-level — нужен embedding-dedup перед commit. **~2-3ч после диагностики**.
- [ ] **META-вопросы — ночная генерация «что ты не заметил»** — два scout-моста обнаруживают общий абстрактный паттерн → вопрос. Зависит от того что scout реально находит мосты. **~2-3ч**.
- [ ] **Beta-prior consumers — подключить CI к решениям** — сейчас `confidence_ci` чистый observable. Behavioral change только когда подключим consumers:
  - **Action Memory tone-scoring через CI overlap** — `score_action_candidates` сейчас выбирает greedy max. С CI: «два кандидата с overlap'ом → пробуем оба пополам, не winner-take-all». Закладывается exploration на маленьких выборках. **~1-2ч.**
  - **Conservative confidence gate** — где сейчас `if confidence > 0.6` (verify threshold) → `if confidence_ci_lower > 0.6` (примет решение только когда CI узкий И mean высокий). Применимо к auto-promote thought→hypothesis, evidence sufficiency check, suggest-when-confident. Trade-off: slower decisions, точнее. **~2ч.**
  - **CI на UI ноды** — в graph viewer / лаб карточке показать `confidence: 0.7 (±0.05)` вместо просто `0.7`. Тултип объясняет «20 evidence, узкий CI» vs «1 evidence, широкий». **~1ч.**

  **Блок:** 1-2 мес use чтобы CI band у ноды успел стать содержательным.

### Sensors

- [ ] **`UserState → sensor stream` migration** — мигрировать `update_from_hrv` на `stream.latest_hrv_aggregate()` + `stream.recent_activity()`. ~15 call-sites. Блокирует реальные адаптеры.
- [ ] **`AppleWatchAdapter`** — через HealthKit export или Shortcuts API. Sparse HR. Confidence 0.8.
- [ ] **HRV-аналитика** — VO2max тест (Cooper / Åstrand / step), HRR (Heart Rate Recovery), «Аварийный режим коробки» детектор (хронический симпатический перегруз).
- [ ] **Event-based HRV compression** — `hrv_events.jsonl` вместо raw RR на диске. Сейчас `data/sensor_readings.jsonl` пишет каждый 10-й RR (≥6h без compression растёт linearly).

   **Принцип:** в RAM держим full RR (rolling 2-5 минут — `manager.rr_buffer` + `SensorStream._buf` уже это делают), на диск пишем **только события**: смены зоны + anomalies + periodic baseline checkpoints. «10 минут возле RR≈700 в healthy_load» → один `zone_window` event, не 600 raw записей.

   **Event типы:**
   - `zone_window` — accumulator: `{start_ts, end_ts, zone, mean_rr, mean_rmssd, mean_coherence, sample_count}`. Открывается на zone enter, закрывается на exit.
   - `transition` — `{ts, from_zone, to_zone, trigger}`. Trigger = «coherence_drop» / «activity_spike» / «recovery» / «sustained_stress».
   - `anomaly_spike` — `{ts, kind, value, baseline_dev}`. Где `kind ∈ {rmssd_crash, coherence_loss, hr_jump}` и `baseline_dev = (current - personal_baseline) / personal_sigma` (читает `personal["hyst"]` per Rule 9, требует **adaptive baseline** item выше).
   - `rest_baseline_update` — periodic checkpoint каждые N минут стабильности: «baseline drift'нул на X».
   - `autonomic_strain` — sustained симпатикa >Tмин (chronic stress signal).

   **Implementation:** `src/sensors/event_compressor.py` (~150 LOC) — состояние `current_zone`, `zone_buffer`, `last_transition_ts`. Hook в `SensorStream.push()` или отдельный consumer на `manager.rr_buffer` snapshots. Disk write только на event emit. `sensor_readings.jsonl` raw RR — отключить.

   **Зависимости:** Adaptive RMSSD baseline (выше) — без personal baseline anomaly_spike thresholds median-person. Можно делать blanket с physical thresholds сначала, переключиться когда baseline ready.

   **Estimate:** ~2-3ч после adaptive baseline.
- [ ] **Adaptive RMSSD baseline** — `hrv_to_baddle_state` сейчас использует hardcoded thresholds (`rmssd/80.0` для stress, `(rmssd-15)/65` для recovery — Shaffer & Ginsberg median-person). По Rule 9 baseline должен быть personal: feed observed RMSSD в `personal["hyst"]` posterior уже происходит через `u_hrv()`, но `hrv_to_baddle_state` посterior НЕ читает — bias'ит классификацию для users с low/high baseline. Fix: stress = `1 - (rmssd / personal_p95)` где `personal_p95` derived from posterior. ~1-2ч.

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
- [ ] **Прогностическая модель expectation vs reality** — не просто конечный DA/5HT/NE, а **дельта между ожиданием и реальностью за день**. Считать в двух плоскостях:
   - **Personal axis:** для user'а — `expected_axis_eod = predict(morning_axis, planned_load, recent_pattern)` vs `actual_axis_eod`. Накопление daily PE → axis posterior (как Friston-loop, но на end-of-day a не per-tick).
   - **Baddle-axis:** Baddle предсказывает «к вечеру user в overload» vs реальность — это **calibration** prediction-quality самой системы.

   Substrate basis уже частично есть: `mean_pe_*` aggregates, `sync_error_wave`, `B4_Calibration` loop. Не реализовано — **explicit daily prediction commitment** (snapshot утром «к вечеру X») + diff на closure дня + posterior weighting следующих predictions.

   *Мнение:* самая глубокая item из всех. Закрывает Friston-loop на дневном уровне, complement к Slice 5b/c (per-action attribution). UI side — yesterday recap может показывать «утром обещал X, вечером Y, разница ↑/↓» — встроится в существующий card. **~5-7ч полный loop** (commitment storage + closure diff + posterior wiring + UI). Можно начать с **observation-only** (just record + show) на ~2-3ч.

   **Блок:** 2-3 нед data чтобы `mean_pe_*` за полные дни накопились.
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

## 🔌 Forgotten-to-wire (backend готов, ждёт UI / consumer)

Routes у которых готовый backend, но UI / consumer не подключён. Outcome Crystal pass 2026-05-01 (см. git log `Pass 2`). Не блокеры — opportunistic, поднимаются когда соответствующая UI / lab feature нужна.

| Wire-up | Backend route | UI sketch | Est |
|---|---|---|---|
| **Pattern viewer** | `/patterns` GET | Outcome dashboard panel или `/lab` tab — list recent patterns с context (weekday RU, category, hint_ru). `patterns.py` module pegins `night_cycle.detect_all()` каждые 24ч; `morning_briefing` уже подтягивает single card, но full history viewer нет | ~1-2ч |
| **Valence chart** | `/assist/history` GET | Outcome dashboard chart — feedback valence timeline (sentiment over week / month) | ~1-2ч |
| **Goal detail page** | `/goals/solved/<ref>` GET | Modal или separate page при click на завершённую goal в `/goals?status=done` | ~1-2ч |
| **Sensor lab page** | `/sensor/readings` + `/sensor/aggregate` GET | `/lab` tab для devices debug — recent readings (kind/source/ts/metrics) + aggregate widget (window-weighted HRV) | ~1-2ч |
| **4-zone activity chart** | `rgk.activity_zone()` (живая) + `/sensor/readings` history | Outcome dashboard timeline: 4 зоны (recovery / stress_rest / healthy_load / overload) распределены по времени дня — bar chart или heatmap. Видишь когда было restorative окно vs overload. Backend готов; UI panel | ~1-2ч |
| **Episodic recall button** | `/graph/self/similar` POST | UI «find similar past states» button на state_node viewer; k=5 default | ~1-2ч |
| **Brainstorm flow** | `/graph/brainstorm-seed` + `/graph/render-node` POST | Pair UI: seed N perturbed nodes (без LLM текста, только embeddings), пользователь кликает unrendered «💭» node → lazy `render-node` через LLM. Embedding-first thinking | ~2-3ч |
| **Action timeline** | `/graph/actions-timeline` GET | Timeline panel в `/lab` или workspace tab — committed actions in chronological order с filter по action_kind | ~1-2ч |
| **HRV setup wizard** | `/hrv/calibrate` POST | Onboarding flow для Polar adapter: detect device, baseline calibration session (5 min), save personal `hrv_base_tod` seed | ~1-2ч |

**Total potential:** ~10-15ч если все 9 wire. Каждый — independent, в любом порядке когда appetite.

**Debug helpers keep without UI** (3 routes — manual triggers для dev/lab workflow):
- `/patterns/run` POST — manual `detect_all()` trigger
- `/graph/consolidate` POST — manual night cycle prune
- `/graph/synthesize` POST — manual workspace synthesize

---

## 🤔 Открытые архитектурные вопросы

> Multi-user replication через resonance transfer — substrate готов, validation pending 2-го юзера. См. [docs/synchronization.md](../docs/synchronization.md).

### #1 Personal capacity — prior, не constant

**Status (2026-05-01):** **частично resolved через Slice 0** — все 8 substrate axes теперь PersonalState posteriors с median-person prior + multi-source proxy aggregator (Rule 9). Posterior sharpens с evidence, behaviour дрейфует к personal automatically. **Не закрыто:** `personal_capacity` per контур (peak observed daily throughput) — пока не tracked отдельно от axis posteriors. Future Slice 0g++ если нужен explicit per-contour throughput limit. Блок: 1 мес data.

### #2 6-я ось — VAD-Dominance уже есть, что после
**Контекст:** 5-axis (DA/5HT/NE/ACh/GABA) реализована Phase D + B0/B4. `UserState.agency` (VAD-Dominance) собирается как aux observable.
**Дилемма:** если данные через 2-3 мес покажут что нужна 6-я ось — тянуть `meaning` / `relatedness` из SDT (Self-Determination Theory) или продолжать на 5-axis. Trade-off: SDT добавляет психометрику без чистого нейрохимического mapping → может разрушить чистоту резонатора. Альтернатива — glutamate (rgk-spec §4) после Polar BLE.
**Блок:** статистика `mean_pe_agency` за 2-3 мес use.

### #3 Память как ключ настройки vs text + embedding
**Проблема:** Нода хранит `{text, embedding, ...}`. По резонансной оптике (диалог 2026-04-24, источник РГК v1.0) память должна быть **протоколом воспроизведения волны**, не копией: мозг хранит параметры `[частота, фаза, угол, энергия]`, не сам узор. Каждое воспроизведение = новая сборка из текущего шума и контекста, поэтому память **меняется** при каждом recall (фазовый сдвиг от текущего frequency_regime). Embedding близок к «ключу настройки», text — к копии объекта. Возможно дублирование избыточно.
**Направление:** хранить только embedding + контекст для restoration; text восстанавливается LLM при retrieval. Фазовый сдвиг при reconstruction — отдельное явление: измерять и предсказывать когда recall будет искажён (текущий frequency_regime ≠ исходному).
**Блок:** 1-2 мес use, статистика по чтению text + работоспособность LLM-reconstruction.

### #4 Lab-scratch — изолированный граф для экспериментов
**Три варианта:** A. Active pointer; B. Cognitive pause; C. Dual runtime (`_graph` для main, `_lab_graph` для scratch).
**Блок:** понять после 1-2 мес daily-use есть ли реальная потребность.

### #5 Card как primitive ветвления графа (Игорь, 2026-04-30 после resonance protocol)

**Implementation план:** [card-branching-design.md](card-branching-design.md) (~6-7ч pilot для deep_research family).


**Триггер:** `analogy_probe` card имеет inline textarea + submit — ответ юзера живёт в самой карточке (см. [src/transfer/analogies.py](../src/transfer/analogies.py)). Если каждая карточка может принять ответ, **от неё естественно идёт ветвь графа**: ответ = новый node с edge к node-карточке.

**Унификация трёх механизмов:** сейчас раздельно, после — один gesture:

1. **Создание мысли** = chat input → execute_mode (сейчас единственный entry)
2. **Выбор темы для углубления** = scroll chat history + повторный ввод (implicit)
3. **Ветвление графа** = автоматически в deep modes (tournament/horizon)

С card-as-branch-point: «ответил в эту карточку» делает все три в один шаг.

**Choice surface переходит из flat (один input) в spatial (feed карточек).** Юзер физически выбирает где продолжить. Каждый «engage card» / «ignore card» = explicit signal в Action Memory + sync_error feedback. Богаче чем «угадал ли тон» — теперь «угадал ли о чём предложить думать».

**Substrate уже готов** (нет новой подсистемы):
- `workspace.add(extras=card)` создаёт action ноду — ✅
- `record_action(parent_id=card_node_id)` для edge — ✅
- `execute_deep(message, prev_session_indices=[card_id])` — ✅
- Per-card endpoint pattern — ✅ (`POST /analogy/answer` reference impl)

**Что нужно investigate:**
- Какие card types branchable, какие — terminal? (deep_research result — branchable; food_pick chip — terminal)
- Semantics: «answer in card» vs «free thought in chat» — где граница? (long-form / RAG / ad-hoc remain в chat input)
- Connection с W17 frontend split: cards.js должен иметь contract `acceptAnswer(card, text|action) → POST /<kind>/answer` для branchable types
- Action Memory: per-card-type engagement scoring

**Связь с Origin question:** существующий resonance transfer protocol даёт active probing для onboarding (см. [docs/synchronization.md](../docs/synchronization.md)). Card-as-branch-point даёт **continuous probing** — каждый ответ/ignore = высокочастотный signal sync_error. Не replacement, а естественное распространение.

**Блок:** 1-2 мес daily-use чтобы понять какие cards юзер реально хочет branch'ить. Может оказаться что 90% case'ов — продолжить через chat input (free associative), а branch-from-card нужен только для probe-style карточек. Тогда не unification а просто escape valve для probe flow.

**Не блокирует** другие waves. Если станет приоритетом — wave-tier (~5-8ч): generalize POST endpoint, добавить контракт в cards.js, миграция 2-3 card types как pilot, observe.

---

## 🔧 Open углы (tech debt)

Single source of truth для известного tech debt и documented отклонений от дизайн-документов. Каждый item имеет explicit статус: «закрыть в wave X» / «осознанно отложен» / «обновить design под реальность».

| #   | Угол                                                                                                                                                                | Где                                            | Plan                                                                                                                                                                                  |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Resonance EN i18n** — все probe questions / briefing axis labels / refine prompts только RU                                              | `src/transfer/analogies.py` `QUESTIONS` + `src/process/briefings.py` `_AXIS_LABELS_RU` + `static/js/assistant.js` probe modal | Для второго юзера русскоговорящего — не блокер. До B2C — добавить EN versions всех strings (~1-2ч если делать целиком). Можно поэтапно по мере появления EN-юзеров |
| 2   | **Resonance refine examples narrow source** — `pull_resonance_examples` читает только `analogies_log.jsonl` (accepted answers). Не включает `user_chat` / accepted feedback / morning briefing engagement | `src/transfer/refine.py` | Расширить source до broader user-style sample: workspace nodes `actor='user'` + accepted feedback context. ~30-60 мин. Block: убедиться что quality > noise |
| 3   | **Resonance embedding sync API call** — `_resonance_score` делает `api_get_embedding` на каждый user submit (~2-3s latency)                                                | `src/transfer/analogies.py` apply_response | Async: показать accepted state immediately, blend chem в background. Или batched через workspace.add. Не блокер пока latency приемлима. ~1-2ч |

---

## 📌 Decisions (explicit choices, не tech debt)

| Item                          | Decision                                                                                                                          | Re-trigger condition                                                                                |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `chat_history.py` trim        | **Не trim** — UI persistence layer complementary с workspace. См. module docstring. | Если истории чата начнут перегружать UI / диск — пересмотр |
| `synthesize_similar` strategy | **Generic text-concat MVP** (W14.5). Per-kind dispatch (`pump.scout` / `consolidation._collapse_cluster_to_node` / `SmartDC`) деферится — `_collapse_cluster_to_node` не реализован, SmartDC не callable primitive. ~3-5ч если делать. | Use observations покажут что concat-synthesis insufficient (low-quality summarized cards в feed)    |
| Scout/bridges commit path     | **Immediate `record_committed`** для scout / dmn_bridge / dmn_deep. Accumulate=True path (cross-processing над bridges) — speculative. | Bridges станут потоком (background scout каждые 5 мин с регулярными hits) → переключить на accumulating |

---

## 🏗 Edge cases

- [ ] **Attention-weighted PE** — 4 PE-канала normalized + max. Можно ввести precision-weights: шумные каналы получают меньший вес. Классический Фристон. Не блокер; если `mean_pe_hrv` через 2 мес окажется заметно шумнее `mean_pe_user` — precision-gating решит.

---

## 🔬 Research notes

Направления для исследования, не immediate impl.

- **openmythos-style** — iterative layered refinement passes; resonance с W14.5 cross-processing. Применимо как фоновый DMN pass?
- **Звуковой интерфейс** — alternative I/O bandwidth. После реальных HRV adapter'ов и B2C pilot.
- **EEG** — альтернативный sensor (брат HRV); прямо измеряет brain oscillations corollary к sync_error_wave. Sensors package (W11 #4).
- **Астроциты как pattern** — split «neurons-слой» (active processing) vs «glia-слой» (background housekeeping). Глия = ночной cycle?
- **Procrastination на тяжёлых задачах** — low DA + high 5HT cost → детект и decompose в малые шаги (counter-wave). ~2-3ч.
- **Evening seed** — 1-2 конкретных шага вечером перед сном, снижает morning friction. Расширение `_check_evening_retro`. ~1-2ч.
- **Ответы в карточках** — pattern из `analogy_probe`. Архитектурная импликация → Open Q #5 (card branching).
- Профессия влияет на предложения
- Переводить DA итп на обычный язык для ллм (отдавать в нейросеть интерпретацию энергии и медиаторов)
- Увлечения итп в онбординге
- Конус говорили не работает и не подключен
- Тесты с ЛЛМ а не на моках
- Коллапсы хранить без промежуточных, если плохо заново (сейчас даже если коллапсировало, продолжает участвовать в синтезе)
- Удалить Демо
- Карточки в едином стиле, никаких прямых аппендов, единый роут
- Описание рем итп где?
- Работает ли до сих пор автосужение и расширение параметров LLM внутренний конус
- Глютамат
- Поехала верстка утренних брифингов
- 2 папки графа
- генерить несколько вариантов до записи через ллм

---

## 💡 Бэклог идей (думать, не делать)

> Не задачи — направления. Оценка P×R = полезность × реалистичность (из 5).
>
> **Метанаблюдение.** Половина идей — вариации «переписать всё через одну абстракцию» (граф = мозг). Это то же искушение что NAND-эксперимент 2026-04-24 (null-result). Unified abstractions приятны для архитектора, но часто проигрывают гибриду.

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

   **Reframe (Игорь, 2026-05-02):** не binary diagnosis, а **граничное состояние параметров которые есть у всех**. Substrate уже даёт 5-axis posterior (DA/5HT/NE/ACh/GABA + balance + agency + burnout). Подход:
   - Построить **матрицу параметров** — координата user'а в 8D пространстве posterior means.
   - **Syndrome anchors** — типичные signatures (СДВГ ≈ high NE + low DA + low GABA — hyperarousal × low reward × disinhibition; аутизм ≈ high ACh + low GABA — sensory × overstimulation; депрессия ≈ low DA + high 5HT × prolonged).
   - **Distance map** — расстояние user posterior vs anchor + direction shift (какие axes pull в anchor side).
   - UI: радар или 8D-projection с подсветкой «у тебя сдвиг по NE+ACh, ближе к hyperarousal cluster». **Observation tool, не diagnosis.**

   Важно: anchors — research-grade priors, не clinical. Текст всегда «у тебя сдвиг по таким-то параметрам», never «у тебя X». Ethical guardrail required.

   *Мнение:* substrate ready, anchors можно набросать за 1ч из литературы. UI ~2-3ч. Прототип viewable за 4-5ч; ethical guardrails (texts, disclaimers, opt-in for syndrome view) — отдельный effort. Block: 6+ мес data + правовая консультация для B2C release.
