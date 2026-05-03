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
> - [docs/three-levels.md](../docs/three-levels.md) — mental model goal / task / activity + linkage rules + deferred gaps + 4F stress responses.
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

## 🔥 Active candidates

Items приоритетные на ближайшие сессии. ~2-4ч каждый, чёткий scope.

- **User cone visualization (каскад зеркал)** (~2-3ч) — закрывает главный визуальный gap концепции. Сейчас `cone_live.js` рендерит **только** Baddle cone (`horizon.precision/state/thinking` из `rgk.system.*`). User cone отсутствует — хотя substrate для него уже есть (`rgk.user.aperture/balance/named_state`).

   **По концепции** ([docs/foundation.md](../docs/foundation.md), каскад зеркал) должны быть два cone side-by-side:
   - **User cone** — как юзер мыслит: aperture (NE) → ширина, balance/named_state → состояние, frequency_regime → длина horizon (long_wave → длинный), valence trend → orientation.
   - **Baddle cone** — что система думает в ответ (existing).
   - **Resonance overlap** — sync_error magnitude визуально как перекрытие/разнесение конусов.

   **Implementation:**
   - Backend: расширить `/assist/state` user-side cone fields:
     - `user_precision` derived (proxy: `1 - clamp(rgk.user.surprise, 0, 1)` или через `rgk.user.hyst.value` 5HT-стабильность)
     - `user_aperture = rgk.user.aperture.value`
     - `user_named_state = rgk.project("named_state")` (уже есть, но не подаётся UI как cone source)
     - `user_horizon` derived из `frequency_regime` (long_wave→1.0, short_wave→0.3) ИЛИ `planned_tasks_count` normalized.
   - Frontend `cone_live.js`: factor render core в `_renderCone(svg, params)`. Add second target `#dash-user-cone-svg` параллельно existing `#dash-cone-svg`. Status tab — два cone block side-by-side с подписями «🧍 ТЫ» / «🎭 BADDLE».
   - Optional resonance overlap: если sync_err < 0.2 → cone'ы overlap (resonance); >0.5 → разнесены (рассинхрон). Lerp positions по sync_err.

   *Мнение:* самый высокий priority из всех visualization items — это закрывает **визуальный half** ключевой концепции проекта. Substrate уже full, нужен только UI mirror. **Implication для onboarding** — без user cone новый user не видит «себя» в системе, только Baddle reaction.

- **Task progress live tracking** (~2-3ч) — `tasks.update_progress` через taskplayer heartbeat (каждые 5 мин если task active). UI: optional self-report slider; auto: linear estimate от `T_norm_min`. Drift `actual_progress / expected_progress` пишется в task event log; if drift < 0.8 → workspace metadata escalation alert «может перенести?».
- **Future-scheduled tasks** (~3-6ч) — расширение `scheduled_for: "YYYY-MM-DD"`: `start_after: ts` (lazy не-pickup до даты) + **conditional triggers** `trigger: {kind: "weekend" | "guests_arrive" | "category_done:cat" | ...}`. *Phased:* сначала date-based, потом conditional после реального use.
- **Insight viewer (⭐ list)** (~2-3ч) — UI tab для bookmarks. GET `/assist/bookmarks?limit=50` отдаёт graph nodes с `action_kind="insight_bookmark"` desc + context (zone/mode/regime/state). 5-й tab в Outcome panel: timeline list, chip-row context, click → ноду в графе.

---

## 🌊 Активные волны

Большие waves (>4ч), structural changes.

### W10 — UserState shim deletion (2-4ч, low priority)

UserState shim 451 LOC — backward-compat для 132 test refs. Production не использует.

- Все `tests/test_capacity.py`, `test_metric_identity.py`, `test_rgk_properties.py`, `test_rgk_consolidation.py` переписать на `РГК()` + helper-фабрику для `set_capacity(rgk, zone, reasons)` etc.
- Удалить class UserState + module-level `get_user_state/set_user_state`
- `compute_sync_error/regime` остаются module-level (принимают rgk)
- Final user_state.py: ~150 LOC (только helpers + sync constants)

**Не приоритет:** identity preserved через test (как mocking surface). Делать только если shim начнёт мешать.

### W17 — Frontend file structure split (3-4ч, medium risk)

**Аналог W18 для frontend.** Сейчас `static/js/assistant.js` — 5445 LOC. Один файл нечитаемый, onboarding нового разработчика заблокирован.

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

**Risk: medium** — global window functions через inline `onclick=""` handlers. Phase 1 (extract без breaking) рекомендуется. Phase 2 (gradual migration to addEventListener) — отдельная сессия, не блокер.

**Validation:** браузер preview smoke + pytest (бэкенд не трогается).

### Capacity полишинг

- [ ] **`detect_evening_retro` расширить** по 6 observable + progress дня.
- [ ] **`detect_morning_briefing`** добавить causal explanation зоны (какой контур провисает + почему).
- [ ] **`/assist/simulate-day`** переписать на прогноз capacity-зон.

---

## 🔌 Forgotten-to-wire (backend готов, ждёт UI / consumer)

Routes у которых готовый backend, но UI / consumer не подключён. Не блокеры — opportunistic, поднимаются когда appetite.

| Wire-up | Backend route | UI sketch | Est |
|---|---|---|---|
| **Pattern viewer** | `/patterns` GET | Outcome dashboard panel — list recent patterns с context | ~1-2ч |
| **Valence chart** | `/assist/history` GET | Outcome dashboard chart — feedback valence timeline (sentiment over week / month) | ~1-2ч |
| **Goal detail page** | `/goals/solved/<ref>` GET | Modal или separate page при click на завершённую goal в `/goals?status=done` | ~1-2ч |
| **Sensor lab page** | `/sensor/readings` + `/sensor/aggregate` GET | `/lab` tab — recent readings + aggregate widget | ~1-2ч |
| **4-zone activity chart** | `rgk.activity_zone()` + `/sensor/readings` history | Outcome dashboard timeline: 4 зоны × время дня | ~1-2ч |
| **Episodic recall button** | `/graph/self/similar` POST | UI «find similar past states» button на state_node viewer; k=5 default | ~1-2ч |
| **Brainstorm flow** | `/graph/brainstorm-seed` + `/graph/render-node` POST | Pair UI: seed N perturbed nodes + lazy render node text через LLM | ~2-3ч |
| **Action timeline** | `/graph/actions-timeline` GET | Timeline panel в `/lab` или workspace tab | ~1-2ч |
| **HRV setup wizard** | `/hrv/calibrate` POST | Onboarding flow для Polar adapter | ~1-2ч |
| **4F + syndrome map view** | `/precision/profile` GET | Расширить existing popover до full-page визуализации; ethical guardrails + opt-in для B2C | ~2-3ч |

**Total potential:** ~12-17ч если все 10 wire. Каждый — independent.

**Debug helpers без UI** (manual triggers для dev): `/patterns/run`, `/graph/consolidate`, `/graph/synthesize`.

---

## 🤔 Открытые архитектурные вопросы

> Multi-user replication через resonance transfer — substrate готов, validation pending 2-го юзера. См. [docs/synchronization.md](../docs/synchronization.md).

### #1 Personal capacity — prior, не constant

**Status:** **частично resolved через Slice 0** — все 8 substrate axes теперь PersonalState posteriors с median-person prior + multi-source proxy aggregator (Rule 9). **Не закрыто:** `personal_capacity` per контур (peak observed daily throughput) — пока не tracked отдельно от axis posteriors. Future Slice 0g++ если нужен explicit per-contour throughput limit. Блок: 1 мес data.

### #2 6-я ось — VAD-Dominance уже есть, что после

**Контекст:** 5-axis (DA/5HT/NE/ACh/GABA) реализована. `UserState.agency` (VAD-Dominance) собирается как aux observable.
**Дилемма:** если данные через 2-3 мес покажут что нужна 6-я ось — тянуть `meaning` / `relatedness` из SDT или продолжать на 5-axis. Trade-off: SDT добавляет психометрику без чистого нейрохимического mapping. Альтернатива — glutamate (rgk-spec §4) после Polar BLE.
**Блок:** статистика `mean_pe_agency` за 2-3 мес use.

### #3 Память как ключ настройки vs text + embedding

**Проблема:** Нода хранит `{text, embedding, ...}`. По резонансной оптике память должна быть **протоколом воспроизведения волны**, не копией. Embedding близок к «ключу настройки», text — к копии объекта. Возможно дублирование избыточно.
**Направление:** хранить только embedding + контекст для restoration; text восстанавливается LLM при retrieval. Фазовый сдвиг при reconstruction — отдельное явление: измерять и предсказывать когда recall будет искажён.
**Блок:** 1-2 мес use, статистика по чтению text + работоспособность LLM-reconstruction.

### #4 Lab-scratch — изолированный граф для экспериментов

**Три варианта:** A. Active pointer; B. Cognitive pause; C. Dual runtime (`_graph` для main, `_lab_graph` для scratch).
**Блок:** понять после 1-2 мес daily-use есть ли реальная потребность.

### #5 Card как primitive ветвления графа

**Implementation план:** [card-branching-design.md](card-branching-design.md) (~6-7ч pilot для deep_research family).

**Триггер:** `analogy_probe` card имеет inline textarea + submit — ответ юзера живёт в карточке. Если каждая карточка может принять ответ, **от неё естественно идёт ветвь графа**.

**Унификация:** создание мысли + выбор темы для углубления + ветвление графа — три gesture сейчас. С card-as-branch-point: один.

**Substrate уже готов**: `workspace.add(extras=card)` + `record_action(parent_id=card_node_id)` + `execute_deep(prev_session_indices=[card_id])` + per-card endpoint pattern.

**Investigate:** какие card types branchable / terminal; semantics «answer in card» vs «free thought»; connection с W17 (cards.js contract); per-card-type engagement scoring.

**Блок:** 1-2 мес daily-use чтобы понять какие cards юзер реально хочет branch'ить. Может оказаться что 90% case'ов — продолжить через chat input, и branch-from-card нужен только для probe-style карточек.

---

## 🔧 Tech debt

Single source of truth для tactical fixes — отклонения от дизайна, hardcoded approximations, legacy entry points. Каждый: «закрыть в wave X» / «осознанно отложен» / «обновить design под реальность».

| #   | Угол | Где | Plan |
| --- | --- | --- | --- |
| 1 | **Resonance EN i18n** — все probe questions / briefing axis labels / refine prompts только RU | `src/transfer/analogies.py` `QUESTIONS` + `src/process/briefings.py` `_AXIS_LABELS_RU` + `static/js/assistant.js` probe modal | До B2C — добавить EN versions. ~1-2ч если делать целиком, или поэтапно по мере EN-юзеров. |
| 2 | **Resonance refine examples narrow source** — `pull_resonance_examples` читает только `analogies_log.jsonl` (accepted answers) | `src/transfer/refine.py` | Расширить до broader user-style sample: workspace nodes `actor='user'` + accepted feedback context. ~30-60 мин. |
| 3 | **Resonance embedding sync API call** — `_resonance_score` делает `api_get_embedding` на каждый user submit (~2-3s latency) | `src/transfer/analogies.py` apply_response | Async: показать accepted state immediately, blend chem в background. ~1-2ч. Не блокер пока latency приемлима. |
| 4 | **Precision anchors `attention_fragmentation` + `novelty_alarm` — chem-only approximation** — детектируются через current chem profile, но точные signatures требуют explicit observables | `src/substrate/precision_map.py` ALL_ANCHORS | Add `time_in_dmn_vs_tpn` ratio (heartbeat tracks DMN-tick fraction) + `surprise_amplitude_at_novel` + `recovery_time_after_trigger` observables. Hooks в `cognitive_loop._check_dmn` + surprise detector. ~3-4ч. Block: 2-4 нед data baseline. |
| 5 | **Adaptive RMSSD baseline** — `hrv_to_baddle_state` сейчас hardcoded thresholds (Shaffer & Ginsberg median). По Rule 9 baseline должен быть personal | `src/sensors/manager.py` | `stress = 1 − (rmssd / personal_p95)` где p95 derived из `personal["hyst"]` posterior. ~1-2ч. |
| 6 | **Финальный коллапс — повторы** — наблюдаются дубли в финальном synthesize (одни идеи перефразированы, не новые) | `src/process/assistant_exec.py` collapse path | Diagnose 30 мин: log raw responses, embedding-similarity между frames. Two paths: (a) +1 validation pass; (b) root cause — temperature/diversity_min/seed варьировать. ~2-3ч после диагностики. |
| 7 | **`UserState → sensor stream` migration** — `update_from_hrv` использует legacy путь | `src/substrate/user_state.py`, ~15 call-sites | Мигрировать на `stream.latest_hrv_aggregate()` + `stream.recent_activity()`. Блокирует реальные адаптеры. ~3-4ч. |
| 8 | **Один чат** — убрать legacy entry, оставить единый chat UI | `static/js/assistant.js` + `templates/index.html` | Дублирующая навигация копит cognitive overhead. ~2ч. |
| ~~9~~ | ~~**Демо-режим / Lab dummy data**~~ — closed 2026-05-03 — `src/storage/seed.py` → `defaults.py` (только DEFAULT_ROLES/TEMPLATES). Удалены `seed_demo` / `wipe_all_runtime` / `reset_and_seed` / `should_auto_seed`, auto-seed bootstrap в `ui.py`, `/demo/reload` endpoint, `reloadDemo()` JS, «Загрузить DEMO» button. `/data/reset` остаётся (production reset, не demo). | ~~grep по `demo`~~ | ✅ done |
| 10 | **Карточки в едином стиле** — прямые `appendChild` без единого роута/контракта | `static/js/assistant.js` cards | Единый renderer + endpoint contract. Связано с W17. ~2-3ч. |
| 11 | **Тесты с LLM а не на моках** — нет integration tests против реальной модели | `tests/` | Optional pytest fixture с real LM Studio (slow, marked `integration`). ~2-3ч. |
| 12 | **Описание REM где?** — REM scout cycle упоминается в docs но нет dedicated spec | `docs/` | Создать `docs/rem-cycle.md` — что делает scout, fan-out, бridges criteria. ~1ч. |
| ~~13~~ | ~~**Конус — работает ли auto-сужение/расширение?**~~ — closed 2026-05-03. Audit: cone-viz читает `precision` из CognitiveState; auto-update logic существует (`horizon.update(surprise) → precision -= alpha × PE`), но `horizon.update()` вызывался **только** в `nand.tick_nand` через `_horizon_feedback` flag — а это только Lab autorun (graph.js). Chat path (main usage) feedback не давал → cone-viz статичен на initial 0.4. **Fix:** `cognitive_loop._check_horizon_precision_feedback` (5min throttle) feed `sync_error → horizon.update(surprise)`. Cone-viz теперь живёт в обычной работе. | ~~`src/api_backend.py` aperture, `loop_engine.py` cone~~ | ✅ done |
| ~~14~~ | ~~**Конус не подключён?**~~ — closed (часть #13). Frontend wiring был корректен — backend feedback гэп. | ~~`src/io/state.py`, `static/js/cone_live.js`~~ | ✅ done |
| 15 | **2 папки графа** — graph + lab graph дублирование | `src/memory/graph_logic.py` | Связано с Open Q #4 (Lab-scratch). |
| ~~16~~ | ~~**Поехала вёрстка утренних брифингов**~~ — closed 2026-05-03. Audit показал что overall layout OK; найден один issue — task-warning chip включал full reason text (309px vs ~110px у других = chip-row breaking). Fix: short label `text[:28]` + `tooltip` field для full reason on hover. CSS `.brief-item { max-width: 220px; ellipsis }` defensive net против будущих overflow. | ~~`static/js/assistant.js` brief render~~ | ✅ done |
| 17 | **Коллапсы хранить без промежуточных** — если synthesize плохой, intermediate frames всё равно участвуют | `src/process/assistant_exec.py` | После collapse — drop intermediate, keep только final. ~1-2ч. |
| 18 | **`nand.tick_nand` двойной `update_neurochem`** — possibly subtle bug | `src/process/nand.py:506-507` | `get_global_state().update_neurochem(**signals)` + `horizon.update_neurochem(**signals)` — но local horizon создан через `CognitiveState.from_dict` который получает **тот же singleton RGK** → s_graph + p_conflict fed twice per tick → sigmoids saturate faster, sync_fast/slow accumulate с double rate. Investigate: либо это bug (нужен один call), либо local horizon должен иметь **separate RGK clone** (которого нет). ~1-2ч trace + fix. |
| 19 | **Aux axes dual storage / incomplete Slice 0g migration** — `valence`/`agency`/`burnout` имеют **двойной канал записи**: в одних event handlers одновременно `self.<axis>.feed(v)` (EMA) **и** `update_personal({sensor: v})` (posterior). Slice 0g (todo-19) мигрировал user chem axes на `_UserAxisProjection` (reads posterior mean), но aux axes **остались half-migrated**: posteriors fed но почти не read (только burnout в `personal_threshold` для capacity). | `src/substrate/rgk.py:279-281` (EMA), `:813-916` (двойные writes), `:1825-1828` (single posterior reader) | Three options: (a) drop aux PersonalState posteriors (lose burnout personal_threshold), (b) **consume posteriors через `_AuxAxisProjection`** как chem axes (continue Slice 0g pattern; single write через `update_personal`; reads `posterior.mean`), (c) document as intentional dual (EMA fast dynamics + posterior personal baseline). Recommended (b) — closure pattern. ~2-3ч (projection class + migrate consumers + tests). |
| 20 | **5 probe detectors confirmed overlap** — все emit `type="analogy_probe"` через shared `_build_analogy_signal()`. dedup_key per `deficit_kind` (разный per detector) → cross-detector dedup НЕ работает. Trigger conditions: empty_state (no goals+empty profile), axis_mismatch (wave.max>0.4), phase_mismatch (2+ axes phase mismatch), valence_drift (valence<-0.25), physical_strain (NE>0.7 AND HRV<0.4 AND capacity≥0.66). Conflicts: axis+phase (один axis может trigger оба), valence+physical (стресс triggers оба), empty exclusive обычно. | `src/process/detectors.py:1058-1244` `_build_analogy_signal` + 5 probe detectors | Add session-level probe budget (max 1 probe per N-hour window) либо priority queue (physical_strain > axis > phase > valence > empty). Mark_emitted rate-limit per deficit_kind не coordinate'ит cross-detector. ~1-2ч (priority decorator + tests). |
| 21 | **Thread safety substrate singletons** — `cognitive_loop._loop` (daemon thread) и Flask chat handlers оба пишут в shared `_GLOBAL_RGK` (`update_neurochem`, `update_personal`, etc.) **без lock'a**. Audit 2026-05-03 (todo-20 +1): scope расширен — `_global_state` (CognitiveState `update`/`update_neurochem` mutates `state`/`_pending_state`/wraps RGK) + `_global_user` (UserState shim) **тоже lock-free**. `src/substrate/` имеет 0 threading primitives. JsonlStore docstring явно говорит «Не thread-safe сам по себе — поверх expected file-lock per-module» но ни один module не enforce'ит lock. | `src/substrate/rgk.py` (no lock), `src/substrate/horizon.py` (CognitiveState no lock), `src/substrate/user_state.py` (no lock), `src/storage/jsonl_store.py:30-31` (per-module file-lock unenforced) | PersonalState `update(observations)` обновляет mean+var+evidence — non-atomic. EMA `.feed(v)` менее критично (atomic float ops но non-monotonic decay). Possible race conditions при concurrent updates → corrupted posteriors / state machine transitions. Не observed yet (low contention) но сensible add module-level `_rgk_write_lock = RLock()` + `_state_lock` для CognitiveState transitions. JsonlStore append (`'\n'`-terminated lines) atomic on POSIX/NTFS — partial reads теоретически possible но `_replay()` re-parses каждый раз. ~2-3ч trace + lock policy + stress test (across substrate + storage). |
| 22 | **Clamp01 utility duplication** — 3 functionally identical `_clamp_01` / `_clamp_unit` / `_clamp` (все `max(0, min(1, x))`) + **95 inline copies** `max(0.0, min(1.0, ...))` по всему коду | `src/process/dmn_runners.py:34`, `src/storage/tasks.py:216`, `src/substrate/precision_map.py:107`, плюс 95 inline | Создать `src/utils/clamp.py` с `clamp01(x)` (+ optional `clamp(x, lo, hi)`) → consolidate. Net diff: −100+ LOC, single source, easier to extend (e.g. add NaN handling). ~1-2ч (search/replace + tests). |
| 23 | **`_sig` defined twice в rgk.py** — exact duplicate в одном файле | `src/substrate/rgk.py:1583` + `:1805` | Extract module-level `_sig(x, gain=6.0)` (or use existing `_smooth` от `loop_engine`?). ~10мин. |
| 24 | **`_briefActionHtml` defined 3 times в assistant.js** — same logic в трёх places (card_chat restore / morning_briefing restore / renderMorningBriefingCard live) | `static/js/assistant.js:685, 734, 3939` | Extract module-level (как `_briefItemsHtml` сделан single). Net diff: −30 LOC. Связан с W17 frontend split (там попадёт в `cards.js`). ~30мин. |
| 25 | **Hardcoded `stable_threshold=0.8` replicated** 4+ раз | `src/process/nand.py:39, 186, 391, dmn_runners.py:188, assistant_exec.py:1105` | Module constant `STABLE_THRESHOLD = 0.8` в `nand.py` (single source). ~15мин. |
| 26 | **`threshold=0.91` hardcoded vs `neural_threshold` setting** — `settings.json:neural_threshold=0.91` существует, но `nand.py:391` + `night_cycle.py:788` + `io/routes/graph.py:64` используют hardcoded value (3 sites). graph.py:64 это `_p_data()` request fallback default — если settings change, fallback drift'ит. | `src/process/nand.py:391`, `src/process/night_cycle.py:788`, `src/io/routes/graph.py:64`, `src/data/settings.json` | Либо использовать `get_neural_defaults()["threshold"]` во всех 3 sites, либо удалить setting если не consumed. Inconsistent path potentially confusing. ~30мин trace + decision. |
| 27 | **`USER_VALENCE_FEEDBACK` dead + `USER_DOPAMINE_FEEDBACK` misnamed** — `USER_VALENCE_FEEDBACK = 0.9` declared в `Decays` но **никогда не used**. `USER_DOPAMINE_FEEDBACK = 0.9` used в `rgk.py:811` как decay для **valence.feed()** (не dopamine). Leftover после Slice 0g refactor — name historically referenced dopamine но axis migrated. | `src/substrate/ema.py:85-86`, `src/substrate/rgk.py:811` | Rename usage → `USER_VALENCE_FEEDBACK`; drop `USER_DOPAMINE_FEEDBACK`. ~10мин. |
| 28 | **Overload cluster overlap (4 detectors)** — `detect_regime_state` (rest/protect/confess), `detect_capacity_red_state` (pressure≥0.66), `detect_activity_zone` (overload/stress_rest), `detect_low_capacity_heavy` (pressure≥0.66 + heavy goal). Все ловят «overloaded state» с overlapping triggers (high pressure ↔ low HRV ↔ high stress). Different `dedup_key` → все pass workspace. Comment в `capacity_red` line 230-232 ackowledges «оба keys parallel by design» — но без semantic priority может быть **3-4 similar warnings одновременно** при peak. | `src/process/detectors.py:173-356` | Two paths: (a) **state_indicator merge** — один `overloaded_state` signal с rich content (regime+capacity+zone+heavy_goal_hint), вместо 4 раздельных. (b) **Semantic priority queue** в workspace.select — если detected `overloaded_state cluster`, выбрать highest-urgency one, suppress остальные. Предпочтение (a) — user видит **один** consolidated message. ~2-3ч (merge logic + tests + UI confirm). |
| 29 | **`BRIDGE_KINDS` mismatch — silent bug** — `dmn_deep_research` signal type → workspace action_kind=`dmn_deep_research` (через `action_kind=sig.type` в cognitive_loop.py:1223). `BRIDGE_KINDS` frozenset содержит `"dmn_deep"` (без `_research`). Filter `n.get("action_kind") in BRIDGE_KINDS` → mismatch → `dmn_deep_research` nodes **никогда** не appear в `list_recent_bridges()` → пропадают из weekly review / morning briefing bridges section. | `src/memory/workspace.py:361-367` BRIDGE_KINDS, `src/process/dmn_runners.py:107` signal type | Rename: либо BRIDGE_KINDS `"dmn_deep"` → `"dmn_deep_research"`, либо signal type → `"dmn_deep"`. Naming convention Decision: outside-facing strings обычно short (action_kind = short noun), full name только в logs. Recommended: BRIDGE_KINDS добавить `"dmn_deep_research"`. ~10мин + verify через grep остальные filters. |
| 30 | **`PUSH_KINDS` stale entries** — `"alert"` (generic literal, не actual signal type) и `"scout"` (это mode name в modes.py / nand.py, **не** action_kind — реальный action_kind для scout findings = `"scout_bridge"`). Filter `if push_muted and node.get("action_kind") in PUSH_KINDS` никогда не срабатывает на эти entries → silently dead в counter-wave penalty логике. | `src/memory/workspace.py:23-33` PUSH_KINDS | Audit все strings против actual emit'ed action_kinds. Drop `"alert"` (нет такого signal). Заменить `"scout"` → `"scout_bridge"` (или drop если scout-bridge already covered separately). ~15мин + grep verify. |
| 31 | **Resonator vs `_UserSubstrateProjection` method duplication — silent drift risk** — `vector()` / `balance()` / `update_mode(perturbation)` defined identically в обоих classes (Resonator reads `.gain.value` EMA, Projection reads `personal[axis].mean` posterior). Same formula `(gain·aperture·plasticity)/(hyst·damping)`. Same THETA_ACT=0.15 / THETA_REC=0.08 class constants. Если balance() formula меняется (e.g. weighted variant) — нужно sync два места. Currently aligned, но silent drift potential. | `src/substrate/rgk.py:91-123` Resonator + `:188-217` _UserSubstrateProjection | Three options: (a) extract module-level `_balance_formula(g, h, ne, ach, gaba)` + `_threta_state_machine(mode, perturbation, theta_act, theta_rec)` — обе class delegate; (b) abstract base class с template methods read_axis() — Resonator reads EMA, Projection reads posterior; (c) document как intentional dual implementation (две data sources require две implementations) + add comment cross-ref. Recommended (a) — pure functions, no inheritance overhead. ~1ч (extract + tests). |
| 32 | **`0.66` / `0.33` overload pressure thresholds — magic numbers scattered 9+ sites** — pressure ≥ 0.66 = «overloaded state» используется в `detect_capacity_red_state`, `detect_low_capacity_heavy`, `detect_physical_strain` (analogy probe), `briefings.py` rest hint, `task_state_match.state_bucket` (red), `chat.py:586` push gate. `0.33` (green→yellow boundary) ещё в task_state_match. Если меняем «что считается overloaded» (e.g. 0.7 после калибровки) — править 9+ мест, easy to miss one. | `src/process/detectors.py:237, 309, 1232`, `src/process/briefings.py:319`, `src/process/task_state_match.py:151, 153`, `src/io/routes/chat.py:586` | Module constant `OVERLOAD_PRESSURE_HIGH = 0.66` + `OVERLOAD_PRESSURE_LOW = 0.33` в `src/capacity/cognitive_load.py` (рядом с CAPACITY_PHYS_*). Replace inline literals across 9 sites. Связан с TD #28 (overload cluster) — после consolidation на один `overloaded_state` signal threshold будет в одном месте. ~30мин + tests. |
| 33 | **Dead Decays constants `CHECKIN_STRESS` + `CHECKIN_FOCUS`** — declared `Decays.CHECKIN_STRESS = 0.7` + `Decays.CHECKIN_FOCUS = 0.7` но **0 consumers** (grep `Decays.CHECKIN_STRESS` returns only declaration). Slice 0g+ migration `u_apply_checkin` дроп EMA path (`stress.feed(decay_override=...)` → `update_personal({"checkin_stress": ...})` посterior-only). Decay constants stranded. Аналогично TD #27 USER_VALENCE_FEEDBACK pattern. | `src/substrate/ema.py:102-103` Decays.CHECKIN_STRESS + CHECKIN_FOCUS | Drop оба. `CHECKIN_VALENCE = 0.6` (1 consumer at rgk.py:934) остаётся alive. ~5мин (delete + verify). |
| 34 | **`/briefings/yesterday` (GET) endpoint dead — no fetch caller** — endpoint registered (`briefings.py:94`) returns `collect_yesterday_stats()` + `has_data` flag. Frontend grep: 0 fetch вызовов. Stats data computed inline в `process/briefings.py:157` (morning_briefing render path) — endpoint redundant с inline path. Аналог TD #11 паттерна (declared vs consumed): GET endpoint orphan. POST `/briefings/yesterday-summary` (LLM summary) **fetched** at assistant.js:3893 — alive. | `src/io/routes/briefings.py:94-109` GET handler, no callers in `static/js/` | Two paths: (a) drop endpoint — backend uses inline call, GET wrapper unused; (b) **migrate frontend to fetch** — yesterday recap card calls GET для structural stats, POST только для on-demand LLM summary (cleaner separation). Currently morning_briefing card renders stats from server-side composition (yesterday_stats embedded в briefing dict). Recommended (b) если планируется отдельный yesterday detail view; (a) если briefing card достаточен. ~10мин drop / ~30мин wire. |
| 35 | **`/no_think\n` prompt prefix scattered 79× across 16 files** — directive для qwen-style local models суется в каждый LLM prompt как literal `"/no_think\n..."`. Первая audit (todo-20) noted 20+ usages «Not blocking»; growth → 79 (+4× после todo-20 task_power/yesterday_summary additions). Distribution: prompts.py 19, graph.py 11, memory/graph_logic.py 10, intent_router.py 8, chat.py 6, misc.py 4, dmn_runners.py 3, остальные 1-2. Если model behaviour меняется (qwen → next family) либо нужно условно выключить (production deploy non-qwen) — править 79 мест. | `src/llm/prompts.py:*`, `src/io/routes/{chat,graph,misc}.py`, `src/process/{intent_router,dmn_runners,suggestions,sentiment,pump}.py`, `src/memory/graph_logic.py`, `src/storage/{recurring,user_profile}.py`, `src/transfer/refine.py` | Module const `NO_THINK = "/no_think\n"` в `src/llm/prompts.py` или `src/llm/api_backend.py`. Replace via search/replace + smoke test что behaviour неизменно. Bonus: prefix может стать settings-driven (`api_backend.py` add `_settings["no_think_prefix"]` toggle) для модель-агностики. ~30мин replace / ~1ч если settings layer. |
| 36 | **`compute_capacity_indicators(user)` — tests-only shim, Rule 10 violation** — function `src/capacity/cognitive_load.py:66-71` thin shim к `user._rgk.project("capacity")`. Production callers: 0 (только re-export в `capacity/__init__.py:25`). Test callers: 7 (tests/test_capacity.py:80,96,103,112,119,126,133). Существует исключительно для тестов которые принимают UserState facade. Тот же pattern что W10 UserState shim (TD-related). | `src/capacity/cognitive_load.py:66-71` shim, `tests/test_capacity.py:80-133` callers, `src/capacity/__init__.py:25,54` re-exports | Migrate test'ы на `rgk.project("capacity")` напрямую (как production); drop `compute_capacity_indicators` + drop re-export. Связан с W10 UserState shim deletion — оба shim'a существуют только для tests. ~30-60мин (tests rewrite + drop). |
| 37 | **`policy_router.get_policy()` 4F variant gate inconsistent с RGK threshold** — `policy_router.py:104` применяет R2_STRESS_VARIANTS если `behavior_samples >= 3`, но `rgk._STRESS_RESPONSE_MIN_SAMPLES = 5` (rgk.py:634) — это threshold beyond which `4f_dominant` switches от anchor-based projection на behavior-based posterior (rgk.py:1773). Между 3-4 samples: `f4_dominant` ещё anchor-based (chem-only signal), но variant applied → policy variant использует **untrusted** dominant label. Logical inconsistency; comment в policy_router говорит «behavior accumulated» что misleading. | `src/capacity/policy_router.py:101-104`, `src/substrate/rgk.py:634, 1773` | Two paths: (a) raise gate в policy_router до `>= 5` (single source of truth); (b) lower `_STRESS_RESPONSE_MIN_SAMPLES` до 3 (если действительно достаточно — но scientifically нет). Recommended (a) — module-level `STRESS_VARIANT_MIN_SAMPLES = 5` const cross-imported из rgk.py, либо `profile.behavior_samples >= rgk.STRESS_RESPONSE_MIN_SAMPLES`. ~15мин fix + tests. |
| 38 | **Dead `_simulator` singleton + `get_simulator()` factory в metrics.py** — `src/sensors/metrics.py:265-272` defines `_simulator: Optional[HRVSimulator] = None` + `get_simulator() -> HRVSimulator` factory. **0 callers** в src/ tests/ static/ templates/. HRVManager создаёт свой `self._simulator = HRVSimulator(...)` instance (manager.py:104) — singleton дубликат не используется. Leftover после refactor — Rule 10 violation. | `src/sensors/metrics.py:264-272` | Drop both `_simulator` global + `get_simulator()` function. Verify `__all__` если есть в metrics.py (нет). ~5мин (delete + tests run). |
| 39 | **transfer/ + sensors/stream.py bypass JsonlStore primitive** — Crystal pass 2026-05-01 migrated 6 storage modules на `JsonlStore` primitive (goals_store/activity_log/tasks/checkins/prime_directive/plans). 3 jsonl writers остались raw: `transfer/analogies.py:315-322 _append_log` + `transfer/refine.py:166-180 log_refinement` + `sensors/stream.py:138-141 raw f.write`. Каждый держит свой `with open(FILE, "a"): f.write(json.dumps + '\n')` + own replay logic (analogies has `_ensure_state_replayed`). Inconsistent с rest of codebase. | `src/transfer/analogies.py:315-322, 204-232`, `src/transfer/refine.py:166-180`, `src/sensors/stream.py:138-141` | (a) **transfer/** migrate easy — обычный append + `JsonlStore.replay(fold_fn)` matches `_ensure_state_replayed` pattern (~1ч). (b) **sensors/stream** trickier — special `RR_DOWNSAMPLE = 10` (writes only every 10th RR). JsonlStore primitive не имеет downsample concept; либо extend primitive (`append(entry, persist_predicate=...)`), либо keep stream raw (document why). Recommended: migrate transfer/ now, leave stream/ documented как special case. ~1-2ч transfer + ~30мин stream documentation. |
| 40 | **`_SYS_DECAYS` inconsistent — 2 of 5 axes use raw literals** — `src/substrate/rgk.py:126-132` defines `_SYS_DECAYS` для Resonator. 3 axes используют named consts (`gain: Decays.NEURO_DOPAMINE`, `hyst: Decays.NEURO_SEROTONIN`, `aperture: Decays.NEURO_NOREPINEPHRINE`), 2 (plasticity, damping) используют raw `0.9` / `0.95`. Mismatch — Decays registry was the «central decay registry» convention (ema.py:62-67 «все EMA decay-параметры в одном месте»). Plasticity/damping были added позже в 5-axis expansion 2026-04-25, не получили named consts. | `src/substrate/rgk.py:126-132` _SYS_DECAYS, `src/substrate/ema.py:69-90` Decays class | Add `Decays.NEURO_PLASTICITY = 0.9` + `Decays.NEURO_DAMPING = 0.95` (с inline comment про ACh/GABA system-side behavior) → use в `_SYS_DECAYS`. ~5мин. |
| 41 | **`tau_in=0.3` / `tau_out=0.7` magic numbers scattered 4 sites** — distinct/NAND zone thresholds. CognitiveState класс инициализирует `self.tau_in/tau_out` в `__init__` (horizon.py:82-83), но defaults `0.3/0.7` repeated в `distinct_decision(d, tau_in=0.3, tau_out=0.7)` (distinct.py:49) + `_classify_zones(candidates, tau_in=0.3, tau_out=0.7)` (assistant_exec.py:320) + fallback `getattr(_live, "tau_in", 0.3)` (assistant_exec.py:1085-1086). Same pattern что TD #25/#26: literals scatter без named const. | `src/substrate/distinct.py:49`, `src/substrate/horizon.py:82-83`, `src/process/assistant_exec.py:320, 1085-1086` | Module const `DEFAULT_TAU_IN = 0.3` + `DEFAULT_TAU_OUT = 0.7` в `src/substrate/distinct.py` (где defined main `distinct_decision` function). Replace literals в 3 dependent sites. ~15мин + tests. |
| 42 | **Dead defensive `hasattr` / `getattr` checks для always-initialized attrs** — `loop_engine.py:279, 281` (RGK `_prev_*` initialized at rgk.py:273-274) + `horizon.py:357` (CognitiveState `_pending_state` initialized at horizon.py:72-73) + `bookkeeping.py:403-404` (CognitiveLoop `_latest_dominant_loop`/`_latest_loop_activations` initialized at cognitive_loop.py:345-346) + `detectors.py:778` (RGK `focus_residue` initialized at rgk.py:324) + `briefings.py:64` (CognitiveLoop `_build_morning_briefing_sections` method always defined at cognitive_loop.py:814). Все attrs always present. **Spans 4 subsystems** — capacity + substrate + process + io. | `src/capacity/loop_engine.py:279-282`, `src/substrate/horizon.py:357-359`, `src/process/bookkeeping.py:403-404`, `src/process/detectors.py:778`, `src/io/routes/briefings.py:64` | Drop dead `hasattr` / `getattr(obj, "X", default)` branches — replace с direct access. Net diff: −12+ LOC, removes confusing conditionals. ~20мин. |
| 43 | **Physical state detection magic numbers (3 thresholds in `detectors.py`)** — `coh >= 0.25` ([detectors.py:152](src/process/detectors.py:152) coherence_crit gate) + `hrv >= 0.4` ([detectors.py:1229](src/process/detectors.py:1229) physical_strain_probe gate) + `ne < 0.7` ([detectors.py:1226](src/process/detectors.py:1226) physical_strain_probe gate). Three hardcoded thresholds в same conceptual area («физическое перенапряжение») без named consts. Если калибровка покажет что threshold должен сместиться (e.g. 0.4→0.45), три места править. | `src/process/detectors.py:152, 1226, 1229` | Module-level consts в detectors.py: `HRV_COHERENCE_CRITICAL = 0.25`, `HRV_COHERENCE_STRAIN_GATE = 0.4`, `NE_STRAIN_GATE = 0.7`. Replace literals. ~15мин + tests. |
| 44 | **`strength < 0.1` magic threshold в `_check_user_surprise`** — [bookkeeping.py:312](src/process/bookkeeping.py:312) drops sub-noise user_surprise observations. Comment explains rationale «sub-noise level <0.1 skip — нет смысла записывать silent observations». But threshold itself hardcoded vs other strength checks использующих named consts (`stable_threshold` etc.). Per Slice 7 rubric continuous gate должен быть calibratable. | `src/process/bookkeeping.py:307-313` | Module const `USER_SURPRISE_NOISE_FLOOR = 0.1` в `bookkeeping.py` или `cognitive_loop.py` (где другие user_surprise constants live). Bonus: makes calibratable later если silent-observation data shows different floor. ~10мин. |
| 45 | **`graph_store.save_graph` non-atomic write — docstring contradicts implementation** — [graph_store.py:80-83](src/memory/graph_store.py:80) uses `GRAPH_FILE.write_text(json.dumps(data))` direct write. Same в [graph_store.py:119](src/memory/graph_store.py:119) для `META_FILE`. **Module docstring line 4 says «atomic read/write `graph.json`»** — но реализация НЕ atomic (no `.tmp` + replace). io/state.py + storage/user_profile.py + memory/consolidation.py все используют atomic pattern (write to .tmp → `replace()` / `shutil.move`). Risk: cognitive_loop._check_graph_flush пишет каждые 2 мин — process kill mid-write → corrupted single-file graph store, потеря всей graph state. | `src/memory/graph_store.py:62-85` save_graph + `:105-122` _touch_meta | Apply atomic pattern (как io/state.py:115-118): `tmp = GRAPH_FILE.with_suffix(".json.tmp"); tmp.write_text(...); tmp.replace(GRAPH_FILE)`. Same для META_FILE. Update docstring (already claims atomic — теперь будет правда). solved_archive.py:99 lower priority (unique filename per snapshot — no race). ~20мин + tests. |
| 46 | **`confidence >= 0.8` inline в `solved_archive.py:80`** — extends TD #25 (`stable_threshold=0.8`). Inline literal без named const для «verified node» threshold при выборе final_synthesis из graph snapshot. TD #25 список расширен с 4 sites до 5. | `src/memory/solved_archive.py:80` | Use `STABLE_THRESHOLD = 0.8` const когда TD #25 closed — single source. ~1мин (rolled into TD #25 fix). |
| 47 | **Stale doc references `parent_goal_id` (singular) после multi-goal migration** — todo-20 commit `d2b6dbe` мигрировал task field `parent_goal_id: str` → `parent_goal_ids: list[str]` (multi-goal task attachment). Code включая `tasks.py:249-255 _normalize_goal_ids` уже handles обе formats. Но 4 docs ссылаются только на singular: `docs/ontology.md:155, 180`, `docs/storage.md:268`, `docs/task-tracker-design.md:37, 133, 149`. Plus `tasks.py:958` comment «для legacy callers» misleading — actually defensive resilience for substrate-unavailable case (called from io/routes/tasks.py:237 except branch). | `docs/ontology.md:155, 180`, `docs/storage.md:268`, `docs/task-tracker-design.md:37, 133, 149`, `src/storage/tasks.py:958` | Update docs к `parent_goal_ids` plural form (preserve legacy mention в schema-migration section как «backward-compat replay tolerance»). Tasks.py:958 comment cleanup: «legacy callers» → «substrate-unavailable fallback». ~30мин. |
| 48 | **Dead legacy formats в `/graph/sync` + `/graph/think`** — graph.py:130-134 поддерживает `existing = [str, ...]` (legacy string list) + `existing = [{node dict}, ...]` (new). graph.py:470-494 в `/graph/sync` поддерживает: (a) `nodes = [{dict}, ...]` (new), (b) `nodes = [str, ...]` (legacy string list), (c) `thoughts/entropies/depths/topics/confidences` parallel-array (legacy). Frontend grep: 0 emitters legacy formats — `static/js/graph.js` всегда отправляет `nodes: graphData.nodes` (object format). Per Rule 10 § «Dual paths if old_format: convert; else: use_new» — legacy shim. | `src/io/routes/graph.py:130-134`, `:470-494` | Drop legacy branches (lines 131-132 + 472-494 minus the new-format `if "nodes" in d:` block). Net diff: −25 LOC. Risk: low — frontend single source. ~30мин + integration test. |
| 49 | **`_CATEGORY_KEYWORDS` (io/state.py) vs `_CATEGORY_HINTS` (storage/activity_log.py) duplicate keyword tables** — два separate keyword sets для category detection. ~50% overlap (food/work/health/social/learning), но different use cases: io/state — chat intent classification (topic-focused: «блюдо», «дедлайн», «здоровье», «партнёр»), activity_log — activity event detection (action-focused: «перекус», «ревью», «совещан», «пауза», «медитац»). Maintenance burden: добавить food keyword нужно дублировать в обе таблицы. | `src/io/state.py:35-46` _CATEGORY_KEYWORDS, `src/storage/activity_log.py:38-52` _CATEGORY_HINTS | Two paths: (a) **shared base + per-context add-ons** — `BASE_CATEGORY_KEYWORDS` (50% common) + `CHAT_CATEGORY_EXTRAS` + `ACTIVITY_CATEGORY_EXTRAS`. (b) **keep separate** — different semantic scopes (chat = «о чём говорим», activity = «что делаем»), divergence intentional. Recommended (a) — common overlap = single source. ~1ч + tests. |

---

## 🎯 Closure clusters

Tech debt grouped by **fix pattern**, не by ticket — bundle approach из Crystal Pass 2026-05-01 methodology. Один extract closes несколько TDs одновременно. Ordered by recommended phase (ROI + dependency). **Total estimate: ~12-15ч full closure** (vs ~30-50ч standard «один TD за раз»).

### 🔴 Phase 0 — Critical (~30мин)

| TD | Title | Why first |
| --- | --- | --- |
| **#45** | graph_store atomic save | **Single point of failure для всей user history.** cognitive_loop пишет каждые 2 мин — process kill mid-write = corrupted graph.json. Apply pattern из io/state.py (.tmp + replace). |

### 🟢 Phase A — Mechanical drops (~2ч, closes 8-9 TDs)

Низкий risk, нет architectural impact. Bundled в один commit «dead code sweep».

| TD | Cluster | Action |
| --- | --- | --- |
| **#23** | _sig duplicate | Extract module-level `_sig(x, gain=6.0)` в rgk.py |
| **#27** | Dead Decays #1 | Drop `USER_DOPAMINE_FEEDBACK`, rename usage → `USER_VALENCE_FEEDBACK` |
| **#29** | Silent bug #1 | Add `"dmn_deep_research"` в `BRIDGE_KINDS` frozenset |
| **#30** | Silent bug #2 | Drop `"alert"`, replace `"scout"` → `"scout_bridge"` в `PUSH_KINDS` |
| **#33** | Dead Decays #2 | Drop `Decays.CHECKIN_STRESS` + `Decays.CHECKIN_FOCUS` |
| **#38** | Dead singleton | Drop `metrics.py:_simulator` + `get_simulator()` |
| **#42** | Defensive cleanup | Drop 5 `hasattr`/`getattr` calls (4 subsystems): loop_engine + horizon + bookkeeping + detectors + briefings |
| **#44** | Magic threshold | Module const `USER_SURPRISE_NOISE_FLOOR = 0.1` в bookkeeping.py |
| **#48** | Legacy formats | Drop `/graph/sync` + `/graph/think` legacy branches (string list + parallel-array) — −25 LOC |

### 🟡 Phase B — Magic number consolidation (~3-4ч, closes 7 TDs in one extract)

Все семейство «threshold scattered». Один shared module `src/substrate/thresholds.py` (или per-domain const file) → replace 25+ literals → closes whole cluster atomically.

| TD | Sites | Const name |
| --- | --- | --- |
| **#25** | nand×3, dmn_runners, assistant_exec | `STABLE_THRESHOLD = 0.8` |
| **#26** | nand:391, night_cycle:788, graph.py:64 | `NEURAL_THRESHOLD = 0.91` (или → settings consume) |
| **#32** | detectors×3, briefings, task_state_match×2, chat.py | `OVERLOAD_PRESSURE_HIGH = 0.66` + `OVERLOAD_PRESSURE_LOW = 0.33` |
| **#40** | _SYS_DECAYS plasticity/damping | `Decays.NEURO_PLASTICITY = 0.9` + `Decays.NEURO_DAMPING = 0.95` |
| **#41** | distinct.py, horizon.py, assistant_exec×2 | `DEFAULT_TAU_IN = 0.3` + `DEFAULT_TAU_OUT = 0.7` |
| **#43** | detectors×3 (HRV physical_strain) | `HRV_COHERENCE_CRITICAL = 0.25` + `HRV_COHERENCE_STRAIN_GATE = 0.4` + `NE_STRAIN_GATE = 0.7` |
| **#46** | solved_archive:80 (rolls into #25) | (closed automatically с #25) |

### 🟠 Phase C — Convention/format cleanup (~2-3ч, closes 5 TDs)

| TD | Title | Effort |
| --- | --- | --- |
| **#22** | clamp01 utility — 3 funcs + 87 inline → `src/utils/clamp.py` `clamp01(x)` | ~1-2ч (search/replace + tests) |
| **#24** | `_briefActionHtml` 3× в assistant.js → single (rolled into W17 frontend split) | ~30мин |
| **#35** | `/no_think\n` 79× scattered → `NO_THINK = "/no_think\n"` const в llm/prompts.py | ~30мин |
| **#39** | transfer/analogies + transfer/refine → `JsonlStore` migration (sensors/stream keep с downsample) | ~1-2ч |
| **#47** | docs `parent_goal_id` → `parent_goal_ids` (4 docs + tasks.py:958 wording) | ~30мин |
| **#49** | _CATEGORY_KEYWORDS ↔ _CATEGORY_HINTS shared base | ~1ч |

### 🔵 Phase D — Architectural (~6-10ч, отдельные sessions, closes 6 TDs)

Real thinking required. Не bundle-able — каждое имеет concept boundary.

| TD | Title | Effort |
| --- | --- | --- |
| **#18** | nand.tick_nand двойной update_neurochem — root cause analysis (bug или local horizon должен быть RGK clone?) | ~1-2ч |
| **#19** | Aux axes (valence/agency/burnout) incomplete Slice 0g+ — extend `_AuxAxisProjection` pattern | ~2-3ч |
| **#20** | 5 probe detectors overlap — session probe budget или priority queue | ~1-2ч |
| **#21** | Substrate thread safety — `_rgk_write_lock = RLock()` на mutators (RGK + CognitiveState + UserState + JsonlStore policy) | ~2-3ч |
| **#28** | Overload cluster merge → один `overloaded_state` rich Signal (4 detectors → 1) | ~2-3ч |
| **#36** | `compute_capacity_indicators(user)` shim — migrate 7 tests на `rgk.project("capacity")` directly | ~30-60мин |

### ⚪ Phase E — Decisions (no code, ~1ч, closes 6-7 TDs)

Add rows в **Decisions table** below; remove из active list. Не fixed но out of cognitive load.

| TD | Decision | Rationale |
| --- | --- | --- |
| **#1** | Defer EN i18n до B2C use case | Single-user RU production; EN добавляется когда second user materializes |
| **#4** | Accept precision anchors chem-only approximation до 2-4 нед data | Explicit observables (`time_in_dmn_vs_tpn`) requires sustained baseline |
| **#5** | Defer adaptive RMSSD baseline (link to #21 + #19) | Personal posterior pattern — приходит с #19 closure |
| **#6** | Accept collapse дубли — current quality OK для daily use | LLM diversity_min/seed tuning может позже |
| **#11** | Mocks adequate, defer real-LM integration tests | Slow path; Polar BLE adapter дает реальный feedback |
| **#12** | Skip dedicated REM cycle doc — inline в night_cycle.py | Documentation там где код |
| **#15** | Lab vs main graph — ждём Open Q #4 use data | 1-2 мес daily use покажет |

### 🟣 Phase F — Backlog (separate sessions, не закрытие)

TDs которые requires major design pass — не quick:

| TD | Status |
| --- | --- |
| **#2** | Resonance refine examples narrow source — extend pull broader |
| **#3** | Resonance embedding sync API call — async refactor |
| **#7** | UserState shim deletion (W10) — ~3-4ч test rewrite |
| **#8** | Один чат — UI cleanup, ~2ч |
| **#10** | Cards единый стиль — связан с W17 split |
| **#17** | Drop intermediate frames в collapse |
| **#34** | `/briefings/yesterday` GET — decision drop OR wire (Phase E если decision) |

---

## 📈 Closure paths

**Recommended sequence:** Phase 0 → Phase A → Phase B → Phase E → Phase C → Phase D.

- Phase 0 + A + B + E = **~6-8ч**, closes ~25 of 32 TDs (78%). After this — feature work back в фокусе.
- Phase C — opportunistic между features (~2-3ч background work).
- Phase D — отдельные «architectural sessions» по одной за раз.

**Альтернатива — single «Crystal Pass 2» session ~6-8ч:** Phase 0 + A + B + C + E в одном marathon (повтор methodology W18 closure 2026-05-01). Phase D остаётся отдельно. Это **самый эффективный путь к финалу** если есть длинный uninterrupted slot.

**Меньше всего риска:** Phase A первым (low-risk drops, pytest зелёный invariant). Phase B второй (magic number consolidation — pure refactor, поведение неизменно). Phase D последним (architectural — там где easiest наплодить новых проблем).

---

## 📌 Decisions (explicit choices, не tech debt)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| `chat_history.py` trim | **Не trim** — UI persistence layer complementary с workspace. См. module docstring. | Если истории чата начнут перегружать UI / диск — пересмотр. |
| `synthesize_similar` strategy | **Generic text-concat MVP** (W14.5). Per-kind dispatch (`pump.scout` / `consolidation._collapse_cluster_to_node` / `SmartDC`) деферится. | Use observations покажут что concat-synthesis insufficient (low-quality summarized cards в feed). |
| Scout/bridges commit path | **Immediate `record_committed`** для scout / dmn_bridge / dmn_deep. Accumulate=True path — speculative. | Bridges станут потоком (background scout каждые 5 мин с регулярными hits) → переключить на accumulating. |

---

## 💡 Backlog (идеи, направления, Tier 2 фичи)

> Не задачи — направления. Оценка `P×R` = полезность × реалистичность (из 5).
>
> **Метанаблюдение.** Половина «всё через граф» идей — попытка переписать на одну абстракцию. Это то же искушение что NAND-эксперимент 2026-04-24 (null-result). Unified abstractions приятны архитектору, часто проигрывают гибриду.

### Sensors

- **`AppleWatchAdapter`** — через HealthKit export или Shortcuts API. Sparse HR. Confidence 0.8.
- **HRV-аналитика** — VO2max тест (Cooper / Åstrand / step), HRR (Heart Rate Recovery), «Аварийный режим коробки» детектор (хронический симпатический перегруз).
- **Event-based HRV compression** — `hrv_events.jsonl` вместо raw RR. В RAM держим full RR (rolling buffers), на диск пишем только события (zone_window / transition / anomaly_spike / rest_baseline_update / autonomic_strain). `src/sensors/event_compressor.py` ~150 LOC. Зависит от Adaptive RMSSD baseline (tech debt #5). ~2-3ч.
- **EEG** — альтернативный sensor; прямо измеряет brain oscillations corollary к sync_error_wave. После Polar BLE valid'ed.

### Memory / RAG / Reasoning

- **RAG в `execute_deep` и `_fastpath_chat`** — similar past nodes/outcomes через `distinct()` к query, инжект в prompt. Pump/DMN частично делают это, нужно довести до всех путей. ~3-5ч.
- **META-вопросы — ночная генерация** — два scout-моста обнаруживают общий абстрактный паттерн → вопрос. ~2-3ч.
- **Beta-prior consumers (CI к решениям)** — `confidence_ci` сейчас observable. Behavioral change только когда подключим:
  - **Action Memory tone-scoring через CI overlap** — два кандидата с overlap → пробуем оба пополам, не winner-take-all. ~1-2ч.
  - **Conservative confidence gate** — `confidence_ci_lower > 0.6` вместо `confidence > 0.6`. ~2ч.
  - **CI на UI ноды** — `confidence: 0.7 (±0.05)`. ~1ч.
  - **Блок:** 1-2 мес use чтобы CI band стал содержательным.
- **Прогностическая модель expectation vs reality** — дельта morning prediction vs evening actual. Two layers: personal axis daily PE + baddle-axis system prediction quality. Закрывает Friston-loop на дневном уровне. Substrate есть (`mean_pe_*`, `B4_Calibration`); не реализовано — explicit daily commitment + closure diff + posterior wiring. **~2-3ч observation-only**, ~5-7ч full loop. Блок: 2-3 нед data.
- **Расширение `score_action_candidates`** на детекторы помимо `detect_sync_seeking` — suggestion-tone, morning-briefing section prioritization, recurring-lag reminder timing.
- **Dialog pivot detection** — embedding distance между последовательными user-сообщениями. Третий канал OR рядом с HRV+text markers. ~2ч.
- **openmythos-style** — iterative layered refinement passes; resonance с W14.5 cross-processing. Применимо как фоновый DMN pass?
- **Astrocytes как pattern** (research) — split «neurons-слой» (active processing) vs «glia-слой» (background housekeeping). Глия = ночной cycle?

### UX / Workflow

- **Constraint expansion через LLM** — юзер добавил `"лактоза"` → LLM генерит синонимы → сохранить в `profile.categories[cat].constraints_expanded`. ~1-2ч.
- **Auto-parse constraints из message** — «не ем / аллергия / без X» в чате → LLM-parse → draft-card. ~2ч.
- **`plan.create_from_text`** — «встречу в среду 11:00» → plan-object через LLM. ~2ч.
- **Предложение еды без tool-use** — реактивное и проактивное. ~3ч.
- **Specialized card-рендеры для `fan` / `rhythm`** — сейчас оба падают в `deep_research` card. ~3ч.
- **Cone-viz controls (рычаги конуса как инструмент)** — текущий `baddle-cone-svg` показывает форму как индикатор. Сделать его управляемым: ширина (aperture slider), длина (horizon slider), направление (mode dropdown). ~2ч UI.
- **Профессия влияет на предложения** — onboarding profession field → factor в suggestion / briefing tone.
- **Увлечения в онбординге** — дополнительный context для personalization.
- **Переводить DA на обычный язык для LLM** — отдавать в нейросеть интерпретацию энергии и медиаторов («у тебя сейчас низкая мотивация» вместо «DA=0.3»).
- **Generic suggestion pipeline + goal→tasks auto-suggest** — единый механизм «Baddle предлагает / accept / dismiss / postpone, не повторяемся». ~4-5ч. Use cases: goal decomposition, food, observation, recurring lag. Storage `data/suggestions.jsonl` append-only. Анти-спам: ≤1 proposal per goal per week.
- **Snapshot-якорь узора при перерыве** — фиксировать геометрию конуса + frequency_regime + active session_indices в `data/anchor_snapshots.jsonl`. При возврате — restore-предложение «продолжить узор». Сокращает 15-40 мин восстановления потока. ~3ч.
- **Procrastination на тяжёлых задачах** — low DA + high 5HT cost → детект и decompose в малые шаги (counter-wave). ~2-3ч.
- **Evening seed** — 1-2 конкретных шага вечером перед сном, снижает morning friction. ~1-2ч.

### Резонансные

- **Дыхательный режим** — Baddle предлагает 5→5 / 4-4-4-4 / 4-7-8 при рассогласовании frequency_regime. Action Memory cycle закрывает обучение по outcome. Bonus: User GABA boost feeder через breathing detection. Spec — [breathing-mode.md](breathing-mode.md). ~5ч.
- **Звуковой интерфейс** — alternative I/O bandwidth. После реальных HRV adapter'ов и B2C pilot. (research)

### Эмоциональная модель

- **Модель Рассела (Valence × Arousal, 2D)** — UI-карта эмоционального состояния поверх существующих `valence` + `norepinephrine`. Morning briefing раздел с координатой + траекторией за день. ~3-4ч.

### Tools / Desktop / Integrations

- **Слой действий** (calendar / weather / web.search / file / rag / permission model) — отдельная сессия когда появится необходимость.
- **Desktop notifications** — alerts работают только пока вкладка открыта. MVP: `pystray` + `plyer`. ~2-3ч.

### Long-term / маловероятно

- **Attention-weighted PE** — 4 PE-канала normalized + max. Можно ввести precision-weights: шумные каналы получают меньший вес. Классический Фристон. Не блокер; если `mean_pe_hrv` через 2 мес окажется заметно шумнее `mean_pe_user` — precision-gating.
- **Glutamate** — 6-я ось substrate (rgk-spec §4). После Polar BLE.
- **#3 Зачем циклы если всё в графе?** (P5/R3) DMN блуждает по нодам, находит паттерны. *Мнение:* **не делать** — замена предсказуемой системы на stochastic.
- **#5 Recurring = циклический goal-узел** (P4/R3). Только после доказательства #3.
- **#6 Цели дня = 3 узла графа** (P4/R2). *Мнение:* **не делать полную замену** — goals имеют transactional семантику.
- **#7 Узел выполнения** (P3/R4). *Мнение:* **да, быстрый win.** Action Memory делает 80%, остаётся форма + endpoint.
- **#13 Constraints/preferences как узлы графа** (P4/R2). *Мнение:* **не делать** — `profile.json` editable руками, git-backup, viewable.
- **#14 Emergent emotions из 2D** (P3/R2). *Мнение:* **не делать.** Дискретизация навязчива, риск psychological harm.
- **#4 Пересмотр 14 режимов** (P3/R4). *Мнение:* **да, но через месяц use-counts.** Удалить неиспользуемые = −300 LOC в `modes.py`.
- **#8 Визуализация кластеров по типу в Lab** (P2/R4). *Мнение:* **по возможности** — d3/force-layout уже есть.
- **#15 История чата → reasoning** (P4/R3). *Мнение:* **делать** — это RAG в execute_deep (уже в Memory/RAG).

### Закрытые

- ✅ **#1 Определение СДВГ и прочих паттернов** — closed 2026-05-03 (todo-20). Substrate part: [`src/substrate/precision_map.py`](../src/substrate/precision_map.py) — anchors 4F + 6 syndrome shifts (hyperarousal/sensory_lock/internal_dominance/flat_precision/attention_fragmentation/novelty_alarm) + 4 шкалы баланса. `RGK.project("precision_profile")`. См. [docs/three-levels.md § 4F](../docs/three-levels.md). UI map view + ethical guardrails — Forgotten-to-wire #10.

---

## 🔬 Research notes

Не задачи — направления для investigation, не immediate impl.

- **openmythos-style** layered refinement passes — applicable как фоновый DMN pass?
- **Звуковой интерфейс** — alternative I/O bandwidth.
- **EEG** — corollary к sync_error_wave.
- **Астроциты как pattern** — split active/housekeeping.
- **Профессия + увлечения** в onboarding для personalization.
- **Ответы в карточках** — pattern из `analogy_probe` → Open Q #5 (card branching).

---

### Subsystem audit: io/ + chat/ (2026-05-03 +7)

7-step subsystem audit per `audit-playbook.md` § Subsystem audit. **6457 LOC** across 16 files (io/state 269 + io/routes 5457 + chat 698 + io/__init__ 5 + io/routes/__init__ 28).

io/routes/ split (W14.6): graph 1912, chat 1301, briefings 469, misc 534, activity 293, tasks 288, goals 248, transfer 113, plans 110, checkins 84, profile 79.

chat/: commands 425, history 208, routes 65.

**Inventory clean:** pyflakes 0. Legacy/shim/backward-compat mentions ~10 — половина historical comments (assistant.py shim dropped W18, _alerts_queue removed), половина real legacy compat shims.

**Per-row rubric findings:**
- **TD #48** Dead legacy formats в `/graph/sync` + `/graph/think` — string list AND parallel-array (`thoughts/entropies/depths/topics/confidences`). Frontend всегда sends node-object format (verified grep 0 emitters). Per Rule 10 § Dual paths legacy shim → drop.
- **TD #49** `_CATEGORY_KEYWORDS` (io/state.py) vs `_CATEGORY_HINTS` (storage/activity_log.py) duplicate keyword tables. ~50% overlap, different use cases (chat intent vs activity event).
- **TD #42 deepened (4th time)** — `briefings.py:64 hasattr(cl, "_build_morning_briefing_sections")` defensive check. Method always defined on CognitiveLoop (cognitive_loop.py:814). Now spans 4 subsystems (capacity + substrate + process + io).
- **TD #26 extended** — `graph.py:64 d.setdefault("threshold", 0.91)` adds 4th hardcoded site. Was nand.py:391 + night_cycle.py:788; now also `_p_data()` request fallback.

**Verified existing TDs hit io/+chat/:**
- TD #1 (Resonance EN i18n) — `chat/commands.py` regex patterns RU+EN ✓
- TD #21 (thread safety) — `io/state.py:67 _state_lock = RLock()` correctly locked ✓ (covered)
- TD #25 (`stable_threshold`) — нет direct hit, но `chat.py:26-27 D_CONFIRM=0.2 / D_SURPRISE=0.8` namespace constants для feedback (different scope)
- TD #34 (`/briefings/yesterday` GET dead endpoint) ✓ — endpoint живёт в `io/routes/briefings.py:94-109`
- TD #35 (`/no_think\n` prefix) — `chat.py:6, graph.py:11, misc.py:4` ✓ confirmed

**Keep with rubric exception:**
- `routes/__init__.py:18` «assistant.py shim dropped W18 closure 2026-05-02 per Rule 10» — historical comment after migration, accurate.
- `routes/misc.py:319, 376 subgoals flat backward compat list` — UI **STILL consumes** flat (`assistant.js:1466, 1478, 1530`). Migration to `groups: {and, xor, research}` pending. Format contract — keep, document migration pending.
- `io/state.py:67-71 _state_lock = RLock()` + atomic `tmp.replace(_STATE_FILE)` — correct concurrency pattern, model для других storage paths.
- `chat/history.py:142-149 _write_all` — atomic .tmp + replace ✓
- `routes/graph.py:1376` «Embedding cache может стать stale» — data freshness comment, не legacy code marker.
- `chat/commands.py` regex bilingual patterns — RU+EN production, similar TD #1 i18n но different scope (commands vs probes).

**Categories clean:**
- **Direct substrate mutations** в io/+chat/: minimal — routes call RGK methods (e.g. `_apply_response → user.gain.value` в transfer/analogies, but covered by Rule 9 transient injection per substrate audit).
- **Bespoke flows obviating Signal/Dispatcher**: 0. Routes consume committed actions through `workspace.list_recent_*` (proper architecture).
- **IO+business mixing**: `_load_state` → mutate → `_save_state` pattern correctly atomic + lock-protected (state.py:67 + 105-118).
- **Magic-number scattering**: minimal — request defaults в `_p_data()` (graph.py:64-69) bound to settings.json keys (TD #26 extended). Other thresholds well-named (D_CONFIRM/D_SURPRISE in chat.py).

**TDs added:** #48, #49 (2 new). **TD #42 scope extended** (4 subsystems), **TD #26 site list extended**.

**LOC reference per file (top 10):**
- `routes/graph.py 1912` — Lab page endpoints (think/sync/render-node/synthesize/horizon-feedback) — most complex routes
- `routes/chat.py 1301` — /assist + /assist/state + /assist/feedback + /assist/recall + classify_intent_llm с TTL cache
- `routes/briefings.py 469` — morning/weekly/yesterday/alerts endpoints
- `routes/misc.py 534` — sensor/patterns/debug/decompose mixed bag
- `chat/commands.py 425` — natural-language commands prefilter (status/start/stop/next/plan/food/checkin)
- `routes/activity.py 293` — start/stop/history/edit
- `routes/tasks.py 288` — W12 part А Task CRUD + suggest-power
- `io/state.py 269` — _load_state/_save_state atomic + _detect_category + _get_context
- `routes/goals.py 248` — goals CRUD + recurring + constraints
- `chat/history.py 208` — chat_history.jsonl persistence atomic
- остальные 1009 LOC (transfer 113, plans 110, checkins 84, profile 79, chat/routes 65, routes/__init__ 28, chat/__init__ 26, io/__init__ 5)

---

### Subsystem audit: storage/ (2026-05-03 +6)

7-step subsystem audit per `audit-playbook.md` § Subsystem audit. **3971 LOC** across 13 files (tasks 1119, activity_log 647, recurring 373, goals_store 355, plans 351, user_profile 308, prime_directive 296, checkins 170, jsonl_store 118, paths 73, calibration 72, defaults 66, __init__ 23).

**Inventory clean:** pyflakes 0. Legacy/shim/backward-compat mentions: 4 — most semantically clean (schema migration on read).

**Per-row rubric findings:**
- **TD #47** stale doc refs к `parent_goal_id` (singular) после todo-20 migration — 4 docs not updated; minor wording cleanup в `tasks.py:958` («legacy callers» misleading).

**Verified existing TDs hit storage/:**
- TD #21 (substrate thread safety) — `JsonlStore` docstring lines 30-31 explicitly «Не thread-safe сам по себе — поверх expected file-lock per-module» BUT no module enforces lock ✓ (covered by TD #21 deepening)
- TD #22 (clamp01 dup) — `checkins.py:51` inline `_clamp(v, lo, hi)` ✓
- TD #25 (`stable_threshold=0.8`) — нет в storage/, но связано через TD #46 chain ✓

**Keep with rubric exception:**
- `paths.py:36-40` STATE_GRAPH_FILE / STATE_EMBEDDINGS_FILE / STATE_GRAPH_ARCHIVE — declared «Legacy state-graph fallbacks» referenced **only** в `get_resettable_files()` для `/data/reset` cleanup of old install layouts. Format contract preservation per Rule 10 § exception. Could drop если migration period truly past (low priority).
- `tasks.py:249-255 _normalize_goal_ids` — schema migration on read pattern (`parent_goal_id` → `parent_goal_ids` after todo-20). Rule 10 § exception, acceptable.
- `goals_store.py:90-115 _rotate_archive` — closed-id events older than 120 days → gzip archive. Atomic save (.tmp + replace) correct.
- `user_profile.py:62-70 save_profile` — atomic save (.tmp + replace) ✓
- `consolidation.py:297-302 atomic state_graph rewrite` — covered in memory audit ✓
- `prime_directive.py:30-51 record_tick` — 17+ optional fields с None defaults для backward-compat — explicit «старые logs совместимы» (line 75). Format contract.
- `activity_log.py:38-52, 59-62, 551 keyword tables` (CATEGORY_HINTS, BREAK_KEYWORDS, SLEEP_KEYWORDS) — RU+EN bilingual heuristics, similar TD #1 i18n pattern but different scope (detector heuristics vs probe questions). Tabled.
- `tasks.py:937-944 _DEFAULT_CONTOURS_PER_CATEGORY + _FALLBACK_CONTOURS` — cold-start prior для per-category contour distribution; Slice 5f posterior-aware. Rule 9 acceptable.

**Categories clean:**
- **Direct substrate mutations** в storage/: 0. Storage feeds substrate через RGK methods (`update_personal`, `emit_*`).
- **Bespoke flows obviating Signal/Dispatcher**: 0. Storage не emits — downstream layer.
- **IO+business mixing**: minimal — atomic .tmp+replace pattern correctly applied for snapshots (user_profile, goals rotation).
- **Magic-number scattering**: minimal — module consts well-named (BIAS_MIN/MAX, _ROTATE_SIZE_BYTES, CATEGORY_ENERGY_COST_PER_MIN, etc.) с rationale comments.

**TDs added:** #47 (1 new — minor doc/wording cleanup). **Самый чистый pass так far** — storage layer mature и хорошо консолидирован после Crystal pass 2026-05-01 (6 stores migrated на JsonlStore primitive).

**LOC reference per file:**
- `tasks.py 1119` — task layer (W12 part А) с Power inputs (todo-20)
- `activity_log.py 647` — manual трекер start/stop/touch + cost rates + sleep estimation
- `recurring.py 373` — read-only filter view над goals_store для recurring/constraints
- `goals_store.py 355` — append-only goals event log с rotation
- `plans.py 351` — карта будущего (events + recurring habits)
- `user_profile.py 308` — preferences + constraints (atomic JSON, не jsonl)
- `prime_directive.py 296` — sync_error EMA timeseries
- остальные 522 LOC (checkins 170, jsonl_store 118, paths 73, calibration 72, defaults 66, __init__ 23)

---

### Subsystem audit: memory/ (2026-05-03 +5)

7-step subsystem audit per `audit-playbook.md` § Subsystem audit. **3347 LOC** across 7 files (graph_logic 1710, workspace 446, consolidation 442, state_graph 368, solved_archive 233, graph_store 124, __init__ 24).

**Inventory clean:** pyflakes 0. Legacy/shim/backward-compat mentions: only **1** (workspace.py:399 historical comment about removed `_alerts_queue`). Significantly cleaner than process/ (~25 mentions).

**Per-row rubric findings:**
- **TD #45** `graph_store.save_graph` non-atomic write — docstring claims atomic но `write_text` direct (no .tmp+replace). Process crash mid-write → corrupted graph.json (single store of all nodes/edges/embeddings, written every 2 мин by `_check_graph_flush`).
- **TD #46** `confidence >= 0.8` inline в `solved_archive.py:80` extends TD #25 (`stable_threshold=0.8`) с 4 → 5 sites.

**Verified existing TDs hit memory/:**
- TD #29 (`BRIDGE_KINDS` `dmn_deep` mismatch — workspace.py:361-367) ✓
- TD #30 (`PUSH_KINDS` stale entries — workspace.py:23-33) ✓
- TD #21 (`graph_lock` thread safety — `graph_logic.py` HAS the lock used 6×, state_graph.py has own `_lock`) ✓ **memory/ correctly locked** unlike substrate/

**Keep with rubric exception:**
- `graph_store.py:43-50` schema migration on read (Action Memory edge-types `caused_by` / `followed_by` setdefault'ed for older saves; `meta["hub_nodes"]` set/list conversion) — acceptable per Rule 10 § exception.
- `consolidation.py:35-52` module constants `CONTENT_CONFIDENCE_THRESHOLD=0.3` / `DECAY_PER_RUN=0.005` etc. — well-documented с rationale, биологически калиброваны.
- `state_graph.py append` direct file write — has hash-chain semantics specific to episodic memory (parent chain via SHA1), JsonlStore primitive не поддерживает. Documented design.
- `workspace.py:399` «legacy `_alerts_queue`» — historical comment after removal, accurate.
- `consolidation.py:297-302` atomic write pattern для state_graph rewrite (.tmp + shutil.move) — correct implementation.

**Stale doc:** `docs/workspace.md:88-91` lists `BRIDGE_KINDS` matching code (both contain `dmn_deep` not `dmn_deep_research`) — same drift as TD #29. When TD #29 fixed, doc updates с code.

**Categories clean:**
- **Direct substrate mutations** в memory/: 0 occurrences. Memory writes idempotent через graph_lock.
- **Bespoke flows obviating Signal/Dispatcher**: 0. Memory не emits Signals (downstream layer).
- **IO+business mixing**: minimal — `consolidation.py` uses atomic .tmp pattern correctly; `graph_store.py` mixes но fixable per TD #45.
- **Magic-number scattering**: minimal — graph_logic.py имеет 1 module const (TOUCH_BOOST_DEFAULT), thresholds inline с rationale comments.

**TDs added:** #45, #46 (2 new). Smallest-finding pass так far.

**LOC reference per file:**
- `graph_logic.py 1710` — node/edge ops, _auto_type, embeddings, manual_links, retrieval helpers. 1 module const + many bespoke thresholds.
- `workspace.py 446` — workspace primitive (W14.1), select/commit/archive, BRIDGE_KINDS + PUSH_KINDS taxonomy, cross-processing trigger.
- `consolidation.py 442` — Hebbian decay + content-graph prune + state_graph archive + Action Memory consolidation. Atomic save correct.
- `state_graph.py 368` — episodic memory primitive с hash-chain (parent SHA1), append/read_all/tail, lazy embeddings cache.
- `solved_archive.py 233` — goal-solved snapshots в `graphs/main/solved/{ref}.json`, RAG-lite similarity search.
- `graph_store.py 124` — graph.json persistence (load/save/bootstrap). Non-atomic save (TD #45).

---

### Subsystem audit: process/ (2026-05-03 +4)

7-step subsystem audit per `audit-playbook.md` § Subsystem audit. **11013 LOC** across 18 files — biggest subsystem. Top files: detectors 1753, assistant_exec 1511, cognitive_loop 1330, suggestions 867, nand 867, night_cycle 861, bookkeeping 744, briefings 499.

**Inventory clean:** pyflakes 0. Legacy/shim/backward-compat mentions ~25 — most historical context comments documenting refactor history (W14.7 split, Slice 5 migration) — not actual legacy code.

**Per-row rubric findings:**
- **TD #42 deepened** — defensive `hasattr` / `getattr` checks extended scope: `bookkeeping.py:403-404` (`_latest_dominant_loop`/`_latest_loop_activations`) + `detectors.py:778` (`focus_residue`) — both always-initialized. Now spans 3 subsystems (capacity + substrate + process).
- **TD #43** — 3 physical state detection magic numbers in `detectors.py`: HRV coherence 0.25/0.4 + NE 0.7. Same domain (physical_strain), no named consts.
- **TD #44** — `strength < 0.1` magic в `bookkeeping.py:312` user_surprise noise floor.

**Verified existing TDs hit process/:**
- TD #18 (`nand.py:506-507` double `update_neurochem`) ✓
- TD #20 (5 probe detectors `analogy_probe` overlap) ✓
- TD #25 (`stable_threshold=0.8` 4× в `nand.py` + `dmn_runners.py` + `assistant_exec.py`) ✓
- TD #26 (`threshold=0.91` hardcoded в `nand.py:391` + `night_cycle.py:788`) ✓
- TD #28 (overload cluster 4 detectors) ✓
- TD #29 (`BRIDGE_KINDS` `dmn_deep_research` mismatch) ✓
- TD #30 (`PUSH_KINDS` stale entries) ✓
- TD #32 (`0.66`/`0.33` overload pressure 9+ sites — process/detectors + briefings + task_state_match все включены) ✓
- TD #41 (`tau_in/tau_out` defaults `assistant_exec.py:320, 1085-1086`) ✓
- TD #42 (dead `hasattr`/`getattr`) ✓ extended

**Keep with rubric exception:**
- `cognitive_loop.py:169-275` 30+ class constants (DMN_INTERVAL=600, NIGHT_CYCLE_INTERVAL=24*3600, REM_RPE_THRESHOLD=0.15, NE_BASELINE=0.3, etc.) — domain-specific tuning per spec, each documented с rationale. Not drift.
- `detectors.py:559, 637, 713` — «legacy semantic preserving» comments document idempotency safeguard (set state BEFORE building text для exception safety). Defensive resilience pattern, acceptable per rubric.
- `night_cycle.py:268, 284, 301, 304` — «legacy scout/REM» comments refer к phases of unified 24ч cycle (W14.8 → integrated). Historical context, not legacy code.
- `cognitive_loop.py:379` — «заменяя legacy `_recent_bridges` deque» comment (refactor history).
- `cognitive_loop.py:660` — «exception ≠ legacy-compat fallback» — explicit Rule 10 § exception clarification.
- `detectors.py:485` — «legacy `quiet_after_other` gate» comment (removed feature historical pointer).

**Categories clean:**
- **Direct substrate mutations** (`_rgk.user.X.value =` в process/) — 0 occurrences. Substrate writes идут через RGK methods only.
- **Bespoke flows obviating Signal/Dispatcher** — 0 occurrences. Все proactive paths goes через `Signal` → `Dispatcher.dispatch` → `workspace`.
- **IO+business mixing** — `_load_state` → mutate → `_save_state` patterns idempotency-safe (e.g. detectors.py:712-721 morning_briefing persist), не business mixed.

**TDs added:** #43, #44 (2 new). **TD #42 scope extended** на process/.

**LOC reference per file:**
- `detectors.py 1753` (22 detectors + DetectorContext + analogy_probe builder + hrv/text surprise computation)
- `assistant_exec.py 1511` (execute_via_zones + execute_deep + zone classification + collapse logic + horizon snapshot)
- `cognitive_loop.py 1330` (CognitiveLoop class + Dispatcher orchestration + 12 _check_* delegated to Mixin)
- `suggestions.py 867` (observation suggestion pipeline + 6 trigger types)
- `nand.py 867` (NAND tick + emergent zone detection + force_collapse logic)
- `night_cycle.py 861` (Night class + 24ч cycle + scout/REM/consolidation phases)
- `bookkeeping.py 744` (BookkeepingMixin + 12 _check_* methods)
- `briefings.py 499` (morning_briefing assembler + 8 sections)
- остальные 2581 LOC (dmn_runners 406, intent_router 370, pump 374, signals 366, patterns 400, task_state_match 237, dialectic 106, sentiment 100, yesterday_stats 197, __init__ 25)

---

### Subsystem audit: substrate/ (2026-05-03 +3)

7-step subsystem audit per `audit-playbook.md` § Subsystem audit. **5122 LOC** across 11 files (rgk.py 1919, personal_state 752, horizon 602, user_state 487, precision_map 380, ema 328, modes 288, user_state_map 129, user_dynamics 113, distinct 60, __init__ 64).

**Inventory clean:** pyflakes 0. Legacy/shim/backward-compat mentions 11 — most centered around UserState shim (TD #7).

**Per-row rubric findings:**
- **TD #40** `rgk.py:126-132 _SYS_DECAYS` — 3 of 5 axes use named `Decays.NEURO_*` consts, 2 (plasticity, damping) raw literals. Convention drift.
- **TD #41** `tau_in=0.3` / `tau_out=0.7` scattered 4 sites — distinct.py + horizon.py + assistant_exec.py × 2. Same magic-number pattern что TD #25 / #26.
- **TD #42** Dead `hasattr` defensive checks — `loop_engine.py:279,281` + `horizon.py:357` — все 3 attrs always initialized в `__init__`.

**Stale docs:**
- `docs/symbiosis-design.md:113` — wrong path `../src/user_state.py` (W18 moved → `../src/substrate/user_state.py`) + non-existent `SYNC_HIGH_THRESHOLD` constant (actual: `STATE_HIGH_THRESHOLD` / `STATE_LOW_THRESHOLD` / `HYPERRESONANCE_THRESHOLD` / `HYPOSTABILITY_THRESHOLD`).
- `docs/continuous-substrate.md:120, 133, 273` — claims `Decays.USER_DOPAMINE_FEEDBACK` / `USER_VALENCE_FEEDBACK` / `CHECKIN_STRESS` / `CHECKIN_FOCUS` «stay as observable decays». Но TD #27 показал `USER_DOPAMINE_FEEDBACK` misnamed (used для valence) + `USER_VALENCE_FEEDBACK` dead; TD #33 показал `CHECKIN_STRESS` + `CHECKIN_FOCUS` dead. Doc lags reality.

**Keep with rubric exception:**
- 12+ MIN_SAMPLES constants (3 / 5 / 30) — semantic categories (fast state machine / early estimate / CLT proper), not duplicates.
- `rgk.py:1914-1919` — historical comment for removed `_run_identity_sequence` + `EXPECTED_*`. Points to debug command. Acceptable per Rule 10 § exception (rationale comment after migration).
- `horizon.py:527 from_dict` — «Legacy поля sync_error/hrv_* игнорируются» + neuro/freeze restored only if section present — schema migration on read pattern, acceptable.
- `user_state.py` UserState shim — covered by TD #7.
- `user_dynamics.py` thin module — comments accurate, no shim residue.
- `precision_map.py _4F_ANCHORS` + `_SIGNATURE_ANCHORS` chem-only proxies — covered by TD #4 (need explicit observables).
- `inject_ne` direct `system.aperture.value +=` mutation — system side stays EMA-based, не PersonalState (graph dynamics, не biological state). Acceptable.

**TDs added:** #40-42 (3 new). **Magic-number / direct-mutation / bespoke-Signal-producer** otherwise clean.

**LOC reference per file:**
- `rgk.py: 1919` (РГК class + Resonator + _UserSubstrateProjection + 8 personal posteriors + 5 system EMAs + 4 aux EMAs + predictive layer + project() 7 domains + 12 MIN_SAMPLES gates + serialization)
- `personal_state.py: 752` (PersonalState + bayesian_update + SensorCorrelationTracker + RatioStats + DistributionPosterior + aggregate_multi_source + personal_threshold + median_person prior loader)
- `horizon.py: 602` (CognitiveState + state machine + maturity drift + temperature_nand + delegations к rgk)
- `user_state.py: 487` (shim — TD #7)
- остальные 1262 LOC (ema, modes, precision_map, user_state_map, user_dynamics, distinct, __init__)

---

### Subsystem audit: transfer/ + capacity/ + sensors/ (2026-05-03 +2)

7-step subsystem audit per `audit-playbook.md` § Subsystem audit (inventory → docs cross-ref → per-row rubric). 2461 LOC across 3 subsystems (transfer 743, capacity 569, sensors 1149).

**Inventory clean:** pyflakes 0 across all 3. Legacy/shim/backward-compat patterns: transfer 1 mention, capacity 3 mentions, sensors 2 mentions.

**Per-row rubric findings:**
- **TD #36** capacity/cognitive_load.py — `compute_capacity_indicators(user)` shim, **Rule 10 violation** — 0 production callers, 7 test callers only. Tests-only existence pattern (same as W10 UserState shim).
- **TD #37** capacity/policy_router.py — 4F variant gate `samples >= 3` inconsistent с RGK `_STRESS_RESPONSE_MIN_SAMPLES = 5`. Subtle silent bug — between 3-4 samples variant applied к anchor-based dominant (untrusted signal).
- **TD #38** sensors/metrics.py — Dead `_simulator` singleton + `get_simulator()` factory (0 callers). Leftover после HRVManager консолидации.
- **TD #39** transfer/ + sensors/stream.py — 3 jsonl writers bypass JsonlStore primitive (Crystal pass 2026-05-01 migrated 6 stores; transfer + stream missed). transfer/ easy migrate; sensors/stream has special downsampling.

**Keep (rubric exception):**
- `sensors/stream.py:42 SOURCE_*` constants string-typed «backward compat» wording — actually **«persisted format contract»** (jsonl events on disk). Keep, comment cleanup.
- `transfer/analogies.py:391 _resonance_score(target_state_key=None)` default — production never passes None, only parametrized tests do. Could drop default, marginal value. Tabled.
- `loop_engine.py:279,281` defensive `hasattr(rgk, "_prev_*")` checks — RGK always initializes these (rgk.py:273-274). Dead defensiveness, marginal value. Tabled.
- `analogies.py:485-489` direct `user.gain.value = ...` mutations look like bypass, но `_UserAxisProjection.value.setter` documented as «transient injection / load_user» path — Rule 9 acceptable.

**Stale docs:** `docs/synchronization.md:169` says «12 вопросов × 5 deficits» — actual is 12 questions distributed across 5 deficit kinds (4 empty + 5 axis + 1 phase + 1 valence + 1 physical = 12). Wording typo, low priority.

**TDs added:** #36-39 (4 new). **Magic-number / inline-formula / direct-mutation / bespoke-Signal-producer** categories — clean across все 3 subsystems.

**LOC reference:**
- `transfer/`: 743 LOC (analogies 525 + refine 180 + __init__ 38)
- `capacity/`: 569 LOC (loop_engine 319 + policy_router 118 + cognitive_load 71 + __init__ 61)
- `sensors/`: 1149 LOC (manager 295 + stream 290 + polar_reader 276 + metrics 272 + __init__ 16)

---

### 14-vector duplicate-detection scan, second pass (2026-05-03 +1)

Run после первого pass'а (TDs #18-30). Voltage 14 vectors из `audit-playbook.md § Duplicate-detection scan`. Goal: find drift not yet covered.

**Vector counts:**
- Vector 1 (computed observables): `project()` 7 domains, single source per (sync_error / named_state / capacity / precision_profile / activity_zone / hrv_surprise / frequency_regime). Clean.
- Vector 2 (state storage dual): EMA registry 11 (chem×2 + aux×3 + observables) vs PersonalState posteriors 9 (8 axes + category_default). TD #19 covers aux gap; chem migration clean.
- Vector 3 (calibration loops): 3 active loops — B4 activation channel (per-tick proportional to sync_err_slow), LoopCalibration (Welford per-loop), category posteriors (per-(cat, bucket) overrun stats + estimation ratio Welford log-space). Disjoint scopes. Clean.
- Vector 4 (singletons): 4 lock-free — `_GLOBAL_RGK`, `_global_state` (CognitiveState), `_global_user` (UserState shim), `_global_state_graph` (но last имеет `_lock`). TD #21 deepened.
- Vector 5 (dual feed): TD #18 (nand double update_neurochem) + TD #19 (aux axes) cover. No new patterns.
- Vector 6 (cross-module fn name dups): top — 16× `__init__` (intentional), 9× `to_dict` (serialization), 6× `_read_all`/`_append` (JsonlStore pattern), 5× `update`. Activity_magnitude/hrv_* 3-4× — UserState shim delegations (W10), не drift. Resonator vs _UserSubstrateProjection identical methods (`vector`/`balance`/`update_mode`) → **NEW TD #31**.
- Vector 7 (inline formulas): clamp01 inline 87× (down from 95 — TD #22 still applies). Sigmoid `1/(1+exp(-x))` 3× в rgk.py (1073 inline + 1583 + 1805 `_sig` definitions) — TD #23 still applies.
- Vector 8 (constants): `0.66` pressure threshold scattered 9+ sites + `0.33` companion → **NEW TD #32**. `stable_threshold=0.8` 4× (TD #25) + `threshold=0.91` vs `neural_threshold` setting (TD #26).
- Vector 9 (dead constants): `Decays.CHECKIN_STRESS` + `Decays.CHECKIN_FOCUS` 0 consumers after Slice 0g checkin → posterior migration → **NEW TD #33**. USER_VALENCE_FEEDBACK (TD #27) confirmed.
- Vector 10 (settings): 20 keys all consumed ≥2× — clean.
- Vector 11 (endpoints): 117 declared vs 110 fetched. After Forgotten-to-wire/Lab-page filter — `/briefings/yesterday` (GET) actually dead (data inline via process layer; no fetch) → **NEW TD #34**. `/assist/recall` + `/tasks/backlog-for-day` registered no fetch — Forgotten-to-wire candidates (not blocking).
- Vector 12 (frontend dups): assistant.js 6315 LOC (was 5445 pre-todo-20). `_briefActionHtml` 3× confirmed (TD #24). `_esc` single source. Charts inline `yOf`/`fmt` 5×/4× — low-value local helpers (tabled, not TD).
- Vector 13 (signal kinds): 16 distinct types in detectors.py, всё unique. analogy_probe ×5 (TD #20) + overload cluster (TD #28) cover overlaps.
- Vector 14 (threading): 8 lock primitives (chat_history, io_state, graph_logic, state_graph, cognitive_loop ×2, signals, sensors_manager + sensors_stream). **`src/substrate/` имеет 0 lock primitives** + JsonlStore docstring «не thread-safe» без enforcement → TD #21 deepened (CognitiveState + UserState + JsonlStore added).

**Cross-check first-pass dimensions** (sanity что second pass не shallower):
- ✅ **EMA count:** 13 real (5 system chem + 3 aux + 1 u_exp + 1 conflict + 1 imbalance + 2 sync) + 2 dict-based (u_exp_tod ×4 ToD, hrv_base_tod ×4 ToD) + 2 VectorEMA (u_exp_vec, s_exp_vec). Дистрибуция unchanged с todo-19/20.
- ✅ **Detector count:** 23 `def detect_*` функций (21 Signal emitters + 2 surprise helpers — `detect_hrv_surprise`/`detect_user_surprise` returning dict, не Signal). Unchanged с todo-20 (5th observation trigger `regular_activity` добавлен внутри `detect_observation_suggestions` Iterable, не как top-level).
- ✅ **HTTP single source:** все callers `api_get_embedding`/`api_chat_completion` импортируют из `src/llm/api_backend.py`. Confirmed via grep `import requests|api_chat|api_get_embedding` outside api_backend — все imports, не raw HTTP. Clean.
- ✅ **CATEGORIES:** single source `src/storage/user_profile.py:26 = ("food", "work", "health", "social", "learning")`, imported в `routes/profile.py` + `process/detectors.py:1097`. Clean.
- ✅ **`cosine_similarity`:** single source `src/substrate/distinct.py`, imported в `io/routes/graph.py`, `memory/graph_logic.py`, `memory/solved_archive.py`, `process/night_cycle.py` (4× imports — dropped с 6× первой pass'a, кто-то inlined видимо). Clean.
- ✅ **`_briefItemsHtml`:** confirmed single (assistant.js:3857). `_esc` single (assistant.js:1030).
- ✅ **LLM prompts split:** central `src/llm/prompts.py` + domain-specific (`task_power.py` + `yesterday_summary.py` added в todo-20) + process-level (`intent_router`, `sentiment`, `suggestions`). Split clean — different purposes, no cross-domain leak.
- ⚠️  **`/no_think\n` prefix:** **79× across 16 files** (was 20+ first pass, «not blocking»). 4× growth — elevated до **NEW TD #35** (was tabled). Threshold для elevation: maintenance burden > consolidation cost.

**TDs added:** #31 (Resonator/Projection method duplication), #32 (0.66/0.33 magic), #33 (Decays CHECKIN_STRESS/FOCUS dead), #34 (`/briefings/yesterday` GET dead), #35 (`/no_think\n` prefix scattered 79×). **TD #21 deepened** (substrate singleton scope + JsonlStore unenforced lock).

**No new findings:** vectors 3, 5, 10, 13. Previous pass already covered these (no drift since).

**Pyramid снижается:** первая pass (todo-20 +1) дал 13 TDs (#18-30); second pass — 5 TDs + 1 deepening. Baseline establishing — следующий pass через 1-2 мес use ожидает ≤2-3 new findings.

---

### Substrate + utility audit log (2026-05-03)

Substrate scan на duplicate/overlap. Findings recorded:
- **Clean:** sync_error compute (single via `compute_sync_error(rgk)` + 2 EMAs different windows); named_state (single via `nearest_named_state`); capacity_pressure (single via `rgk.project("capacity")`); precision_profile vs named_state (разные axes); singletons CognitiveState/RGK shared; calibration channels (B4 + LoopCal + category_*) — разные scopes; JsonlStore single primitive used 6 stores; HTTP single source (api_backend); `_briefItemsHtml` extracted single; `_esc` single source.
- **TDs added:** #18 (nand double update_neurochem), #19 (aux axes dual storage EMA+posterior — incomplete Slice 0g migration), #20 (5 probe detectors overlap potential), #21 (thread safety RGK), #22 (clamp01 dup × 3 + 95 inline), #23 (`_sig` 2× в одном файле), #24 (`_briefActionHtml` 3×), #25 (`stable_threshold=0.8` 4× hardcoded), #26 (`threshold=0.91` hardcoded vs `neural_threshold` setting inconsistent), #27 (`USER_VALENCE_FEEDBACK` dead + `USER_DOPAMINE_FEEDBACK` misnamed).
- **Endpoints:** 117 declared, 101 fetched. Diff включает Lab page-only (graph/horizon-feedback, render-node, etc.), Forgotten-to-wire (patterns viewer, sensor lab, etc.) — intentional, not dead.
- **Settings:** все 20 keys consumed ≥2× — no dead settings.
- **CATEGORIES** — single source `user_profile.py:26`, imported в 2 routes. Clean.
- **`cosine_similarity`** — single source `substrate/distinct.py`, used 6× через imports. Clean.
- **15 EMAs в RGK**: 5×2 chem + 3 aux + 4 predictive + 1 system self + 4 pressure. All designed для разных purposes.
- **22 detectors** в detectors.py — trigger-overlap audit (vector #13) дал TDs #20 (probe overlap confirmed) + #28 (overload cluster overlap). Surprise channels (`detect_user_surprise` wraps `detect_hrv_surprise`) clean — composition не overlap.
- **action_kind taxonomy:** signals via `cognitive_loop._emit_alert` маппят `action_kind=sig.type` (1:1). 17+ distinct action_kinds. Classification sets (`PUSH_KINDS`/`BRIDGE_KINDS`) — 2 silent bugs (TD #29: `dmn_deep_research` ≠ `dmn_deep` mismatch — bridges drop из briefings; TD #30: PUSH_KINDS dead entries `"alert"` + `"scout"` — counter-wave penalty не работает на эти).
- **LLM prompts:** central `src/llm/prompts.py` (chat thinking modes) + domain-specific (task_power / yesterday_summary / intent_router / sentiment / suggestions). Split clean — different purposes. Minor pattern: `/no_think\n` prefix repeated ~20+ usages — could extract `_NO_THINK = "/no_think\n"` const. Not blocking.
- **30k LOC scan** показал большинство abstractions clean (single source). Real duplicates — utility helpers (clamp), local `_sig`, frontend handlers (`_briefActionHtml`), constant scattering (`stable_threshold` / `threshold=0.91`). Все cleanable но не блокирующие.
