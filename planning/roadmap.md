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
| ~~1~~ | ~~**Resonance EN i18n**~~ — **decision 2026-05-04 (todo-20):** defer до B2C use case (single-user RU production). Когда EN second user materializes — добавить per-feature. См. Decisions table «EN i18n strategy». | ~~RU-only probes/labels/prompts~~ | ⏸ deferred |
| 2 | **Resonance refine examples narrow source** — `pull_resonance_examples` читает только `analogies_log.jsonl` (accepted answers) | `src/transfer/refine.py` | Расширить до broader user-style sample: workspace nodes `actor='user'` + accepted feedback context. ~30-60 мин. |
| 3 | **Resonance embedding sync API call** — `_resonance_score` делает `api_get_embedding` на каждый user submit (~2-3s latency) | `src/transfer/analogies.py` apply_response | Async: показать accepted state immediately, blend chem в background. ~1-2ч. Не блокер пока latency приемлима. |
| ~~4~~ | ~~**Precision anchors chem-only approximation**~~ — **decision 2026-05-04 (todo-20):** accept текущую chem-only approximation до 2-4 нед observables data baseline. Explicit observables (`time_in_dmn_vs_tpn`, `surprise_amplitude_at_novel`, `recovery_time_after_trigger`) добавлять после sustained data — иначе noise dominates. См. Decisions table. | ~~`src/substrate/precision_map.py`~~ | ⏸ deferred |
| ~~5~~ | ~~**Adaptive RMSSD baseline**~~ — **decision 2026-05-04 (todo-20):** defer — pattern arrives с TD #19 closure (`_AuxAxisProjection` для valence/agency/burnout) + TD #21 (substrate thread safety). Personal baseline `personal["hyst"]` posterior уже substrate-level — hrv_to_baddle_state будет читать через PersonalState когда aux axes полностью migrated. См. Decisions table. | ~~`src/sensors/manager.py`~~ | ⏸ deferred (chained to #19+#21) |
| ~~6~~ | ~~**Финальный коллапс — повторы**~~ — **decision 2026-05-04 (todo-20):** accept current quality для daily use. Pattern не блокирует workflow; LLM diversity tuning откладывается до user complaint или sustained low-quality observation. См. Decisions table. | ~~`src/process/assistant_exec.py`~~ | ⏸ deferred |
| 7 | **`UserState → sensor stream` migration** — `update_from_hrv` использует legacy путь | `src/substrate/user_state.py`, ~15 call-sites | Мигрировать на `stream.latest_hrv_aggregate()` + `stream.recent_activity()`. Блокирует реальные адаптеры. ~3-4ч. |
| 8 | **Один чат** — убрать legacy entry, оставить единый chat UI | `static/js/assistant.js` + `templates/index.html` | Дублирующая навигация копит cognitive overhead. ~2ч. |
| ~~9~~ | ~~**Демо-режим / Lab dummy data**~~ — closed 2026-05-03 — `src/storage/seed.py` → `defaults.py` (только DEFAULT_ROLES/TEMPLATES). Удалены `seed_demo` / `wipe_all_runtime` / `reset_and_seed` / `should_auto_seed`, auto-seed bootstrap в `ui.py`, `/demo/reload` endpoint, `reloadDemo()` JS, «Загрузить DEMO» button. `/data/reset` остаётся (production reset, не demo). | ~~grep по `demo`~~ | ✅ done |
| 10 | **Карточки в едином стиле** — прямые `appendChild` без единого роута/контракта | `static/js/assistant.js` cards | Единый renderer + endpoint contract. Связано с W17. ~2-3ч. |
| ~~11~~ | ~~**Тесты с LLM а не на моках**~~ — **decision 2026-05-04 (todo-20):** mocks adequate для current development pace. Real-LM integration tests медленные, добавляются opportunistically когда mock-coverage gap revealed. Polar BLE adapter уже даёт реальный sensor feedback. См. Decisions table. | ~~`tests/`~~ | ⏸ deferred |
| ~~12~~ | ~~**Описание REM где?**~~ — **decision 2026-05-04 (todo-20):** keep documentation inline в `night_cycle.py` docstrings (где код); separate `docs/rem-cycle.md` not needed — phases уже described в module docstring + comments. См. Decisions table. | ~~`docs/`~~ | ⏸ deferred (decision: inline) |
| ~~13~~ | ~~**Конус — работает ли auto-сужение/расширение?**~~ — closed 2026-05-03. Audit: cone-viz читает `precision` из CognitiveState; auto-update logic существует (`horizon.update(surprise) → precision -= alpha × PE`), но `horizon.update()` вызывался **только** в `nand.tick_nand` через `_horizon_feedback` flag — а это только Lab autorun (graph.js). Chat path (main usage) feedback не давал → cone-viz статичен на initial 0.4. **Fix:** `cognitive_loop._check_horizon_precision_feedback` (5min throttle) feed `sync_error → horizon.update(surprise)`. Cone-viz теперь живёт в обычной работе. | ~~`src/api_backend.py` aperture, `loop_engine.py` cone~~ | ✅ done |
| ~~14~~ | ~~**Конус не подключён?**~~ — closed (часть #13). Frontend wiring был корректен — backend feedback гэп. | ~~`src/io/state.py`, `static/js/cone_live.js`~~ | ✅ done |
| ~~15~~ | ~~**2 папки графа**~~ — **decision 2026-05-04 (todo-20):** defer — связан с Open Q #4 (Lab-scratch). Ждём 1-2 мес daily-use данные чтобы понять реальную потребность separate scratch graph. См. Decisions table. | ~~`src/memory/graph_logic.py`~~ | ⏸ deferred (chained to Open Q #4) |
| ~~16~~ | ~~**Поехала вёрстка утренних брифингов**~~ — closed 2026-05-03. Audit показал что overall layout OK; найден один issue — task-warning chip включал full reason text (309px vs ~110px у других = chip-row breaking). Fix: short label `text[:28]` + `tooltip` field для full reason on hover. CSS `.brief-item { max-width: 220px; ellipsis }` defensive net против будущих overflow. | ~~`static/js/assistant.js` brief render~~ | ✅ done |
| 17 | **Коллапсы хранить без промежуточных** — если synthesize плохой, intermediate frames всё равно участвуют | `src/process/assistant_exec.py` | После collapse — drop intermediate, keep только final. ~1-2ч. |
| 18 | **`nand.tick_nand` двойной `update_neurochem`** — possibly subtle bug | `src/process/nand.py:506-507` | `get_global_state().update_neurochem(**signals)` + `horizon.update_neurochem(**signals)` — но local horizon создан через `CognitiveState.from_dict` который получает **тот же singleton RGK** → s_graph + p_conflict fed twice per tick → sigmoids saturate faster, sync_fast/slow accumulate с double rate. Investigate: либо это bug (нужен один call), либо local horizon должен иметь **separate RGK clone** (которого нет). ~1-2ч trace + fix. |
| 19 | **Aux axes dual storage / incomplete Slice 0g migration** — `valence`/`agency`/`burnout` имеют **двойной канал записи**: в одних event handlers одновременно `self.<axis>.feed(v)` (EMA) **и** `update_personal({sensor: v})` (posterior). Slice 0g (todo-19) мигрировал user chem axes на `_UserAxisProjection` (reads posterior mean), но aux axes **остались half-migrated**: posteriors fed но почти не read (только burnout в `personal_threshold` для capacity). | `src/substrate/rgk.py:279-281` (EMA), `:813-916` (двойные writes), `:1825-1828` (single posterior reader) | Three options: (a) drop aux PersonalState posteriors (lose burnout personal_threshold), (b) **consume posteriors через `_AuxAxisProjection`** как chem axes (continue Slice 0g pattern; single write через `update_personal`; reads `posterior.mean`), (c) document as intentional dual (EMA fast dynamics + posterior personal baseline). Recommended (b) — closure pattern. ~2-3ч (projection class + migrate consumers + tests). |
| 20 | **5 probe detectors confirmed overlap** — все emit `type="analogy_probe"` через shared `_build_analogy_signal()`. dedup_key per `deficit_kind` (разный per detector) → cross-detector dedup НЕ работает. Trigger conditions: empty_state (no goals+empty profile), axis_mismatch (wave.max>0.4), phase_mismatch (2+ axes phase mismatch), valence_drift (valence<-0.25), physical_strain (NE>0.7 AND HRV<0.4 AND capacity≥0.66). Conflicts: axis+phase (один axis может trigger оба), valence+physical (стресс triggers оба), empty exclusive обычно. | `src/process/detectors.py:1058-1244` `_build_analogy_signal` + 5 probe detectors | Add session-level probe budget (max 1 probe per N-hour window) либо priority queue (physical_strain > axis > phase > valence > empty). Mark_emitted rate-limit per deficit_kind не coordinate'ит cross-detector. ~1-2ч (priority decorator + tests). |
| 21 | **Thread safety substrate singletons** — `cognitive_loop._loop` (daemon thread) и Flask chat handlers оба пишут в shared `_GLOBAL_RGK` (`update_neurochem`, `update_personal`, etc.) **без lock'a**. Audit 2026-05-03 (todo-20 +1): scope расширен — `_global_state` (CognitiveState `update`/`update_neurochem` mutates `state`/`_pending_state`/wraps RGK) + `_global_user` (UserState shim) **тоже lock-free**. `src/substrate/` имеет 0 threading primitives. JsonlStore docstring явно говорит «Не thread-safe сам по себе — поверх expected file-lock per-module» но ни один module не enforce'ит lock. | `src/substrate/rgk.py` (no lock), `src/substrate/horizon.py` (CognitiveState no lock), `src/substrate/user_state.py` (no lock), `src/storage/jsonl_store.py:30-31` (per-module file-lock unenforced) | PersonalState `update(observations)` обновляет mean+var+evidence — non-atomic. EMA `.feed(v)` менее критично (atomic float ops но non-monotonic decay). Possible race conditions при concurrent updates → corrupted posteriors / state machine transitions. Не observed yet (low contention) но сensible add module-level `_rgk_write_lock = RLock()` + `_state_lock` для CognitiveState transitions. JsonlStore append (`'\n'`-terminated lines) atomic on POSIX/NTFS — partial reads теоретически possible но `_replay()` re-parses каждый раз. ~2-3ч trace + lock policy + stress test (across substrate + storage). |
| 22 | **Clamp01 utility duplication** — 3 functionally identical `_clamp_01` / `_clamp_unit` / `_clamp` (все `max(0, min(1, x))`) + **95 inline copies** `max(0.0, min(1.0, ...))` по всему коду | `src/process/dmn_runners.py:34`, `src/storage/tasks.py:216`, `src/substrate/precision_map.py:107`, плюс 95 inline | Создать `src/utils/clamp.py` с `clamp01(x)` (+ optional `clamp(x, lo, hi)`) → consolidate. Net diff: −100+ LOC, single source, easier to extend (e.g. add NaN handling). ~1-2ч (search/replace + tests). |
| ~~23~~ | ~~**`_sig` defined twice в rgk.py**~~ — closed 2026-05-04 (todo-20). Extracted module-level `_sig(x, gain=6.0)` after `_PE_NORM_SCALE` const. Both inline defs (lines 1583, 1805) dropped. 876 passed. | ~~`src/substrate/rgk.py`~~ | ✅ done |
| 24 | **`_briefActionHtml` defined 3 times в assistant.js** — same logic в трёх places (card_chat restore / morning_briefing restore / renderMorningBriefingCard live) | `static/js/assistant.js:685, 734, 3939` | Extract module-level (как `_briefItemsHtml` сделан single). Net diff: −30 LOC. Связан с W17 frontend split (там попадёт в `cards.js`). ~30мин. |
| ~~25~~ | ~~**Hardcoded `stable_threshold=0.8` replicated**~~ — closed 2026-05-04 (todo-20). Module const `STABLE_THRESHOLD = 0.8` в `nand.py` top — single source. nand.py defaults + dmn_runners.py + assistant_exec.py + solved_archive.py:80 (TD #46) use const. | ~~5 sites~~ | ✅ done |
| ~~26~~ | ~~**`threshold=0.91` hardcoded**~~ — closed 2026-05-04 (todo-20). Module const `NEURAL_THRESHOLD = 0.91` в `nand.py`. All 5 runtime sites use const (nand defaults + night_cycle + dmn_runners + cognitive_loop + graph_logic + io/routes/graph.py 3 places). settings.json:neural_threshold остаётся как runtime override layer (api_backend.py — config layer, не trogan). | ~~5 sites~~ | ✅ done |
| ~~27~~ | ~~**`USER_VALENCE_FEEDBACK` dead + `USER_DOPAMINE_FEEDBACK` misnamed**~~ — closed 2026-05-04 (todo-20). Renamed `Decays.USER_DOPAMINE_FEEDBACK` → `Decays.USER_VALENCE_FEEDBACK` в ema.py (Slice 0g leftover comment добавлен). rgk.py:811 usage обновлён. 876 passed. | ~~`src/substrate/ema.py:85-86`, `src/substrate/rgk.py:811`~~ | ✅ done |
| 28 | **Overload cluster overlap (4 detectors)** — `detect_regime_state` (rest/protect/confess), `detect_capacity_red_state` (pressure≥0.66), `detect_activity_zone` (overload/stress_rest), `detect_low_capacity_heavy` (pressure≥0.66 + heavy goal). Все ловят «overloaded state» с overlapping triggers (high pressure ↔ low HRV ↔ high stress). Different `dedup_key` → все pass workspace. Comment в `capacity_red` line 230-232 ackowledges «оба keys parallel by design» — но без semantic priority может быть **3-4 similar warnings одновременно** при peak. | `src/process/detectors.py:173-356` | Two paths: (a) **state_indicator merge** — один `overloaded_state` signal с rich content (regime+capacity+zone+heavy_goal_hint), вместо 4 раздельных. (b) **Semantic priority queue** в workspace.select — если detected `overloaded_state cluster`, выбрать highest-urgency one, suppress остальные. Предпочтение (a) — user видит **один** consolidated message. ~2-3ч (merge logic + tests + UI confirm). |
| ~~29~~ | ~~**`BRIDGE_KINDS` mismatch — silent bug**~~ — closed 2026-05-04 (todo-20). `BRIDGE_KINDS` `"dmn_deep"` → `"dmn_deep_research"` (matches signal type из dmn_runners.py:107, action_kind=sig.type convention). test_workspace updated. Bridges теперь appear в weekly review / morning briefing. | ~~`src/memory/workspace.py:361-367`~~ | ✅ done |
| ~~30~~ | ~~**`PUSH_KINDS` stale entries**~~ — closed 2026-05-04 (todo-20). Dropped `"alert"` (generic literal, never emitted as signal type), replaced `"scout"` → `"scout_bridge"` (real action_kind from night_cycle.py:294). Comment добавлен про action_kind=sig.type convention. test_workspace updated (использует `sync_seeking` real push kind). Counter-wave penalty теперь работает на реальных action_kinds. | ~~`src/memory/workspace.py:23-33`~~ | ✅ done |
| 31 | **Resonator vs `_UserSubstrateProjection` method duplication — silent drift risk** — `vector()` / `balance()` / `update_mode(perturbation)` defined identically в обоих classes (Resonator reads `.gain.value` EMA, Projection reads `personal[axis].mean` posterior). Same formula `(gain·aperture·plasticity)/(hyst·damping)`. Same THETA_ACT=0.15 / THETA_REC=0.08 class constants. Если balance() formula меняется (e.g. weighted variant) — нужно sync два места. Currently aligned, но silent drift potential. | `src/substrate/rgk.py:91-123` Resonator + `:188-217` _UserSubstrateProjection | Three options: (a) extract module-level `_balance_formula(g, h, ne, ach, gaba)` + `_threta_state_machine(mode, perturbation, theta_act, theta_rec)` — обе class delegate; (b) abstract base class с template methods read_axis() — Resonator reads EMA, Projection reads posterior; (c) document как intentional dual implementation (две data sources require две implementations) + add comment cross-ref. Recommended (a) — pure functions, no inheritance overhead. ~1ч (extract + tests). |
| ~~32~~ | ~~**`0.66` / `0.33` overload pressure thresholds**~~ — closed 2026-05-04 (todo-20). Module consts `OVERLOAD_PRESSURE_HIGH = 0.66` + `OVERLOAD_PRESSURE_LOW = 0.33` в `src/capacity/cognitive_load.py`. All 7+ runtime sites use const (detectors ×3, briefings, task_state_match.state_bucket, io/routes/chat.py). | ~~7+ sites~~ | ✅ done |
| ~~33~~ | ~~**Dead Decays constants `CHECKIN_STRESS` + `CHECKIN_FOCUS`**~~ — closed 2026-05-04 (todo-20). Verified truly dead (Slice 0g+ checkin migration replaced EMA path с update_personal posterior writes — не disconnected). Both dropped, comment добавлен «stranded после Slice 0g+ migration». `CHECKIN_VALENCE = 0.6` оставлен alive (1 consumer rgk.py:934). | ~~`src/substrate/ema.py:102-103`~~ | ✅ done |
| 34 | **`/briefings/yesterday` (GET) endpoint dead — no fetch caller** — endpoint registered (`briefings.py:94`) returns `collect_yesterday_stats()` + `has_data` flag. Frontend grep: 0 fetch вызовов. Stats data computed inline в `process/briefings.py:157` (morning_briefing render path) — endpoint redundant с inline path. Аналог TD #11 паттерна (declared vs consumed): GET endpoint orphan. POST `/briefings/yesterday-summary` (LLM summary) **fetched** at assistant.js:3893 — alive. | `src/io/routes/briefings.py:94-109` GET handler, no callers in `static/js/` | Two paths: (a) drop endpoint — backend uses inline call, GET wrapper unused; (b) **migrate frontend to fetch** — yesterday recap card calls GET для structural stats, POST только для on-demand LLM summary (cleaner separation). Currently morning_briefing card renders stats from server-side composition (yesterday_stats embedded в briefing dict). Recommended (b) если планируется отдельный yesterday detail view; (a) если briefing card достаточен. ~10мин drop / ~30мин wire. |
| 35 | **`/no_think\n` prompt prefix scattered 79× across 16 files** — directive для qwen-style local models суется в каждый LLM prompt как literal `"/no_think\n..."`. Первая audit (todo-20) noted 20+ usages «Not blocking»; growth → 79 (+4× после todo-20 task_power/yesterday_summary additions). Distribution: prompts.py 19, graph.py 11, memory/graph_logic.py 10, intent_router.py 8, chat.py 6, misc.py 4, dmn_runners.py 3, остальные 1-2. Если model behaviour меняется (qwen → next family) либо нужно условно выключить (production deploy non-qwen) — править 79 мест. | `src/llm/prompts.py:*`, `src/io/routes/{chat,graph,misc}.py`, `src/process/{intent_router,dmn_runners,suggestions,sentiment,pump}.py`, `src/memory/graph_logic.py`, `src/storage/{recurring,user_profile}.py`, `src/transfer/refine.py` | Module const `NO_THINK = "/no_think\n"` в `src/llm/prompts.py` или `src/llm/api_backend.py`. Replace via search/replace + smoke test что behaviour неизменно. Bonus: prefix может стать settings-driven (`api_backend.py` add `_settings["no_think_prefix"]` toggle) для модель-агностики. ~30мин replace / ~1ч если settings layer. |
| 36 | **`compute_capacity_indicators(user)` — tests-only shim, Rule 10 violation** — function `src/capacity/cognitive_load.py:66-71` thin shim к `user._rgk.project("capacity")`. Production callers: 0 (только re-export в `capacity/__init__.py:25`). Test callers: 7 (tests/test_capacity.py:80,96,103,112,119,126,133). Существует исключительно для тестов которые принимают UserState facade. Тот же pattern что W10 UserState shim (TD-related). | `src/capacity/cognitive_load.py:66-71` shim, `tests/test_capacity.py:80-133` callers, `src/capacity/__init__.py:25,54` re-exports | Migrate test'ы на `rgk.project("capacity")` напрямую (как production); drop `compute_capacity_indicators` + drop re-export. Связан с W10 UserState shim deletion — оба shim'a существуют только для tests. ~30-60мин (tests rewrite + drop). |
| 37 | **`policy_router.get_policy()` 4F variant gate inconsistent с RGK threshold** — `policy_router.py:104` применяет R2_STRESS_VARIANTS если `behavior_samples >= 3`, но `rgk._STRESS_RESPONSE_MIN_SAMPLES = 5` (rgk.py:634) — это threshold beyond which `4f_dominant` switches от anchor-based projection на behavior-based posterior (rgk.py:1773). Между 3-4 samples: `f4_dominant` ещё anchor-based (chem-only signal), но variant applied → policy variant использует **untrusted** dominant label. Logical inconsistency; comment в policy_router говорит «behavior accumulated» что misleading. | `src/capacity/policy_router.py:101-104`, `src/substrate/rgk.py:634, 1773` | Two paths: (a) raise gate в policy_router до `>= 5` (single source of truth); (b) lower `_STRESS_RESPONSE_MIN_SAMPLES` до 3 (если действительно достаточно — но scientifically нет). Recommended (a) — module-level `STRESS_VARIANT_MIN_SAMPLES = 5` const cross-imported из rgk.py, либо `profile.behavior_samples >= rgk.STRESS_RESPONSE_MIN_SAMPLES`. ~15мин fix + tests. |
| ~~38~~ | ~~**Dead `_simulator` singleton + `get_simulator()` factory в metrics.py**~~ — closed 2026-05-04 (todo-20). Verified 0 callers (only `HRVSimulator` class import используется). Both `_simulator` global + `get_simulator()` factory dropped — −10 LOC. | ~~`src/sensors/metrics.py:264-272`~~ | ✅ done |
| 39 | **transfer/ + sensors/stream.py bypass JsonlStore primitive** — Crystal pass 2026-05-01 migrated 6 storage modules на `JsonlStore` primitive (goals_store/activity_log/tasks/checkins/prime_directive/plans). 3 jsonl writers остались raw: `transfer/analogies.py:315-322 _append_log` + `transfer/refine.py:166-180 log_refinement` + `sensors/stream.py:138-141 raw f.write`. Каждый держит свой `with open(FILE, "a"): f.write(json.dumps + '\n')` + own replay logic (analogies has `_ensure_state_replayed`). Inconsistent с rest of codebase. | `src/transfer/analogies.py:315-322, 204-232`, `src/transfer/refine.py:166-180`, `src/sensors/stream.py:138-141` | (a) **transfer/** migrate easy — обычный append + `JsonlStore.replay(fold_fn)` matches `_ensure_state_replayed` pattern (~1ч). (b) **sensors/stream** trickier — special `RR_DOWNSAMPLE = 10` (writes only every 10th RR). JsonlStore primitive не имеет downsample concept; либо extend primitive (`append(entry, persist_predicate=...)`), либо keep stream raw (document why). Recommended: migrate transfer/ now, leave stream/ documented как special case. ~1-2ч transfer + ~30мин stream documentation. |
| ~~40~~ | ~~**`_SYS_DECAYS` inconsistent**~~ — closed 2026-05-04 (todo-20). Added `Decays.NEURO_PLASTICITY = 0.9` + `Decays.NEURO_DAMPING = 0.95`. `_SYS_DECAYS` (rgk.py:130-131) использует named consts. | ~~`src/substrate/rgk.py:126-132`~~ | ✅ done |
| ~~41~~ | ~~**`tau_in=0.3` / `tau_out=0.7` scattered 4 sites**~~ — closed 2026-05-04 (todo-20). Module consts `DEFAULT_TAU_IN = 0.3` + `DEFAULT_TAU_OUT = 0.7` в `distinct.py`. `distinct_decision` default + `CognitiveState.__init__` + `_classify_zones` + assistant_exec.py:1085 fallback все используют const. | ~~4 sites~~ | ✅ done |
| ~~42~~ | ~~**Dead defensive `hasattr` / `getattr` checks для always-initialized attrs**~~ — closed 2026-05-04 (todo-20). Все 5 sites cleaned (4 subsystems): loop_engine.py + horizon.py + bookkeeping.py + detectors.py + briefings.py. Replaced с direct access; comments добавлены про где attr initialized. Net diff: −10 LOC. | ~~5 sites in 4 subsystems~~ | ✅ done |
| ~~44~~ | ~~**`strength < 0.1` magic threshold в `_check_user_surprise`**~~ — closed 2026-05-04 (todo-20). Module const `USER_SURPRISE_NOISE_FLOOR = 0.1` в bookkeeping.py top. | ~~`src/process/bookkeeping.py:307-313`~~ | ✅ done |
| ~~48~~ | ~~**Dead legacy formats в `/graph/sync` + `/graph/think`**~~ — closed 2026-05-04 (todo-20). Verified 0 emitters frontend (static/js/graph.js всегда node-object format). Dropped: graph.py:131-132 string list branch + graph.py:475-491 parallel-array branch. `_make_node` import removed. Net diff: −25 LOC. | ~~`src/io/routes/graph.py`~~ | ✅ done |
| ~~43~~ | ~~**Physical state detection magic numbers (3 thresholds)**~~ — closed 2026-05-04 (todo-20). Module consts `HRV_COHERENCE_CRITICAL = 0.25`, `HRV_COHERENCE_STRAIN_GATE = 0.4`, `NE_STRAIN_GATE = 0.7` в `detectors.py` top. All 3 sites use const. | ~~`src/process/detectors.py:152, 1226, 1229`~~ | ✅ done |
| 44 | **`strength < 0.1` magic threshold в `_check_user_surprise`** — [bookkeeping.py:312](src/process/bookkeeping.py:312) drops sub-noise user_surprise observations. Comment explains rationale «sub-noise level <0.1 skip — нет смысла записывать silent observations». But threshold itself hardcoded vs other strength checks использующих named consts (`stable_threshold` etc.). Per Slice 7 rubric continuous gate должен быть calibratable. | `src/process/bookkeeping.py:307-313` | Module const `USER_SURPRISE_NOISE_FLOOR = 0.1` в `bookkeeping.py` или `cognitive_loop.py` (где другие user_surprise constants live). Bonus: makes calibratable later если silent-observation data shows different floor. ~10мин. |
| ~~45~~ | ~~**`graph_store.save_graph` non-atomic write**~~ — closed 2026-05-04 (todo-20). Both `save_graph` and `_touch_meta` now use atomic `.tmp` → `tmp.replace()` pattern (same что `io/state.py:_save_state`). Docstring updated с rationale «protection from corrupted файла при process kill mid-write». solved_archive.py:99 не trogan (unique filename per snapshot — no race risk). 876 passed + 1 known-flaky (`test_weekly_recurring_progress` — Monday boundary, pre-existing). | ~~`src/memory/graph_store.py`~~ | ✅ done |
| ~~46~~ | ~~**`confidence >= 0.8` inline в `solved_archive.py:80`**~~ — closed 2026-05-04 (todo-20). `STABLE_THRESHOLD` import из nand.py — single source с TD #25. | ~~`src/memory/solved_archive.py:80`~~ | ✅ done |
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
| Scout/bridges commit path | **Immediate `record_committed`** для scout / dmn_bridge / dmn_deep_research. Accumulate=True path — speculative. | Bridges станут потоком (background scout каждые 5 мин с регулярными hits) → переключить на accumulating. |
| EN i18n strategy (TD #1) | **Defer до B2C** — single-user RU production. Probe questions / briefing axis labels / refine prompts остаются RU-only. | Second EN user materializes → добавить per-feature (analogies QUESTIONS, _AXIS_LABELS_EN, refine_prompts). Не делаем целиком наперёд. |
| Precision anchors approximation (TD #4) | **Accept chem-only до 2-4 нед observables data** — explicit signatures (`time_in_dmn_vs_tpn`, `surprise_amplitude_at_novel`, `recovery_time_after_trigger`) добавляются после sustained baseline иначе noise dominates. | 2-4 нед daily-use accumulated + chem proximity profile показывает stable patterns → add observables hooks (`cognitive_loop._check_dmn` + surprise detector). |
| Adaptive RMSSD baseline (TD #5) | **Defer — chained to TD #19 + #21** (aux axes Slice 0g+ migration + substrate thread safety). Pattern arrives с `_AuxAxisProjection`: hrv_to_baddle_state читает через `personal["hyst"]` posterior. | TD #19 closed (aux axes migrated) → migrate hrv_to_baddle_state на posterior reads. |
| Final collapse дубли (TD #6) | **Accept current quality** для daily use — LLM diversity tuning (temperature/diversity_min/seed) defer until sustained low-quality observation OR user complaint. | User flags «карточки повторяются» в feedback OR embedding-similarity logs показывают consistent >0.85 в финальных synthesize frames. |
| LLM integration tests (TD #11) | **Mocks adequate** для current development pace. Real-LM tests slow (~30-60s each), opportunistic only когда mock-coverage gap revealed. | Mock-only test miss настоящий LLM regression (e.g. prompt format change, model behavior shift) → add integration fixture для тех specific paths. Polar BLE adapter уже даёт real sensor feedback. |
| REM cycle docs (TD #12) | **Inline в `night_cycle.py` docstrings**, separate `docs/rem-cycle.md` не нужен — phases described в module docstring + per-phase comments. | Если REM cycle станет независимой фичей с external integration (e.g. dream content export) — выделить spec doc. |
| Lab vs main graph (TD #15) | **Defer — chained to Open Q #4 (Lab-scratch).** Ждём 1-2 мес daily-use данные чтобы понять реальную потребность separate scratch graph (vs current single graph + scope flag). | 1-2 мес daily-use показывают что Lab experiments mess'ат main graph (orphan thoughts, unwanted clusters) → implement Lab-scratch (variant A/B/C из Open Q #4). |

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

## 🗂 Audit history (condensed)

Историческая запись audit pass'ов 2026-05-03 — full project sweep перед closure phase. Specific findings перенесены в TD rows (#18-#49); inventory tables здесь не дублируются.

| Pass | Дата | Methodology | TDs added | Closure rate |
|---|---|---|---|---|
| Substrate + utility (30k LOC) | 2026-05-03 (todo-20) | Cross-cutting duplicate-detection scan | #18-30 (13 TDs) | 1st pass — full new inventory |
| 14-vector second pass | 2026-05-03 +1 | Re-run methodology + cross-check 1st pass dimensions | #31-35 + TD #21 deepened (5 TDs) | Pyramid drop confirmed (drift минимальный после Crystal Pass 2026-05-01) |
| transfer/ + capacity/ + sensors/ | 2026-05-03 +2 | 7-step subsystem audit per audit-playbook | #36-39 (4 TDs) | 2461 LOC, pyflakes 0 |
| substrate/ | 2026-05-03 +3 | Subsystem audit | #40-42 (3 TDs) | 5122 LOC, pyflakes 0 |
| process/ | 2026-05-03 +4 | Subsystem audit | #43-44 + TD #42 ext (2 TDs) | 11013 LOC (largest), pyflakes 0 |
| memory/ | 2026-05-03 +5 | Subsystem audit | #45-46 (2 TDs) | 3347 LOC, pyflakes 0 |
| storage/ | 2026-05-03 +6 | Subsystem audit | #47 (1 TD) | 3971 LOC, pyflakes 0 — самый чистый |
| io/ + chat/ | 2026-05-03 +7 | Subsystem audit | #48-49 + TD #42 ext + TD #26 ext (2 TDs) | 6457 LOC, pyflakes 0 |

**Pyramid drops:** 1st pass 13 → 2nd 5 → subsystems 4-3-2-2-1-2. Project mature — большинство findings = mechanical cleanup (constants, dead code, defensive checks) не architectural drift.

**Total project scan:** 32371 LOC across 8 subsystems, 32 active TDs at peak. Pyflakes 0 baseline везде.

**Per-pass detail** доступен через `git log --oneline --grep="subsystem audit"` (each commit содержит per-row rationale + per-rubric exceptions per category).

---
