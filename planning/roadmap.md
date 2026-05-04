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

**Closed history:** 33 TDs закрыто/deferred за todo-20 (см. `git log --grep="TD #"` для per-TD rationale). Below — только active items.

| #   | Угол | Где | Plan |
| --- | --- | --- | --- |
| 2 | **Resonance refine examples narrow source** — `pull_resonance_examples` читает только `analogies_log.jsonl` (accepted answers) | `src/transfer/refine.py` | Расширить до broader user-style sample: workspace nodes `actor='user'` + accepted feedback context. ~30-60 мин. |
| 3 | **Resonance embedding sync API call** — `_resonance_score` делает `api_get_embedding` на каждый user submit (~2-3s latency) | `src/transfer/analogies.py` apply_response | Async: показать accepted state immediately, blend chem в background. ~1-2ч. |
| 7 | **`UserState → sensor stream` migration** — `update_from_hrv` использует legacy путь | `src/substrate/user_state.py`, ~15 call-sites | Мигрировать на `stream.latest_hrv_aggregate()` + `stream.recent_activity()`. Блокирует реальные адаптеры. ~3-4ч. |
| 8 | **Один чат** — убрать legacy entry, оставить единый chat UI | `static/js/assistant.js` + `templates/index.html` | Дублирующая навигация. ~2ч. |
| 10 | **Карточки в едином стиле** — прямые `appendChild` без единого роута/контракта | `static/js/assistant.js` cards | Единый renderer + endpoint contract. Связано с W17. ~2-3ч. |
| 17 | **Коллапсы хранить без промежуточных** — если synthesize плохой, intermediate frames всё равно участвуют | `src/process/assistant_exec.py` | После collapse — drop intermediate, keep только final. ~1-2ч. |
| 18 | **`nand.tick_nand` двойной `update_neurochem`** — possibly subtle bug | `src/process/nand.py:506-507` | `get_global_state().update_neurochem(**signals)` + `horizon.update_neurochem(**signals)` — но local horizon создан через `CognitiveState.from_dict` который получает **тот же singleton RGK** → s_graph + p_conflict fed twice per tick. Investigate: либо bug (нужен один call), либо local horizon должен иметь **separate RGK clone**. ~1-2ч. |
| 19 | **Aux axes dual storage / incomplete Slice 0g migration** — `valence`/`agency`/`burnout` имеют **двойной канал записи** (EMA + posterior). Slice 0g мигрировал chem axes на `_UserAxisProjection`, но aux axes **остались half-migrated**: posteriors fed но почти не read (только burnout в `personal_threshold`). | `src/substrate/rgk.py:279-281, :813-916, :1825-1828` | Three options: (a) drop aux posteriors, (b) **consume через `_AuxAxisProjection`** (Slice 0g pattern), (c) document as intentional dual. Recommended (b). ~2-3ч. |
| 20 | **5 probe detectors confirmed overlap** — все emit `type="analogy_probe"`. dedup_key per `deficit_kind` → cross-detector dedup НЕ работает. Conflicts: axis+phase, valence+physical. | `src/process/detectors.py:1058-1244` | Session-level probe budget (max 1 probe per N-hour) либо priority queue (physical_strain > axis > phase > valence > empty). ~1-2ч. |
| 21 | **Thread safety substrate singletons** — `_GLOBAL_RGK` + `_global_state` (CognitiveState) + `_global_user` (UserState) lock-free; daemon thread + Flask handlers concurrent writes. JsonlStore docstring «не thread-safe» без enforcement. PersonalState `update()` non-atomic → corrupted posteriors potential. | `src/substrate/{rgk,horizon,user_state}.py` (no locks), `src/storage/jsonl_store.py:30-31` | Module-level `_rgk_write_lock = RLock()` + `_state_lock` для CognitiveState. ~2-3ч. |
| 24 | **`_briefActionHtml` defined 3 times в assistant.js** — same logic в трёх places (card_chat restore / morning_briefing restore / live render) | `static/js/assistant.js:685, 734, 3939` | Extract module-level (как `_briefItemsHtml`). −30 LOC. Связан с W17 frontend split. ~30мин. |
| 28 | **Overload cluster overlap (4 detectors)** — `regime_state` + `capacity_red` + `activity_zone` + `low_capacity_heavy` — все ловят «overloaded state» с overlapping triggers. 3-4 similar warnings одновременно при peak. | `src/process/detectors.py:173-356` | (a) **state_indicator merge** — один `overloaded_state` rich signal вместо 4. (b) Priority queue в workspace.select. Recommended (a). ~2-3ч. |
| 31 | **Resonator vs `_UserSubstrateProjection` method duplication — silent drift risk** — `vector()` / `balance()` / `update_mode()` defined identically в обоих classes. Same THETA constants. Если formula меняется — нужно sync. | `src/substrate/rgk.py:91-123` Resonator + `:188-217` _UserSubstrateProjection | Extract module-level pure functions `_balance_formula` + `_update_mode_machine`; обе class delegate. ~1ч. |
| 36 | **`compute_capacity_indicators(user)` — tests-only shim** — production callers 0, test callers 7. Существует только для тестов. Тот же pattern что W10 UserState shim. | `src/capacity/cognitive_load.py:66-71`, `tests/test_capacity.py` | Migrate tests на `rgk.project("capacity")` directly + drop shim. Связан с W10. ~30-60мин. |
| 37 | **`policy_router.get_policy()` 4F variant gate inconsistent с RGK threshold** — `policy_router.py:104` applies variant если `behavior_samples >= 3`, но `_STRESS_RESPONSE_MIN_SAMPLES = 5` — между 3-4 variant uses **untrusted** anchor-based dominant. | `src/capacity/policy_router.py:101-104`, `src/substrate/rgk.py:634, 1773` | Raise gate до `>= 5` (single source). Module-level `STRESS_VARIANT_MIN_SAMPLES = 5` cross-imported. ~15мин. |
| 49 | **`_CATEGORY_KEYWORDS` (io/state.py) vs `_CATEGORY_HINTS` (storage/activity_log.py) duplicate keyword tables** — ~50% overlap, different use cases (chat intent vs activity event). Maintenance burden: add food keyword → дублировать. | `src/io/state.py:35-46`, `src/storage/activity_log.py:38-52` | (a) **shared base + per-context add-ons** — `BASE_CATEGORY_KEYWORDS` + `CHAT_*` + `ACTIVITY_*`. (b) keep separate. Recommended (a). ~1ч. |

---

## 🎯 Remaining closure groups

**Closed history (todo-20):** Phase 0 (TD #45 atomic save), Phase A (9 mechanical drops), Phase B (7 magic-number consolidation), Phase E (7 deferred decisions), Phase C partial (#22 clamp01, #34 yesterday endpoint, #35 no_think const, #39 transfer JsonlStore, #47 docs). Total **24 TDs out of active**. См. `git log --grep="TD #"` для per-TD rationale.

### 🔵 Phase D — Architectural (~6-10ч, отдельные sessions)

Не bundle-able — каждое имеет concept boundary, requires real thinking.

| TD | Title | Effort |
| --- | --- | --- |
| **#18** | nand.tick_nand двойной update_neurochem — root cause analysis | ~1-2ч |
| **#19** | Aux axes (valence/agency/burnout) incomplete Slice 0g+ — extend `_AuxAxisProjection` | ~2-3ч |
| **#20** | 5 probe detectors overlap — session budget или priority queue | ~1-2ч |
| **#21** | Substrate thread safety — `_rgk_write_lock = RLock()` на mutators | ~2-3ч |
| **#28** | Overload cluster merge → один rich Signal (4 detectors → 1) | ~2-3ч |
| **#31** | Resonator vs `_UserSubstrateProjection` method dup — extract pure functions | ~1ч |
| **#36** | `compute_capacity_indicators` shim — migrate tests + drop | ~30-60мин |
| **#37** | policy_router 4F variant gate threshold inconsistency | ~15мин |

### 🟣 Phase F — Backlog (separate sessions)

| TD | Status |
| --- | --- |
| **#2** | Resonance refine examples narrow source — extend pull broader |
| **#3** | Resonance embedding sync API call — async refactor |
| **#7** | UserState shim deletion (W10) — ~3-4ч test rewrite |
| **#8** | Один чат — UI cleanup, ~2ч |
| **#10** | Cards единый стиль — связан с W17 split |
| **#17** | Drop intermediate frames в collapse |
| **#24** | `_briefActionHtml` 3× → single (W17 split) ~30мин |
| **#49** | _CATEGORY_KEYWORDS ↔ _CATEGORY_HINTS shared base ~1ч |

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

| Pass | Дата | Methodology | TDs added |
|---|---|---|---|
| Substrate + utility (30k LOC) | 2026-05-03 (todo-20) | Cross-cutting duplicate-detection scan | #18-30 (13 TDs) |
| 14-vector second pass | 2026-05-03 +1 | Re-run + cross-check dimensions | #31-35 + TD #21 deepened |
| transfer/ + capacity/ + sensors/ | 2026-05-03 +2 | 7-step subsystem audit | #36-39 |
| substrate/ | 2026-05-03 +3 | Subsystem audit | #40-42 |
| process/ | 2026-05-03 +4 | Subsystem audit (largest 11013 LOC) | #43-44 + TD #42 ext |
| memory/ | 2026-05-03 +5 | Subsystem audit | #45-46 |
| storage/ | 2026-05-03 +6 | Subsystem audit (cleanest) | #47 |
| io/ + chat/ | 2026-05-03 +7 | Subsystem audit | #48-49 + TD #42/#26 ext |

**Pyramid drops:** 1st pass 13 → 2nd 5 → subsystems 4-3-2-2-1-2. Project mature — большинство findings = mechanical cleanup, не architectural drift.

**Total project scan:** 32371 LOC across 8 subsystems, 32 active TDs at peak. Pyflakes 0 baseline везде.

**Per-pass detail** доступен через `git log --oneline --grep="subsystem audit"` (each commit содержит per-row rationale).
