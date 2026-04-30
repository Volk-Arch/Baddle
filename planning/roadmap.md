# Roadmap

> 🗺 **Где что:**
> - **Эта страница** — единый живой план: что в работе, что впереди, что отложено.
> - [docs/](../docs/) — как код работает (по подсистемам).
> - [docs/architecture-rules.md](../docs/architecture-rules.md) — 7 правил архитектуры + фильтр для новых фич.
> - [docs/foundation.md](../docs/foundation.md) — почему проект существует.
> - [docs/positioning.md](../docs/positioning.md) — AHI vs AGI, что это за класс инструмента.
> - [docs/rgk-spec.md](../docs/rgk-spec.md) — физическая модель + 10 testable claims.
> - [docs/workspace.md](../docs/workspace.md) + [workspace-design.md](workspace-design.md) — рабочая память (STM) между divergent generation и graph (LTM). 3-фазный sleep cycle.
> - [docs/power.md](../docs/power.md) + [power-implementation.md](power-implementation.md) — единая метрика сложности/нагрузки. Унифицирует estimated_complexity / cognitive_load / urgency / dispatcher.budget через `Power = U × V × P × interest × chem_modulator`.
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

## 📍 Где сейчас

**End of 2026-04-30 (после W8 closure + резонансного preset).**

Active candidates (`git log --oneline -10` для последних коммитов):

- **W15 Power formula** (~16-22ч) — большая, центральная.
- **W17 Frontend split** (~3-4ч, medium risk) — `assistant.js` 5445 LOC → 12 файлов по UI домену. Аналог W18 для frontend.
- **W6 routes re-audit** (~1-1.5ч) — после W14 часть DEAD routes стали orphan.

Bootstrap для новой сессии:

1. `git log --oneline -10` — где остановились
2. `head -60 planning/roadmap.md` — где сейчас + active waves
3. Выбор waves ниже.

556 → 653 passed после W8. cognitive_loop.py 2719 → 1258 LOC через 4 mixin'a. Workspace primitive — единственный path: detector → Signal → Dispatcher → workspace → committed graph → UI graph queries.

---

## 🌊 Активные волны

### W6 — Routes investigate-tier (после W14)

Workspace primitive (W14.1+) стал промежуточным хранилищем: компоненты пишут туда → единый append в чат. Часть routes ниже либо мигрируют под workspace API, либо станут не нужны:


| Route                                                    | Status    | Причина оставить пока                                                           |
| -------------------------------------------------------- | --------- | ------------------------------------------------------------------------------- |
| `/assist/history`                                        | DEAD      | Time-series snapshots — может пригодиться для timeline после workspace          |
| `/goals/solved/<ref>`                                    | DEAD      | Single snapshot retrieval — для UI deep-link на завершённую цель                |
| `/patterns`, `/patterns/run`                             | DEAD      | Legacy weekday×category pattern-detector (pre-Signal) — оценить после workspace |
| `/sensor/readings`, `/sensor/aggregate`                  | DEAD      | Wire когда реальные адаптеры (Polar/AppleWatch) появятся                        |
| `/graph/self`, `/graph/self/similar`                     | DEAD      | History-as-graph view — может уйти в workspace timeline                         |
| `/graph/actions-timeline`                                | DEAD      | Action Memory timeline — wire в /lab или workspace                              |
| `/graph/render-node`                                     | DEAD      | Partial render — orphan, скорее delete                                          |
| `/graph/brainstorm-seed`                                 | DEAD      | Seed для DMN bridge — internal?                                                 |
| `/graph/consolidate`, `/graph/synthesize`, `/graph/tick` | DEAD/STUB | Manual triggers — часть может быть STUB логикой, exp-tier                       |
| `/graph/horizon-feedback`                                | USED?     | Feedback в Horizon — проверить deeper grep                                      |
| `/graph/compare`                                         | USED?     | Diff UI — проверить deeper grep                                                 |
| `/hrv/calibrate`                                         | DEAD      | Для setup-flow physical device                                                  |


**Re-audit pass:** для каждой DEAD/USED? row решить keep / delete. Workspace + committed action queries дают новый legitimate use case.

**Dev-only (keep):** `/debug/alerts/trigger-all` — force-run всех alert checkers, curl для отладки.

---

### W8 — rgk-spec strategic gaps — ✅ closed 2026-04-30

[docs/rgk-spec.md](../docs/rgk-spec.md) §6 «Расхождения» — все актуальные пункты закрыты:

- **#1 ✅** sync_regime → R/C projection (table over `user.mode` × `system.mode` × levels). `compute_sync_regime` теперь derived label, гистерезис R↔C наследуется автоматически.
- **#2 ✅** Counter-wave (closed 2026-04-30 audit как no-op — 2-layer penalty в Dispatcher + workspace.select уже централизована).
- **#3 ✅** balance() как control signal: `is_push_muted(rgk) = (mode == 'C') OR (balance > 1.5)` — extension R/C logic. Apathy (`balance < 0.5`) — tone gate (gentle тон сохраняется).
- **#4 deferred** glutamate (rgk-spec §4) — 6-я ось, нет clear feeder. Подключим когда Polar H10 BLE adapter даст реальную physical activity intensity.

Memory snapshot: `git log --grep="W8"`.

---

### W10 — Optional: UserState shim deletion (2-4ч, low priority)

UserState shim 451 LOC — backward-compat для 132 test refs. Production не использует. Если sweep:

- Все `tests/test_capacity.py`, `test_metric_identity.py`, `test_rgk_properties.py`, `test_rgk_consolidation.py` переписать на `РГК()` + helper-фабрику для `set_capacity(rgk, zone, reasons)` etc.
- Удалить class UserState + module-level `get_user_state/set_user_state`
- `compute_sync_error/regime` остаются module-level (принимают rgk)
- Final user_state.py: ~150 LOC (только helpers + sync constants)

**Не приоритет:** identity preserved через test (как mocking surface). Делать только если shim начнёт мешать.

---

### W14 — Workspace primitive + sleep cycle — ✅ closed 2026-04-30

`git log --grep="W14"` → 11 sub-waves; `src/memory/workspace.py` существует с lazy queue API (W14.9); `CognitiveLoop` наследует `NightCycleMixin` с методами `_integrate_workspace` / `_cross_batch_scout` / `_synaptic_homeostasis` (W14.8 / W14.10 / W14.11).

**Risk:** over-aggressive decay в W14.11 (DECAY_FACTOR=0.95/ночь = half-life 14 дней для untouched). Calibrate через 1-2 мес use observations.

**Что осталось pending:** W14.9 wiring callsites (`execute_deep` retrieval-gate, surprise gate в low-conf assist) — см. Open углы #2 ниже.

---

### W15 — Power: единая метрика сложности/нагрузки (16-22ч)

Концепт: [../docs/power.md](../docs/power.md). Implementation: [power-implementation.md](power-implementation.md).

Эволюция мысли (Игорь, 2026-04-27): «формула сложности задачи... по идее это разница между ожиданием и реальностью по Фристону. А вообще это чистая формула сколько энергии требуется за какой период».

`**Power = U × V × P × interest × chem_modulator`** где `P = max(1, (T_norm/T_actual)^γ)`. Векторно по 3 контурам (phys/affect/cogload).

Унифицирует:

- `estimated_complexity` arbitrary → derived
- `cognitive_load_today` 6-observable → sum P_cogload
- `urgency` arbitrary → power-derived
- `dispatcher.budget = 5/hour` константа → `available_capacity_now`
- **activity-based energy spend** (W13 #6 deferral) → wire `cost_per_min(activity)` table из [activity_log.py](../src/storage/activity_log.py) в `Power.cogload` aggregation. Сейчас `_check_activity_cost` collector пишет `state["daily_spent"]` без consumer (Phase B/C extension over `decision_cost`, осиротел после dual-pool→3-zone в Phase C). Правильная shape: `_rgk.spend_power(cogload, cost_per_min(act) × time × interest × chem_modulator)`. До W15 — collector работает no-op, не удаляем чтобы не терять rate constants.

**7 sub-waves:** primitive → live tracking → interest → calibration loop → dispatcher closure → vector capacity check + bias correction (см. [calibration/calibration-tasks.md](calibration/calibration-tasks.md) — отдельный design doc для tasks bias correction Phase 3).

**Не блокирует** другие waves. Параллельно или после.

W12 (tasks layer) ✅ done independently — W15 подключит `Power.cogload` к существующим `estimated_complexity` через bias correction (см. calibration/calibration-tasks.md Phase 3.3).

---

### W16 — Resonance transfer (sub-waves)

**Главный архитектурный вопрос проекта.** Концепт — [../docs/synchronization.md](../docs/synchronization.md). Мотивация — [../docs/foundation.md § Origin question](../docs/foundation.md#origin-question--главный-вопрос-проекта).

Превращает onboarding нового юзера из 1.5 мес passive accumulation в 1-2 недели active probing. **Каждая задача = стоячая волна = сумма component waves.** 5-axis chem РГК уже = 5 component frequencies — substrate готов.

#### W16.1 ✅ done — substrate готов

W16.1a (amplitude per axis) + W16.1b (phase-aware) — `git log --grep=W16.1`. Spectral diagnosis: где расхождение + в каких axes user ускоряется относительно system.

#### W16.2 ✅ done 2026-04-30 — Analogy injection layer

`src/transfer/analogies.py` (~340 LOC): 12 questions × {empty/axis_5/phase/valence/physical} deficits + `pick_analogy` (rate limit 1-2/day, dedup by deficit_kind 24h, **round-robin внутри deficit'а**) + `apply_response` (resonance score → blend chem `α = 1 − 0.5·resonance` к target_state из 8-region map) + `data/analogies_log.jsonl` для replay. 5 detectors в `src/process/detectors.py`:

- `detect_empty_state_probe` — no goals + empty profile
- `detect_axis_mismatch_probe` — `sync_error_wave.max_value > 0.4`
- `detect_phase_mismatch_probe` — `phase_per_axis._mismatch_count >= 2`
- `detect_valence_drift_probe` — `valence < -0.25` (sentiment EMA negative)
- `detect_physical_strain_probe` — NE high + HRV coherence low + capacity zone='red'

Все эмитят `Signal(type="analogy_probe", accumulating=True)` → workspace → `/assist/alerts` → JS card. Endpoint `POST /analogy/answer {key, text}` в `src/io/routes/transfer.py`. UI card с textarea + submit/dismiss в `assistRenderCard`. `workspace.archive_by_dedup` helper для отзыва probe после ответа. Round-robin: после emit q1 (empty_ideal_day), через 24h next pick → q2 (empty_important), wrap around после всех 4.

Resonance scoring — двухслойная:

- **Engagement gate** (length + dismissive): `len < 5 → 0`, `"не знаю" → cap 0.2`. Embedding API не вызывается при failed gate.
- **Semantic** (cos_sim): user answer embedding vs target_seed embedding (label + advice из 8-region map). Cap [0, 0.9]. Target embeddings лениво кэшируются в `_TARGET_EMB_CACHE`.
- **Fallback** на length-based (0.3/0.5/0.8) при API failure / offline.

44 tests, 697 passed total. Browser smoke verified (probe card → fill → submit → chem shift `da, serotonin, ne, ach, gaba → explore`).

**Like/Dislike 👎 segmentation** ✅ done в W16.5 — см. ниже.

#### W16.3 ✅ done 2026-04-30 — Few-shot bias calibration

Cold-start решение для tasks bias correction до того как накопится 30 samples для long-term loop ([calibration/calibration-tasks.md](calibration/calibration-tasks.md) Phase 3.1).

**Backend** ([src/storage/calibration.py](../src/storage/calibration.py), ~150 LOC):

- `REFERENCE_TASKS` library — 5 anchored tasks per 5 categories (work/health/food/social/learning). Anchor complexity hand-tuned baseline.
- `set_initial_bias(category, samples)` — linear fit `mean(anchor / estimate)`, clamp [0.5, 2.0], save в `data/calibration.json`.
- `get_bias_for_category` / `has_calibration` — read API.
- `adjusted_complexity(estimated, category)` — apply bias correction (estimated × bias, clamp [0, 1]).
- Wire в [src/storage/tasks.py:select_tasks_for_briefing](../src/storage/tasks.py) — фильтр по `adjusted_complexity ≤ max_complexity` (Phase 3.3 из calibration-tasks.md).

**Endpoints** ([src/io/routes/tasks.py](../src/io/routes/tasks.py)):
- `GET /tasks/calibrate/reference/<category>` — UI fetches reference tasks + already_calibrated flag.
- `POST /tasks/calibrate {category, samples}` — receive estimates → linear fit → save → return bias.

**Frontend**: ⚖ command в `/` cmd menu → modal с category dropdown + 5 sliders + submit. Result показывает bias + interpretation («недооцениваешь ×1.5» / «переоцениваешь ×0.7» / «оценки точные»).

**Resonance reinterpretation:** Beta-prior CI band (existing `node["confidence_ci"]`) теперь имеет explicit semantic в docstring `src/storage/calibration.py`: «ширина полосы резонанса» — узкий CI = высокая Q-факторность (точная настройка), широкий CI = низкая Q-факторность (расфокус). Не новая метрика, другой lens.

22 tests, 749 passed total. Browser smoke: modal → sliders → submit → bias=1.507 рассчитан + green status «применяется в briefing».

#### W16.4 ✅ done 2026-04-30 — Adiabatic adjustment (interactive briefing probe)

`_briefing_resonance_check` section в [src/process/briefings.py](../src/process/briefings.py) — двухуровневый response на `rgk.sync_error_wave().max_value`:

- **< 0.3** → skip
- **0.3..0.4** (Tier 1) → kind="info" — heads-up «слежу за этой осью, в коридоре»
- **>= 0.4** (Tier 2) → kind="probe" — **interactive textarea + submit прямо в briefing card**

Tier 2 механика:
1. `pick_analogy("axis", axis_name=max_axis)` — выбирает question (round-robin внутри axis)
2. `mark_emitted(question)` сразу — **rate-limit coordination** с `detect_axis_mismatch_probe`: тот же probe не дублируется в течение дня
3. Section dict с `question_key` + `target_state_key` + question text как title

Если pick_analogy возвращает None (cooldown active или axis без вопросов) — section degrades в Tier 1 info fallback.

**JS** ([renderMorningBriefingCard](../static/js/assistant.js)): kind="probe" sections рендерятся специально с inline textarea + Пропустить/Ответить + result line. `_wireBriefingProbe(probeEl)` подключает submit handler → POST `/analogy/answer` → blend chem → render result inline.

**Bug-fix bonus:** в W16.2 `pick_analogy("axis", axis_name=...)` проверял cooldown по `"axis"` (generic), но `mark_emitted` сохранял по `axis_<name>` (specific) → ключи не совпадали → cooldown не работал. Добавлен `_resolve_kind` helper, axis routing теперь честно coordinated.

15 tests (test_w16_briefing_resonance.py): tier1/tier2 thresholds, mark_emitted coordination, fallback при rate-limit, axis labels (5 параметризованных), defensive (exceptions / unknown axis / empty axis). 727 passed total.

Browser smoke verified: probe section отрендерен, fill textarea → submit → POST /analogy/answer → embedding-based resonance score → result inline + textarea disabled + skip → «Закрыть».

#### W16.5 ✅ done 2026-04-30 — Outbound LLM analogies / response refine

**👎 segmentation modal** на любой card с feedback row (dialectic / comparison / ideas_list): «плохой по сути» → existing rejected flow; «надо переформулировать» → POST `/feedback/refine`.

**Backend** ([src/transfer/refine.py](../src/transfer/refine.py), ~150 LOC):

- `pull_resonance_examples(limit=5)` — accepted answers из `data/analogies_log.jsonl` (event=answer, accepted=True), newest-first, минимум 10 chars text. Это «стиль юзера» — что он сам писал в моменты резонанса.
- `refine_via_llm(original, examples, lang)` — LLM rewrite original в стиле examples. RU/EN system prompts. Пустые examples → generic rewrite. None при API failure.
- `log_refinement(...)` → `data/feedback_refinements.jsonl` для replay/audit.

**Endpoint** `POST /feedback/refine {original, lang}` ([src/io/routes/transfer.py](../src/io/routes/transfer.py)) — pull examples → refine → log → return `{ok, refined, examples_used}` или 503 на LLM failure.

**Frontend** ([static/js/assistant.js](../static/js/assistant.js)):

- `_feedbackButtons(messageText)` теперь принимает text → embed в `data-msg-text` attr.
- `assistFeedbackOnCard(kind, btn)` — на 👎 + есть text → modal segmentation, иначе старый `assistFeedback(kind)`.
- `_showRejectModal` — inline modal под feedback row, два варианта.
- 3 callers (dialectic / comparison / ideas_list) обновлены передавать synthesis/reason/ideas как text.

**Tests** ([tests/test_w16_refine.py](../tests/test_w16_refine.py)) — 15 tests:
- `pull_examples`: empty / accepted-only filter / newest-first / too-short skip / limit
- `refine_via_llm`: LLM call mock / empty original → None / LLM failure → None / no examples generic / prompt structure
- `log_refinement`: jsonl append (success + failure entries)
- Route `/feedback/refine`: missing original → 400 / LLM failure → 503 / success → refined / log written

712 passed. Browser smoke (mocked LLM): 👎 dialectic card → modal → «переформулировать» → refined message появляется новым assistant msg под original card. No console errors.

---

**Главный архитектурный shift после W16:** качество понимания меряется не через perplexity, а через **коэффициент резонанса** (фазовое рассогласование + амплитудная корреляция per axis). Не LLM-фреймворк, **когнитивный резонатор**.

**Validation (Testable claim 8 в rgk-spec):** A/B test 2+ users — Group A passive, Group B onboarding analogies. Если differential ≥3x — подтверждено. Если <1.5x — analogies маргинальны.

**Risk:** **первое реальное трение проекта**. До W16 все insights накладывались без трения. Если works — модель universal. Если нет — переосмысление (что universal vs personal в РГК?).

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

**Не блокирует** другие waves. Параллельно с W15/W16.

**Risk: medium** — global window functions вызываются из inline `onclick=""` handlers в HTML. Два варианта миграции:

- **Phase 1 — extract без breaking** (рекомендуется). Каждый модуль экспортирует свои функции в `window.fn` (или через `<script type="module">` + global re-export). HTML inline handlers продолжают работать. Net diff — только organizational.
- **Phase 2 — gradual migration to addEventListener** (отдельная сессия, не блокер). Заменить inline `onclick="fn()"` на `data-action="fn"` + delegated handler в каждом модуле. Это требует touching templates/index.html (795 LOC).

Для W17 minimum scope = Phase 1. Phase 2 — tier 2 polishing когда appetite.

**Validation:** браузер preview smoke (как W14.6 test) — открыть страницу, кликнуть каждый интерактивный элемент. console errors = 0. Затем pytest (бэкенд не трогается).

**Side benefit:** имя `assistant.js` после split становится bootstrap (~150 LOC) — соответствует роли (как `src/assistant.py` после W18 Фаза 4 стал 55-LOC bootstrap-shell).

---

### W18 — File structure as ontology mirror — pending phases

**Концепция и full layout** — [docs/TECH_README.md §«Карта src/»](../docs/TECH_README.md#карта-src--ontology-branch-h). 10 подгрупп ветви H онтологии ([examples/ontology-v3.json](../examples/ontology-v3.json)); каждая директория = онтологический узел, новый код добавляется в **существующую** подгруппу.

**Готовность по подгруппам (7/10 done):**

✅ `sensors/` (W11 #4) · `substrate/` + `process/` (Фаза 1, 2026-04-29) · `io/` (Фаза 4 / W14.6) · `memory/` (Фаза 2, 2026-04-30) · `storage/` (Фаза 3 / W12 part Б, 2026-04-30) · `chat/` (W11 #5, 2026-04-30)

⏳ `transfer/` (после W16.2) · `capacity/` (после W15) · `ui_render/` (post-W15)

**Stays в `src/` корне** (low-level / entry / config) — см. [TECH_README §«Stays в src/ корне»](../docs/TECH_README.md#stays-в-src-корне-low-level--entry--config). Кратко: `__init__ / main / paths / api_backend / prompts / assistant (bootstrap-shell) / assistant_exec / seed / http_utils`.

**Осталось делать в W18:**

1. **Фаза 5a — `capacity/`** (после W15 Power formula) — `capacity/power.py` + extract 3-zone / named_state из `user_state.py`.
2. **Фаза 5b — `transfer/`** (после W16.2) — `transfer/analogies.py` (W16.2) + `transfer/outbound.py` (W16.5).
3. **Фаза 5c — `ui_render/`** (post-W15) — capacity / named_state / cone_ui rendering helpers.

---

### W19 — Final audit (после всех волн)

**Что искать:**

1. **Magic numbers** — hardcoded значения которые должны быть РГК const'ами или EMA decay'ями.
2. **Inline формулы** — расчёты которые дублируют `_rgk.X` методы.
3. **Прямые state mutations** — `_rgk.user.gain.value = X` вместо `_rgk.u_X(...)`.
4. **Bespoke flows которые могут быть Signal-producers** — Правило 1.
5. **Routes vs Signal/Dispatcher несоответствие** — архитектурное напряжение.
6. **Переплетение IO с business** — `_load_state` → mutate → `_save_state`.
7. **Legacy code paths** — комментарии «Phase A», «before W3», «pre-Signal».

**Подход:**

1. Прогон Explore-агента на файл с конкретными вопросами выше
2. По находкам — оценка: trivial fix / wave / architectural redesign
3. Тривиальные → один commit. Wave-tier → отдельные подпункты.

---

## 🚦 Calibration (ждём 2 нед данных)

| Что | Источник данных | Что смотреть | Действие когда соберём |
|---|---|---|---|
| Phase B urgency формулы | `data/throttle_drops.jsonl` | доля `reason="budget"` дропов с `urgency≥0.7`; распределение urgency по детекторам | крутка `compute_urgency` в `src/process/detectors.py` (~1ч) |
| Phase C cognitive_load | `day_summary` в `user_state.json` | соответствие `cognitive_load_today` реальному ощущению; распределение по cap'ам | крутка коэффициентов `0.20/0.30/0.30/0.25/0.25`; `CAPACITY_*` thresholds (~1ч) |
| Phase D balance corridor | `prime_directive.jsonl` aggregate | distribution `balance()` user/system; 95%+ ли в `[0.3, 1.5]` | если 95% в [0.4, 0.7] → формула плоская, нужны жёстче feeders (~1-2ч) |
| Phase D ACh/GABA caps | то же | реальный effect cap'ов (10 нод/час, freeze.active boolean) | крутка cap'ов; решение про подключение отложенных feeders |
| Tasks bias correction | `data/tasks.jsonl` actual vs estimated | sliding EMA по category — стабилизируется ли к ±0.1 после 20 tasks | spec — [calibration/calibration-tasks.md](calibration/calibration-tasks.md). Часть W15 Phase 3 |

Корректировка: ~1-2ч на крутку. Не задача для отдельной сессии до накопления данных.

---

## ⚡ Cheap (validation / self-research)

- [x] ~~**Outcome tracking dashboard**~~ ✅ done 2026-04-26. `📊 Outcome` кнопка в Состоянии открывает panel с sync_error EMA daily chart (slow + fast) + 3 distribution bars (capacity_zone / frequency_regime / mode R/C) + trend verdict (improving/stable/worsening). Источник — `data/prime_directive.jsonl` (расширен полями balance_user/balance_system/capacity_zone/frequency_regime/mode). Заменил Sparkline + Sync-график (оба читали state_graph, который heartbeat без chem snapshot — графики были пустые).
- [x] ~~**Insight bookmark**~~ ✅ done 2026-04-26. ⭐ кнопка в `/` cmd menu (W14.6c collapse: bookmark insight item) → modal с textarea + auto-context snapshot (capacity_zone/mode/balance/frequency_regime/named_state). POST `/assist/bookmark` создаёт action-ноду через `workspace.record_committed(actor="user", action_kind="insight_bookmark", context=ctx, extras={session_indices})` (W13 #4 alignment 2026-04-30). Бесплатно для long-term self-research через год.
- [ ] **Insight viewer (⭐ list)** — UI для просмотра сохранённых bookmarks. Без него фича — write-only: сохраняем но не возвращаемся. Spec: GET `/assist/bookmarks?limit=50` отдаёт ноды с `action_kind="insight_bookmark"` (фильтр на graph nodes по этому полю) отсортированные `created_at` desc + `context` (capacity_zone/mode/balance/regime/named_state) + `session_indices` extras. UI — 5-й tab «⭐ Insights» в Outcome panel: timeline list, каждый item = textarea-style card с text + chip-row (`zone · mode · regime · state`) + дата. Опц.: filter по zone/mode, text-search, click → переход к ноде в графе. **~2-3ч.**

---

## 🌊 Tier 2 — фичи (большие, по очереди когда appetite)

> Резонансный transfer (W16) — **в активных волнах** выше. Не дублируется здесь.

### Резонансные

- [ ] **Дыхательный режим** — Baddle предлагает 5→5 / 4-4-4-4 / 4-7-8 при рассогласовании frequency_regime. Action Memory cycle закрывает обучение по outcome. Bonus: User GABA boost feeder через breathing detection. Spec — [breathing-mode.md](breathing-mode.md). **~5ч**.
- [x] ~~**Резонансный промпт-preset**~~ ✅ done 2026-04-30. Chat UI dropdown 🔵/🔴/⚪/✏️ + шаблон `[Контекст волны] [Состояние] [Запрос] [Параметры]` через `/` cmd menu (4 preset items). Auto-detect через `frequency_regime` → `freq_hint_*` инжектится в system prompt в `_fastpath_chat` + `execute_deep`. Spec — [../docs/resonance-prompt-preset.md](../docs/resonance-prompt-preset.md).
- [ ] **Snapshot-якорь узора при перерыве** — когда юзер прерывает работу (close session, switch context, idle >10мин), фиксировать текущую геометрию конуса + frequency_regime + active session_indices в `data/anchor_snapshots.jsonl`. При возврате — restore-предложение «продолжить узор» с этими параметрами. Идея: вход в поток после перерыва стоит 15-40 мин восстановления — anchor может сократить. A/B измеримо. **~3ч** (backend + UI prompt). Из chat-export 2026-04-22..24.
- [ ] **Cone-viz controls (рычаги конуса как инструмент)** — текущий `baddle-cone-svg` показывает форму как индикатор. Сделать его **управляемым**: ширина (aperture slider), длина (horizon slider), направление (mode dropdown). Юзер видит и управляет геометрией внимания напрямую. Зависит от aperture фичи (cheap). **~2ч** UI после aperture. Из chat-export.

### Memory / RAG

- [ ] **RAG в `execute_deep` и `_fastpath_chat`** — similar past nodes/outcomes через `distinct()` к query, инжект в prompt. Pump/DMN частично делают это, нужно довести до всех путей. **~3-5ч**.
- [ ] **META-вопросы — ночная генерация «что ты не заметил»** — два scout-моста обнаруживают общий абстрактный паттерн → вопрос. Зависит от того что scout реально находит мосты. **~2-3ч**.
- [x] ~~**Beta-prior на confidence**~~ ✅ done 2026-04-26. Sidecar Beta-prior на nodes: `alpha/beta` + cached `confidence_total` + `confidence_ci` рядом с scalar `confidence` (last остался authoritative из `_bayesian_update_distinct` + RPE feedback). `_bump_evidence(node, supports, strength)` обновляет alpha/beta параллельно в evidence path. UI: 5-й tab «📐 Calib» в Outcome dashboard — 95% CI band вокруг `sync_error_ema_slow` daily + verdict («CI узкий — калибровка установилась» / средний / широкий). 7 property tests. Через 2 мес use покажет сужение CI = реальная calibration.
- [ ] **Beta-prior consumers — подключить CI к решениям** — сейчас `confidence_ci` чистый observable. Behavioral change только когда подключим consumers:
  - **Action Memory tone-scoring через CI overlap** — `score_action_candidates` сейчас выбирает greedy max. С CI: «два кандидата с overlap'ом → пробуем оба пополам, не winner-take-all». Закладывается exploration на маленьких выборках. **~1-2ч.**
  - **Conservative confidence gate** — где сейчас `if confidence > 0.6` (verify threshold) → `if confidence_ci_lower > 0.6` (примет решение только когда CI узкий И mean высокий). Применимо к auto-promote thought→hypothesis, evidence sufficiency check, suggest-when-confident. Trade-off: slower decisions, точнее. **~2ч.**
  - **CI на UI ноды** — в graph viewer / лаб карточке показать `confidence: 0.7 (±0.05)` вместо просто `0.7`. Тултип объясняет «20 evidence, узкий CI» vs «1 evidence, широкий». **~1ч.**

  **Блок:** 1-2 мес use чтобы CI band у ноды успел стать содержательным.

### Sensors

- [ ] **`PolarH10Adapter`** — `bleak` + `bleakheart` async BLE loop. Push `rr_ms` + accelerometer. Каждые 15с агрегат. **~2-3ч**. Bonus: даст feeder для glutamate (rgk-spec §4) — physical activity intensity → 6-я ось.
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

> Multi-user replication через resonance transfer — **в активных волнах W16**, не здесь.

### #1 Personal capacity — prior, не constant
**Проблема:** capacity thresholds хардкод. Один юзер — физик 14ч/день, другой — бабушка; система обрабатывает одинаково.
**Направление:** Bayesian online EMA на `daily_spent + stop_events + nightly_hrv_rmssd` → per-user `{daily_max, daily_max_by_hour[weekday]}`.
**Критерий:** A/B 2 недели static vs estimated. Принимаем если avg `sync_error` падает >15%.
**Где:** новый `src/capacity/estimator.py`.
**Блок:** минимум 1 мес реальных данных.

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

### #5 Card как primitive ветвления графа (Игорь, 2026-04-30 после W16.2)

**Implementation план:** [card-branching-design.md](card-branching-design.md) (~6-7ч pilot для deep_research family).


**Триггер:** W16.2 `analogy_probe` card имеет inline textarea + submit — ответ юзера живёт в самой карточке. Если каждая карточка может принять ответ, **от неё естественно идёт ветвь графа**: ответ = новый node с edge к node-карточке.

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
- Per-card endpoint pattern — ✅ из W16.2

**Что нужно investigate:**
- Какие card types branchable, какие — terminal? (deep_research result — branchable; food_pick chip — terminal)
- Semantics: «answer in card» vs «free thought in chat» — где граница? (long-form / RAG / ad-hoc remain в chat input)
- Connection с W17 frontend split: cards.js должен иметь contract `acceptAnswer(card, text|action) → POST /<kind>/answer` для branchable types
- Action Memory: per-card-type engagement scoring

**Связь с Origin question:** W16 даёт active probing для onboarding. Card-as-branch-point даёт **continuous probing** — каждый ответ/ignore = высокочастотный signal sync_error. Не replacement W16.2, а естественное распространение.

**Блок:** 1-2 мес daily-use чтобы понять какие cards юзер реально хочет branch'ить. Может оказаться что 90% case'ов — продолжить через chat input (free associative), а branch-from-card нужен только для probe-style карточек. Тогда не unification а просто escape valve для W16.2-style flows.

**Не блокирует** другие waves. Если станет приоритетом — wave-tier (~5-8ч): generalize POST endpoint, добавить контракт в cards.js, миграция 2-3 card types как pilot, observe.

---

## 🔧 Open углы (tech debt после W14 + W18 audit 2026-04-29)

Single source of truth для известного tech debt и documented отклонений от дизайн-документов. Каждый item имеет explicit статус: «закрыть в wave X» / «осознанно отложен» / «обновить design под реальность».

| #   | Угол                                                                                                                                                                | Где                                            | Plan                                                                                                                                                                                  |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Test coverage для 8 новых io/routes/ файлов не добавлен                                                                                                             | `tests/`                                       | Wire smoke tests `tests/test_routes_smoke.py` через Flask test_client при touching любой route. Не блокер пока existing integration tests pass                                        |
| 2   | W14.9 wiring callsites не подключены — queue infra без auto-caller'ов (manual recall работает) | `src/assistant_exec.py` execute_deep + `src/io/routes/chat.py` /assist | 2 hook'а оставшиеся: **(B)** `execute_deep` retrieval-gate (max_tokens cap → `add_note_query`) — **W15 territory** (Power.cogload даст cap-сигнал когда retrieval gating станет energy-driven). **(C)** Surprise gate в low-conf assist response — **W16 territory** (analogy injection прояснит low-conf signal flow). **(A) ✅ done 2026-04-30** — `/assist/recall?q=...` endpoint в `io/routes/chat.py` (POST с `q`, `limit≤20`, optional `node_id` для analytics через `add_note_query`). |
| 3   | W14.8 quality(N) = urgency only — спецификация требует «evidence/references/recency» composite                                                                        | `src/process/night_cycle.py:_integrate_workspace` | Текущее MVP: workspace ноды с urgency < 0.2 → archived_low_quality. Расширить когда W15 Power даст explicit quality formula или после use observations покажут где simplification жмёт |
| 4   | W6 routes investigate-tier — после W14 несколько DEAD-routes стали legitimate, нужен re-audit                                                                          | `src/io/routes/misc.py` + W6 table выше          | Pass через W6 table: для каждой DEAD/USED? row решить keep / delete. Workspace + committed action queries дают новый legitimate use case |

---

## 📌 Decisions (explicit choices, не tech debt)

| Item                          | Decision                                                                                                                          | Re-trigger condition                                                                                |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `chat_history.py` trim        | **Не trim** — UI persistence layer complementary с workspace. См. module docstring + [chat-history-trim-plan.md](chat-history-trim-plan.md) если позже решим. | —                                                                                                   |
| `synthesize_similar` strategy | **Generic text-concat MVP** (W14.5). Per-kind dispatch (`pump.scout` / `consolidation._collapse_cluster_to_node` / `SmartDC`) деферится — `_collapse_cluster_to_node` не реализован, SmartDC не callable primitive. ~3-5ч если делать. | Use observations покажут что concat-synthesis insufficient (low-quality summarized cards в feed)    |
| Scout/bridges commit path     | **Immediate `record_committed`** для scout / dmn_bridge / dmn_deep. Accumulate=True path (cross-processing над bridges) — speculative. | Bridges станут потоком (background scout каждые 5 мин с регулярными hits) → переключить на accumulating |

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
- **Ответы в карточках вместо chat input** (Игорь, 2026-04-30) — W16.2 `analogy_probe` имеет inline textarea + submit. Pattern мог бы заменить bookmark modal, intent_confirm, profile_clarify, decompose, food_pick, checkin. Локальность контекста (вопрос + ответ вместе), меньше modals, чистота chat history. → **архитектурная импликация в Open arch question #5** «Card как primitive ветвления графа»: ответ в карточку = новая нода с edge к card-node = topic selection становится физическим выбором. Три механизма (создание/выбор темы/ветвление) коллапсируются в один gesture. **Implementation план:** [card-branching-design.md](card-branching-design.md).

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
