# Crystal pass — cleanup plan

> **Status:** inventory зафиксирован 2026-05-01 (после Slice 5 + Rule 10 closure).
> **Цель:** привести проект в стабильное состояние перед открытым review (Habr/onboarding/2-й юзер). Не «v1 release» — **кристаллизация архитектуры**: docs ↔ code synced, dup paths удалены, open questions либо resolved либо явно data-blocked, dead code ушёл.
>
> **Pass-style:** chunked execution (2-3ч отрезки), priority order — сначала high-signal/low-effort, потом крупное.

## Progress

- ✅ **Pass 1 — Quick fixes** (D1-D8 + drops + roadmap touches). Drift fixed; calibration-tasks.md absorbed; chat-history-trim-plan.md dropped; orphan calibrate UI code zafiksирован как Y8.
- ✅ **Pass 2 — Routes audit + smoke tests** (no deletions yet). Per-row review table ниже; smoke test = registry-level (ловит blueprint регистрацию). Igor 2026-05-01: «не факт что dead — могли просто забыть подключить». Подход: **keep all, mark intent per-row, decide deletion при wiring**.
- ⏸ **Pass 4 — Decisions:** все 3 design docs **keep** per Igor 2026-05-01 (`ui-split-plan.md` live; `workspace-design.md` keep — W14.9 (B) недоделан + `docs/workspace.md` неполное описание = D10; `card-branching-design.md` keep для Q5).
- 🔍 **D10 (новый finding):** `docs/workspace.md` не отражает реальную имплементацию workspace primitive end-to-end. **Add to Pass 5 — `src/memory/` subsystem audit** — sync под current code.

---

## Routes audit table (Pass 2)

11 routes без frontend usage. Не значит «удалить» — могут быть **forgotten-to-wire** features (готовый backend ждёт UI / consumer), **debug helpers** (dev workflow), либо **legacy** (replaced by newer mechanism). Per-row decision при wiring или standalone cleanup.

| URL | File | Purpose | Internal callers | Type | Wire-up cost |
|---|---|---|---|---|---|
| `/assist/history` | `chat.py:906` | Feedback valence over time (timeseries) | patterns.py docstring mention | **forgotten** — analytics chart consumer не wired | low — UI graph |
| `/goals/solved/<snapshot_ref>` | `goals.py` | Single goal snapshot retrieval | — | **forgotten** — UI deep-link на завершённую goal не wired (нет goal detail page) | low |
| `/patterns`, `/patterns/run` | `misc.py` | Weekday × category × outcome detector | `patterns.py` module logic | **legacy** — pre-Signal architecture, replaced by Signal/Detectors pipeline. Module + routes можно drop вместе. | n/a — drop candidate |
| `/sensor/readings`, `/sensor/aggregate` | `misc.py` | Unified sensor stream readings | `sensors/stream.py` | **forgotten** — backend ready, нет UI consumer (debug page для devices не wired) | medium — sensors lab UI |
| `/graph/self/similar` | `graph.py:1238` | Episodic query: k similar state_nodes | — | **forgotten** — episodic recall API без consumer | medium |
| `/graph/brainstorm-seed` | `graph.py:1262` | Embedding-first brainstorm (N perturbed seeds) | `graph_logic.py` mentions | **forgotten** — UI flow «лениво развернуть seed» не wired | medium — пара UI |
| `/graph/render-node` | `graph.py:1316` | Text-on-demand для unrendered nodes (lazy LLM) | `graph_logic.py` mentions | **forgotten** — pair с brainstorm-seed flow | medium |
| `/graph/consolidate` | `graph.py:1382` | Manual trigger night cycle prune | `consolidation.py` docstring | **debug helper** — useful для dev/lab workflow | n/a — keep |
| `/graph/synthesize` | `graph.py:1408` | Manual workspace synthesize trigger | — | **debug helper** — same | n/a — keep |
| `/graph/actions-timeline` | `graph.py:1659` | Action Memory timeline | — | **forgotten** — timeline UI consumer не wired (workspace + committed action queries дают legitimate use case) | low — `/lab` page |
| `/hrv/calibrate` | `graph.py:1891` | Physical device setup-flow | — | **forgotten** — setup wizard для real Polar adapter (Polar mode уже есть в коде) | low — onboarding flow |

**Summary:**
- 1 **legacy drop candidate** (`/patterns*` + `patterns.py` module) — pre-Signal layer
- 2 **debug helpers keep** (`/graph/consolidate`, `/graph/synthesize`)
- 8 **forgotten-to-wire** — backend готов, ждут UI/consumer

**Recommended action per row:** при wiring соответствующего UI feature (e.g. workspace timeline UI → wire `/graph/actions-timeline`; valence chart → wire `/assist/history`; etc.) — keep as is. При decommissioning старого подхода (Signal pipeline matured → drop `/patterns*` + module) — drop вместе с module.

**Not for this pass:** blanket delete. Каждый row требует context-aware решения «нужен ли feature в Baddle vision» — это твой call when scope актуализуется.

---

## Inventory snapshot

| Что | Размер | Health |
|---|---|---|
| `src/` | 30 334 LOC, 9 sub-packages (capacity / chat / graphs / io / memory / process / sensors / storage / substrate + transfer) | recent refactor (Slice 5, Rule 10) |
| `tests/` | 35 файлов, 8 931 LOC, 657 passed | mix concept-tests + shape-anchor tests |
| `docs/` | 36 файлов, 7 826 LOC | концепт-rich, drift точечный |
| `planning/` | 7 файлов, ~2 000 LOC | mix live + closed-spec + черновики |
| Routes | 117 endpoints (44 в graph.py, 12 chat.py, 10 tasks.py, etc.) | ~10-12 known DEAD (W6 pending) |
| Frontend | `assistant.js` 5 445 LOC, остальные модулярны | W17 split pending |

---

## Drift findings (docs ↔ code mismatch)

| # | Where | What |
|---|---|---|
| D1 | `docs/architecture-rules.md:3` | Header «Девять правил» — теперь 10 (Rule 10 added). Также «20+ параллельных подсистем» в § Зачем — устарело post-collapse |
| D2 | `docs/symbiosis-design.md:3` | «3D пространстве нейрохимии (DA, 5HT, NE)» — Phase D ввёл 5D (DA/5HT/NE/ACh/GABA). Sync_error теперь L2 в 5D |
| D3 | `docs/calibration.md:5` | «W16.3 done; long-term loop pending data» — устарело, Slice 0e absorbed calibration в personal_categories posteriors. `data/calibration.json` удалён |
| D4 | `docs/synchronization.md:3` | W16 закрыт + «validation pending 2-го юзера» — verify до сих пор актуально или закрыто |
| D5 | `docs/rgk-spec.md:3` | Header «зафиксировано 2026-04-25 после Phase A+B+C» — теперь Phase D + Slice 0 (PersonalState posteriors) тоже done. Возможно нужен § «что добавилось» |
| D6 | `docs/foundation.md:96` | «Реальный Polar через BLE — задача в TODO» — verify status (sensors package — есть adapter или симулятор только) |
| D7 | `docs/README.md:67` (Quick paths) | «как калибровать оценку сложности» → `docs/calibration.md` describes few-shot mechanism. Слой `personal_categories` (Slice 0e) не upмянут |
| D8 | `docs/architecture-rules.md` § «Каркас» Rule 1 | «13 детекторов в DETECTORS list» — verify count после migration |
| D9 | `docs/README.md:242` (Словарь) | UserState entry: «backward-compat shim над `_rgk.user`» — корректно, но добавить «удаление = W10 open question» |

---

## Dead / orphan candidates

### Routes (W6 audit — known DEAD из roadmap)

```
/assist/history                    DEAD  (time-series snapshots)
/goals/solved/<ref>                DEAD  (UI deep-link)
/patterns, /patterns/run           DEAD  (legacy pre-Signal pattern detector)
/sensor/readings, /sensor/aggregate DEAD (для real Polar adapter)
/graph/self, /graph/self/similar   DEAD  (history-as-graph view)
/graph/actions-timeline            DEAD  (Action Memory timeline)
/graph/render-node                 DEAD orphan
/graph/brainstorm-seed             DEAD  (DMN seed)
/graph/consolidate, /graph/synthesize, /graph/tick  DEAD/STUB (manual triggers)
/graph/horizon-feedback            USED? (требует deeper grep)
/hrv/calibrate                     DEAD  (setup-flow physical device)
```

**Action:** для каждого — keep / delete decision. Workspace + committed action queries дают новый legitimate use case для некоторых (e.g. `/graph/actions-timeline` мог бы wire в `/lab`).

### Code TODOs / FIXME

78 occurrences across 30 files. Большая часть — calibration notes / future-pointers (acceptable per Rule 10 § exceptions). Серьёзные:
- `src/process/detectors.py` (9 mentions) — verify какие реально DEAD vs «TODO calibrate»
- `src/substrate/rgk.py` (11 mentions) — ditto
- `src/substrate/median_person.json` (4 mentions) — «TODO: cite published norms» — это исследовательский pointer, OK

### Big files (potential split candidates)

- `src/io/routes/graph.py` — 1 912 LOC, 44 routes. Подозреваю много lab/exp routes которые можно отделить.
- `src/io/routes/chat.py` — 1 278 LOC, 12 routes. Ассистент-side.
- `static/js/assistant.js` — 5 445 LOC. W17 frontend split pending.

---

## Open architectural questions — все data-blocked, ничего сейчас не resolvable

Все 5 в roadmap «🤔 Открытые архитектурные вопросы». **Decision crystal pass:** explicitly mark each — «accepted / resolved partially / pending data N мес».

| # | Question | Block | Note |
|---|---|---|---|
| Q1 | Personal capacity — prior, не constant | 1 мес data | **Partially resolved Slice 0:** PersonalState posteriors per axis. `personal_capacity` per контур остался как future. Update note в roadmap |
| Q2 | 6-я ось — VAD-D / SDT / glutamate | 2-3 мес data | accepted as-is — wait for `mean_pe_agency` distribution |
| Q3 | Память как ключ настройки vs text+embedding | 1-2 мес data | accepted — wait for use observations |
| Q4 | Lab-scratch isolated graph | 1-2 мес data | accepted — wait |
| Q5 | Card как primitive ветвления | 1-2 мес daily-use | accepted — pilot после observations |

**Pass action:** в roadmap каждый Q пометить «accepted / pending Nм data», убрать перформативные «дилеммы», оставить только блок + criterion.

---

## Open углы (8 actionable tech debt items в roadmap)

| # | Угол | Status sense | Action |
|---|---|---|---|
| Y1 | Test coverage routes (smoke tests) | live | один отрезок — `tests/test_routes_smoke.py` через Flask test_client. Wire после W6 audit (тестируем только keep'd routes) |
| Y2 | W14.9 wiring callsites | partial done (A, C ✅; B = execute_deep retrieval-gate pending) | **Re-evaluate:** Slice 5 закрыл Power → loop_engine. Точка B (cogload cap для retrieval) теперь expressible через `dominant_loop` policy; check |
| Y3 | W14.8 quality(N) — urgency only | MVP, defer | accept as-is, не lifting сейчас |
| Y4 | W6 routes investigate-tier | pending | **Главный pass — routes audit + delete** ~1.5-2ч |
| Y5 | EN i18n | non-blocker | defer (no EN user yet) |
| Y6 | Bias correction UI | **STALE** — calibration.json удалён в Slice 0e; bias теперь живёт в `personal_categories`. Этот item больше не актуален — UI-tooltip нужно описывать через Bayesian posterior, не через bias × ratio | rewrite / drop |
| Y7 | Resonance refine examples narrow source | minor enhancement | defer or drop в 1ч pass |
| Y8 | Resonance embedding sync API call latency | minor | defer |

---

## Pending planning docs status

| File | Status | Action |
|---|---|---|
| `breathing-mode.md` | черновик; impl pending after frequency_regime stable data | **Keep** — live design spec |
| `card-branching-design.md` | черновик pilot; не блокирует | **Keep** — связан с Q5 |
| `chat-history-trim-plan.md` | decided NOT to trim (2026-04-29) | **Drop** — explicit decision уже в roadmap § Decisions; this file = paranoid backup, занимает место |
| `continuous-substrate.md` | main refactor doc, Slices 1-9 closed; § deferred contains live items | **Keep** — single source для Slice 5 deferred |
| `roadmap.md` | main living doc | **Trim heavily** — много протухших Tier 2 items + research notes (~445 LOC) |
| `ui-split-plan.md` | план разделения assistant vs graph lab; не реализован | **Decision needed:** keep как live wave plan / merge в roadmap / drop |
| `workspace-design.md` | closed wave (W14 done); updated under real impl | **Move to docs/** или **drop** — план closed, sub-waves исторические; реальность описана в `docs/workspace.md` |

---

## Tests categorization (estimate)

Из 657 passing tests (35 файлов, 8 931 LOC):

| Kind | Approx % | Что содержит | Action |
|---|---|---|---|
| Math primitives + invariants | ~25% | Bayesian update, balance formula, sigmoid, distinct, EMA, Personal posterior | **Keep** — переживают refactor |
| Architectural contracts | ~20% | dispatcher pipeline, signal envelope, workspace lifecycle, jsonl roundtrip | **Keep** — переживают |
| Integration / smoke main path | ~10% | task → backlog → briefing, detector → workspace → UI feed | **Keep** |
| Specific output shapes | ~25% | hardcoded values, exact text strings, specific budget=N | **Anchor — drop при следующем refactor concept** |
| Identity / snapshots | ~5% | post-event-sequence specific values | **Drop** — уже частично сделано (test_metric_identity removed) |
| Implementation paths | ~15% | testят internal helpers / branch coverage | **Review — drop если duplicate** |

**Pass action:** не trogaем сейчас. Test cleanup происходит **во время** subsystem audit — каждый pass смотрит свои tests, drop'ает anchor'ы и duplicates.

---

## Prioritized passes (по signal/effort)

### Pass 1 — Quick fixes (single chunk ~2ч) ⭐ recommended next

Low-effort high-signal — drift fixes + удаление obsolete docs. Не требует решений.

- D1: Update `architecture-rules.md` header (9→10 правил, «20+ подсистем» context refresh)
- D2: Update `symbiosis-design.md` (3D → 5D nейрохимии)
- D3: Update `calibration.md` — Slice 0e absorbed long-term loop через `personal_categories`
- D5: Update `rgk-spec.md` header — добавить «Phase D + Slice 0 (PersonalState) closed»
- D6, D8, D9: verify + fix
- Drop `chat-history-trim-plan.md` (decision уже в roadmap)
- Drop Y6 (stale)
- Update roadmap.md: Q1 partial-resolved note, drop stale items

**Estimate:** ~2ч. Net: −300-400 LOC в planning + ясные docs headers.

### Pass 2 — Routes audit + delete (Y4 / W6) (~2ч)

Грep'аем frontend на каждую DEAD route → если не вызывается **и** нет workspace use case → delete. Wire smoke tests на keep'd routes.

**Outcome:** −500-1000 LOC routes + tests/test_routes_smoke.py. Y1 closed implicit.

### Pass 3 — Roadmap.md major trim (~2ч)

Roadmap = 445 LOC. Много исторического:
- Tier 2 backlog packages: «Сенсоры», «UX/еда/план», «Эмоциональная модель» — proverить какие живые, drop dead
- Research notes (queue.txt 2026-04-27/28) — переехать в `memory/` (личные исследовательские заметки) или drop
- Backlog ideas packages — keep (long-term direction) но collapse format
- W18 «pending phases» — verify status, possibly close

**Outcome:** roadmap ~250 LOC, single-screen navigable.

### Pass 4 — Decision: ui-split-plan.md + workspace-design.md (требует твоё решение)

- `ui-split-plan.md`: keep / merge в roadmap / drop. Если ассистент vs graph lab разделение — **fundamental** UX direction → keep как design doc; иначе drop.
- `workspace-design.md`: после W14 closed — implementation reality в `docs/workspace.md`. План = историческая запись. **Drop** или **move в docs/ как «Phase summary»**.

**Estimate:** ~30 мин если решено сразу, иначе data point для отдельного отрезка.

### Pass 5 — Per-subsystem audit (5-7 chunks по 2-3ч each)

Самая крупная часть. Per subsystem (substrate / capacity / process / storage / memory / io / sensors), каждый pass:

1. Read code subsystem
2. Cross-reference docs/X.md
3. Find dup paths внутри subsystem
4. Identify dead helpers / unused exports
5. Test files в subsystem — drop anchors
6. Если drift — sync с docs

**Order по pain (estimate):**
1. `src/io/routes/` (Pass 2 покрывает routes audit; subsystem audit идёт после)
2. `src/sensors/` — потенциально много orphan (HRV simulator + adapter stubs)
3. `src/storage/` — calibration.py (после Slice 0e + demo seed deletion) — verify shape; tasks.py — Power inputs auto-fill (deferred); recurring/plans/goals — settled
4. `src/process/` — detectors.py audit (DEAD detectors?), bookkeeping (recently touched), night_cycle
5. `src/substrate/` — recently refactored под Slice 0; check rgk.py для orphan helpers post-collapse
6. `src/memory/` — workspace + graph_logic; settled
7. `src/capacity/` — fresh, no audit needed
8. `src/chat/` — commands + history; UI-side, может быть quick

### Pass Final — Crystallization commit + announcement (~1ч)

- Update MEMORY.md «Recent state» pointer на «v1 stable / crystal pass closed»
- Optional: `docs/CHANGELOG.md` summarizing waves для onboarding
- Habr article material — reference в memory

---

## Что делается inline во всех passes (не отдельный pass)

- Stale ссылки fix (как находим)
- Header counts (правила N, axes M) — fix в touched файлах
- Pyflakes warnings — fix в touched файлах
- Test anchors → drop при concept refactor

---

## Что точно НЕ делается в crystal pass

- Implementation новых фич (Power inputs UI, Task progress live tracking, Slice 5b adaptive weights, Slice 0g+) — это после crystal
- Slice 5b / 5c / 5d / 5e — все требуют 7-30d real data, не actionable сейчас
- B2C / EN i18n — wait for use case
- Real Polar BLE adapter — sensors hardware

---

## Total estimate

| Pass | Effort | Cumulative |
|---|---|---|
| 1 — Quick fixes | 2ч | 2ч |
| 2 — Routes audit | 2ч | 4ч |
| 3 — Roadmap trim | 2ч | 6ч |
| 4 — UI/workspace decisions | 0.5ч decisions + 1ч exec | 7.5ч |
| 5 — Per-subsystem (~6 chunks × 2-3ч) | 12-18ч | 19.5-25.5ч |
| Final | 1ч | 20.5-26.5ч |

**~7-9 chunked sessions** at current pace (2-3ч).

---

## Suggested first chunk

**Pass 1 — Quick fixes (drift + obsolete drops).** Низкий риск, видимый эффект, не требует решений. Включает: D1-D9 + drop chat-history-trim-plan + drop Y6 + Q1 partial note + минорные roadmap touch.
