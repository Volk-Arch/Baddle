# Roadmap

> 🗺 **Status (2026-05-11):** baddle-v2/ rewrite landed — 18 commits, 237 tests,
> ~5000 LOC. См. [target-architecture.md](../docs/target-architecture.md)
> blueprint + memory `project_v2_layer1_landed_20260511.md` для current
> architecture state.
>
> Этот roadmap содержит:
> - v2 polish (post-rewrite refinement)
> - v1 legacy items (reference / migration source)
> - Open architectural questions для v2

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)`** — единственная метрика
ценности любого пункта. Под v2 inhibitory paradigm: sync_error = Baddle's
stabilization quality under current input ≈ free energy F at equilibrium.

### Принцип: параметр с теоретической основой не выходит на переговоры

Если механика выводится из физической / биологической / математической модели
(Friston FEP, Hopfield/Ising, VAD, ВНС, SDT, нейрохимия) — она **остаётся** и
только калибруется на данных. Gate-решения («оставлять или убирать?») —
исключительно для ad-hoc механик.

---

## v2 (post-rewrite) polish

### Real chat CLI demo (~30мин)

Wraps existing components (Substrate.fresh + TextEncoder + LLMGateway +
MainLoop) в interactive script. Нужен running LM Studio или OpenAI endpoint.

### Wave engine events → dispatcher auto-wiring (~30мин)

MainLoop emits wave events каждый tick; currently consumer должен manually
route к Dispatcher. Add `MainLoop(dispatcher=...)` constructor arg.

### Tuning real-world parameters (data-driven)

После 1-2 нед use baddle-v2:
- Mode Blender prompt fragments — observe LLM responses, refine wordings
- PhaseMemory `recall_min_similarity` (default 0.92) — empirical adjustment
- Generator `sustained_pe_threshold` — calibrate к actual PE distribution
- HRV Path A weighting в state.body

---

## V1 features — port queue (под v2 paradigm)

Conceptual mapping каждой v1 механики на v2 substrate. Priority по value
для daily use.

### P1 — Biology-informed coupling matrix ✅ landed

Реализован в `core/couplings.py::CouplingMatrix.biology_init()`. См. commit `803c482`.

V1 RGK имел explicit cross-axis dynamics. V2 couplings сейчас random
Gaussian — chem axes drift independently. Biology-informed initial w_ij
делает явными:
```
gain↔hyst:                 −0.3   (DA-5HT mutual inhibition)
gain↔aperture:             +0.3   (catecholamines co-activate)
plasticity↔novelty inputs: +0.4   (ACh learning rate)
damping↔всё chem:          −0.1   (GABA inhibits)
```

Balance invariant `(DA·NE·ACh)/(5HT·GABA)≈1.0` emerges из Hopfield
equilibrium с правильным w. Не enforced externally.

Implementation: `core/couplings.py` add `biology_init()` constructor mode.

### P2 — DMN (idle-time autonomous probing) ✅ landed

Реализован в `process/dmn.py`. Runtime integration в `api/runtime.py::tick()`.
См. commit `f2ecc1c`. Triggers scout автоматически после idle threshold.

V1 — background runners (pump/scout/dmn_deep_research) during idle.
V2 — extend Generator (Layer 3d). Current G1 (counter_wave для PE).
Add:

- **G4 probe** — LLM probe когда idle_seconds > N + low PE («что у тебя сейчас?»)
- **G6 imagination** — predictive rollouts (sample N futures, pick lowest F)
- **G8 novelty** — random K perturbation когда stuck в attractor

Trigger gate: `idle_detector(last_user_event_ts, recent_dispatcher_signals)`.

### P3 — Scout ✅ landed

Реализован в `process/scout.py` + UI 🔭 button. См. commit `5080a87`.
Verified novelty 0.966 в preview test.

V1 — `sample_in_embedding_space` + novelty gate + LLM gen.
V2 — inverse `graph.retrieve_similar`:
1. Sample random vector в embedding space
2. `graph.retrieve_similar(vec, top_k=1)` → cosine к closest existing
3. Если `1 - closest_sim > novelty_threshold` → LLM gen probe → add node

Implementation: `process/scout.py` standalone primitive. Called by DMN G4
или manually через UI.

### P4 — Pump ✅ landed

Реализован в `process/pump.py`. POST /api/pump. См. commit `a93b34f`.
Iterative с redundancy gate (stops if LLM repeats).

V1 — iterative LLM elaboration of node chain.
V2 — `pump_node(graph, idx, encoder, llm_gateway, depth=3)`:
1. Get node text + RAG context (retrieve_similar)
2. LLM «развей мысль» с substrate prefix
3. Add child node, edge `branched_from`
4. Recurse `depth` times или until LLM doesn't add novelty

Implementation: `process/pump.py`.

### P5 — Collapse / consolidate ✅ landed

Реализован в `process/consolidate.py`. POST /api/collapse. См. commit `cc192a6`.
Pairwise cosine clustering + LLM summary + archive.

V1 — night cycle clusters similar nodes → synthetic single.
V2 — embedding cluster + LLM summary:
1. `find_clusters(graph, threshold=0.85)` через pairwise cosine
2. Для каждого cluster: LLM summarizes
3. Add synthetic node, mark cluster `scope='archived'`

Implementation: `process/consolidate.py`. Trigger nightly через TimeWaves
circadian phase или manually.

### P6 — UI parity: trajectory chart + wave thoughts panel + activity timeline ✅ landed

3 chunks: trajectory sparkline (commit fa33a53), activity timeline
(1f01693), wave thoughts panel (fb12d09). Все wired в Flask UI.



V1 имел:
- Mini sparklines (HRV, balance) в header
- Wave thoughts panel — separate detailed event log с context
- Activity timeline — chronological all events

V2 чанками:
- Tick state history (deque последних N) → SVG mini-chart в Resonator
- Wave events panel — отдельный section с filter by kind
- Activity timeline — query ActionGraph + dispatcher.recent_committed +
  recent_interventions → unified time-sorted list

### P7 — Goals / tasks (~5-8ч substantial)

V1 — task creation + tracking + completion → posteriors update.
V2 — Action graph supports nodes type='goal' и 'task' (uses extras для
state). UI: create form, list view, complete button → push `SensorReading`
kind='task_completion_event' (median_baddle.json mapped → gain 0.4, agency 0.5).

### P8 — Briefings (~3-5ч)

V1 — morning/evening summary cards.
V2 — TimeWaves circadian phase trigger → LLM summary of substrate state +
recent events + posterior drift. Add к graph как node type='briefing'.

### P10 — UI styling в стиле v1 (~3-5ч)

V1 UI был visually rich: header brand + HRV mini-chart sparkline, tabs
(Assistant / Goals / Lab / Wave Dashboard), card-rendered events, settings
modal, mockup-styled main view.

V2 текущая UI — functional но minimal (dark mono + grid). Visual upgrade:
- Header brand panel (logo + HRV chart sparkline + LLM status)
- Tab navigation (chat / state / lab / dashboard)
- Card render для events / scout thoughts с hover details
- Settings as modal (currently inline)
- More visual hierarchy, breathing space

Reference: v1/templates/index.html + v1/static/css/style.css. UI assets
preserved для reference.

### ❌ P9 — Real chat CLI demo

Dropped 2026-05-11. UI sufficient.

---

## v1 legacy (reference / migration)

### Soul migration script (v1 → v2)

Когда понадобится мigrate personal state:
- Export v1 graph.json + median_baddle.json + posteriors → JSON
- Map к v2 `Substrate.from_dict()` schema
- Bootstrap baddle-v2 с migrated soul

Не блокер — v2 can start fresh.

### v1 deferred items (cancel если v1 пойдёт в архив)

- `detect_evening_retro` расширить — v1 capacity polishing
- Forgotten-to-wire backends — Pattern viewer / Valence chart / Goal detail /
  Sensor lab / HRV setup wizard / 4F view (~7-12ч total)

---

## Decisions (still relevant)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| `chat_history.py` trim | **Не trim** — UI persistence complementary с workspace | Истории чата перегрузят UI/диск |
| EN i18n strategy | **Defer до B2C** — single-user RU production | Second EN user materializes |
| LLM integration tests | **Mocks adequate** для current pace | Mock-only test miss настоящий regression |

---

## Backlog wishlist (v2 statuses)

13 items от 2026-05-11 paradigm-shift discussion:

| # | Item | Status |
|---|------|--------|
| 2 | Прокинуть книгу в wave (обучить) | 🆕 future enhancement |
| 3 | NASA task load index | 🆕 future projection |
| 4 | Задачи на временной шкале вперёд | 🆕 future ActionGraph schema |
| 10 | HRV aggregate для юзера | 🆕 future UI |
| 13 | Строить план по задачам утро/вечер | 🆕 future application |

---

## Backlog (post-v2 features)

### Memory / Reasoning

- **Beta-prior consumers (CI к решениям)** — ActionGraph node `confidence_ci`
  conservative gate (`ci_lower > 0.6` вместо `confidence > 0.6`). ~2-3ч.
- **Прогностическая модель expectation vs reality** — daily PE
  (commitment → closure diff). Substrate готов (Generator/PE tracking). ~3-5ч.
- **Dialog pivot detection** — embedding distance между messages
  (TextEncoder existing). ~2ч.

### UX / Workflow

- **Task progress live tracking** (~2-3ч)
- **Future-scheduled tasks** — `start_after: ts` + conditional triggers (~3-6ч)
- **Insight viewer (⭐ list)** — UI tab для bookmarks (~2-3ч)
- **`plan.create_from_text`** — natural-language → plan-object (~2ч)
- **Constraint expansion через LLM** — synonyms (~1-2ч)
- **Snapshot-якорь узора при перерыве** — restore prompt после break (~3ч)
- **Дыхательный режим** — [breathing-mode.md](breathing-mode.md) spec (~5ч)

### Эмоциональная модель

- **Модель Рассела (Valence × Arousal, 2D)** — UI-карта над valence + aperture (~3-4ч)

### Tools / Desktop

- **Слой действий** (calendar/weather/web.search) — separate session когда use case
- **Desktop notifications** — pystray + plyer (~2-3ч)

### Long-term

- **Glutamate** — 6-я ось substrate (rgk-spec §4). После real HRV data
- **Attention-weighted PE** — precision-weights per channel (classical Friston)

---

## 🤔 Открытые архитектурные вопросы (v2)

### #1 Mode Blender fragments tuning

Default fragments в `process/mode_blender.py` — placeholder. Refinement
требует real-chat data — какие wordings LLM лучше воспринимает.

### #2 PhaseMemory recall threshold

Default 0.92 — может быть слишком high (recall events rare). Real-world
data покажет.

### #3 Path A breath_phase quality

Hilbert-style extraction может быть noisy. Real Polar data покажет signal
quality. Если плохо — alternative (peak detection, low-pass filter).

### #4 PE-vector per axis (vs scalar magnitude)

Generator сейчас uses scalar `pe_magnitude`. PE-vector per axis даёт богаче
info — какая ось специфически failing predict. CounterWaveLayer уже использует
max-deviated axis, но Generator не пускает PE-vector в Signal context.

### #5 counter_wave secondary modes

CounterWaveLayer currently applies bias offset (mode A). Future variants:
- Mode B: phase dynamics K perturbation (shake oscillator coupling)
- Mode C: LLM probe question (route к chat через Dispatcher → Graph)

Pilot когда есть accumulated PE patterns + real chat data.

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec, portable к v2
- [card-branching-design.md](card-branching-design.md) — v1 UI feature spec
- [audit-playbook.md](audit-playbook.md) — methodology, portable
- [wave-overlay-spec.md](wave-overlay-spec.md) — **mostly obviated under v2** (см. file header)
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
