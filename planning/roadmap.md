# Roadmap

> 🗺 **Status (2026-05-11):** baddle-v2/ rewrite landed — ~50 commits ahead,
> **475 tests passing**, ~10k LOC Python + ~1.5k LOC JS/CSS. P1-P8 (port
> queue) + W1-W9 (architecture sweep) + full-cycle integration test landed.
> P9 dropped, P10 ✅. См. [target-architecture.md](../docs/target-architecture.md)
> blueprint + memory `project_v2_layer1_landed_20260511.md`.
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

## ⚠️ Углы срезаны (known limitations / shortcuts)

Записано 2026-05-11 в честный assessment. Что не landed properly при rewrite.

### Architectural shortcuts

#### Body phases subject to amplitude Langevin ✅ fixed (W1)
State vector flat layout (`chem + aux + body cos + body sin`) — body cos/sin
units подвергались Langevin gradient с anchor (anchor pulled к 0). Fixed в W1:
`langevin_step` zeros grad/noise на body indices [n_amp:]. Body unit-circle
invariant preserved. `Generator.predict_next` refactored к use `langevin_step`
с σ=0 (DRY + body-freeze symmetry → no spurious PE artifact).
Regression tests в `test_body_unit_circle.py` (8 cases).

#### Anchor stabilizer α=1 hack
`E(S) = -½uwu - bu + ½α||u||²` с α=1 — needed чтобы equilibrium bounded.
Не явно biological. Pure Hopfield should рассчитывать на sgn-activation
boundedness. Анchor — pragmatic для continuous SDE.

#### Wave engine = «two views» концепция упрощена
Blueprint описывал РГК (numbers) + wave (patterns) как **two complementary
views на one resonator**. В v2 wave_observer наблюдает body phases substrate
напрямую — две views слились в один Hopfield. Concept of partner-substrate
с feedback loop (chem snapshot ↔ phase pattern) не реализован напрямую.

### Generator extensions ✅ landed (W4)

**G4 wave-event-triggered LLM probe ✅** — Runtime.tick observes wave events;
on `kind=dissonance` с urgency ≥ 0.75 + 90s cooldown, calls `scout_fn`
(LLM probe). Generated node tagged `extras.trigger='wave_dissonance'`.

**G6 imagination rollouts ✅** — `Generator.imagine(state, couplings, ...)`
samples N noisy Langevin trajectories n_steps each, returns the one с
lowest final free energy. `Runtime.imagine()` wraps + JSON-safe summary.
`POST /api/imagine` body `{n_steps?, n_samples?, sigma?}`.

**G8 novelty injection ✅** — `Generator.detect_stuck()` watches PE variance
over recent window; when below `stuck_variance_threshold` for `stuck_min_ticks`
ticks, emits `Signal(kind="novelty")`. Runtime catches it и calls
`PhaseDynamics.perturb_K(magnitude=0.1)` — random symmetric K perturbation.
Independent cooldown от counter_wave.

### Kuramoto / phase dynamics — scale mismatch с V1

V1 RelationalResonator работал с **N=64 oscillators** (cortical microcircuit).
V2 phase substrate = **3 body rhythms** (breath/hr/typing) — другая абстракция.

| V1 feature | At N=3 | V2 status |
|---|---|---|
| Intrinsic velocity per-osc 1/√(2π) | ✅ scales | **Landed (W1)** — `DEFAULT_INTRINSIC_SCALE = 1/√(2π)` |
| STDP plasticity | Marginal — учит 3×3 K | **Landed (W2)** as current-time Hebbian variant (V2 symmetric K) |
| Ring topology + Gaussian locality | ❌ σ=√3·(2π/3)≈3.6 rad ≈ full coupling | **Skip** at N=3 |
| Dale's law E/I 80/20 | ❌ 2E+1I не biology-meaningful | **Skip** at N=3 |
| Homeostatic row normalization | Asymmetric K required (Dale's law) | **Skip** at N=3 |

**Defer ring/Dale/row-norm until phase substrate expands beyond N=3.** Adding
inert infrastructure at current scale = bloat. Если позже expand body phases
(e.g., add RSA / HRV peak / micro-rest channels к N≥10), revisit с port от
`v1/src/wave_engine/resonator.py` lines 130-242.

### Posteriors / learning

#### Couplings learning теперь wired (Hebbian per Runtime.tick)
2026-05-11: Hebbian update wired с lr=0.0005 + homeostatic clamp [-1, 1].
Cross-axis correlations теперь learnable через experience.

**Phase K Hebbian (W2 2026-05-11):** wired в Runtime.tick с lr=0.001 + clamp.
Current-time symmetric Hebbian: `target_ij = cos(φ_j - φ_i)`. V2's symmetric
K constraint precludes literal V1 STDP cross-time form (which requires
asymmetric coupling). Revisit if phase substrate expands к asymmetric K.

**Что осталось:**
- Real personal calibration через 1-2 нед daily use
- Sync_error trend tracking для validation что learning helps

### Sensory feedback loop

#### sync_error explicit endpoint ✅ landed (W3)
`Runtime.sync_error()` returns dict `{F, balance, pe_recent, pe_mean, pe_count, tick}`.
F = energy(state | couplings, bias, anchor) — Hopfield energy = Friston FEP
approximation. Exposed via `GET /api/sync-error`. UI panel renders F + PE
mean + balance numeric + yellow PE sparkline (recent 30 ticks).

#### LLM response quality feedback loop ✅ landed (W3)
`Runtime.submit_chat_feedback(node_id, rating, note?)` applies:
1. Bayesian update на graph node confidence (supports=positive)
2. Direct valence posterior nudge (target=0.7 positive / 0.3 negative,
   obs_var=0.3) — bypasses sensor pipeline (explicit user signal, не noisy)
3. Stores rating + ts + note в node.extras для audit trail

Exposed via `POST /api/chat/feedback`. UI thumbs 👍/👎 buttons inline с each
baddle_response message; click triggers refresh state.

Sentiment scoring / follow-up valence trajectory deferred (more elaborate
NLP). Single-feedback-per-response sufficient для MVP validation loop.

### Mode Blender / LLM context

#### Default fragments — placeholders
`process/mode_blender.py` DEFAULT_FRAGMENTS — generic English/Russian
mix («engaged drive», «volatile uncertain», etc.). Не tested empirically
с LLM responses. Wordings might confuse LLM или быть too abstract.

**Fix:** real-chat data → observe LLM response quality по flavor → refine
fragments.

### HRV pipeline quality

#### breath_phase noisy
`hrv_phase.breath_phase_from_rr()` — Hilbert-like analytic signal на
narrow band [0.15, 0.4]Hz. Может быть noisy при real RR data variation.

**Fix:** alternative methods (peak detection, low-pass filter) если real
Polar shows noisy phase.

#### typing_rate phase — placeholder
body[2] = typing phase. Не extracted от actual keystroke timestamps yet.
Идея: text input → keystroke intervals → phase oscillator (как breath).

### Counter-wave application

#### Mode A + B + C ✅ landed (W4 via Generator extensions)
`CounterWaveLayer` applies bias shift (mode A). Mode B (phase K perturbation)
folded в G8 novelty injection — `PhaseDynamics.perturb_K()` triggered when
Generator detects PE plateau. Mode C (LLM probe routing) folded в G4 —
Runtime watches dissonance events, fires scout LLM probe on high-urgency.

### Testing gaps

#### Real-LLM integration tests
Tests use mocked gateways (FakeGateway). Real OpenAI-compatible API
integration tests нет. Mock can miss prompt format issues или real LLM
behavior shifts.

**Fix:** integration test suite c local LM Studio (или small free model
сервис) для chat / scout / pump / collapse paths. Slow but valuable.

#### Path A integration в main loop tests
test_main_loop tests Path A injection method directly, не через real
HRV simulator + tick chain. End-to-end sensor → state.body verification
скудная.

### Migration / continuity

#### V1 → V2 migration script not landed
Blueprint mentioned export v1 posteriors / graph / phase memory → JSON
import для v2. Не реализован. V2 starts fresh.

**Fix:** одна сессия для migration script если решим preserve
накопленные personal data из v1.

### Visual / UX

#### UI styling polished ✅ landed (W6)
P10 visual upgrade. Header redesigned: gradient brand logo + version pill +
state label + valence sparkline + LLM status pill (ok/warn/err) + counts
+ settings cog. Settings modal с backdrop blur (replaces inline panel).
Card sections с hover transitions + subtle border + gradient bars
(glowing fills) + colored thought/event/timeline accents. Custom
scrollbar + responsive @media query (max-width 900px → single column).
CSS vars для palette: bg/elev/border/text/accent/positive/negative.
~500 LOC. Anti-bloat preserved — single-page composable, no tab nav.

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

### P7 — Goals / tasks / TaskTracker ✅ landed (all 3 chunks)

**Chunk 1 ✅** — domain primitives. `process/goals.py` (3 kinds: oneshot/
recurring/constraint + accumulators), `process/tasks.py` (lifecycle +
parent_goal edges), `process/activity.py` (TaskTracker session primitive
с advance_to_next).

**Chunk 2 ✅** — 18 API endpoints (`/api/goals/*`, `/api/tasks/*`,
`/api/activity/*` + `/api/tasks/next`). `Runtime.complete_task_with_
substrate_hook` nudges agency posterior (target=0.65) + valence (0.6).

**Chunk 3 ✅** — UI: TaskTracker panel (Complete/Next/Pause buttons +
goal context), Goals list с kind/category/instance counts, Tasks list
с status tags + parent goal text + touched flag. Substrate hook fires
на Complete click.

Power inputs (V/U/interest/contours per task) deferred — V1 had them feed
posterior calibration (estimation accuracy, capacity-aware briefing).
Revisit when daily-use real data shows need.

### P8 — Briefings ✅ landed

`process/briefing.py` — circadian-triggered LLM summaries. Morning ~7am
(phase ≈ 1.83), evening ~22pm (phase ≈ 5.76), ±0.25 rad tolerance window.
18h cooldown per kind (separate morning/evening trackers в Runtime).

Context aggregation: closed tasks/goals + autonomous thoughts (scout/pump/
consolidated) + chat count за last 24h. Prompt builds в-естественный язык
ask для 3-5 sentence summary. Adds graph node type='briefing' с extras
({kind, window_seconds, context_summary}).

Endpoints: `GET /api/briefings?kind=morning&limit=N`, `POST /api/briefings/<kind>`.
Auto-trigger в Runtime.tick when LLM gateway configured (api_url + key)
и circadian phase enters window — failed LLM call silently skipped к
prevent tick breakage.

UI: Briefings panel в Goals tab (top), color-coded cards (amber morning,
violet evening), manual trigger buttons + status indicator.

### P10 — UI styling ✅ landed (W6)

Visual upgrade. Header gradient brand + valence sparkline + LLM status pill,
settings modal overlay (replaces inline), card sections hover + glowing
bars, custom palette via CSS vars, responsive @900px. Tab navigation
deliberately **skipped** per anti-bloat discipline (single-page composable
preserved).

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

### V1-parity items не landed (optional)

- **Daily snapshot infrastructure** (~4-6ч) — foundation для V1 Outcome
  Dashboard 5 sub-tabs (Sync/Chem/Spread/Calibration/PE long-term trends).
  Currently tick_history bounded к last 200 — need daily aggregates persisted
  к soul (mean F, mean PE, posterior μ snapshots per day).
- **Rich multi-section briefing cards** (~2-3ч) — V1 `morning_briefing` имел
  sleep/recovery/energy/goals/yesterday-recap sub-sections. V2 generates
  single-block text. Could refactor briefing prompt → multiple LLM calls
  с structured output, render as nested cards.
- **precision_profile 4F chip** (~2-3ч) — V1 had Fight/Flight/Freeze/Fawn
  stress profile (separate LLM call + popover). V2 only has flavor + chips.
- **Click-popovers на chips** (~30 LOC) — currently tooltips only. V1 had
  modal popovers с full descriptions / value lists / drill-down.
- **HRV simulator sliders panel** (~1-2ч) — V1 had HR/coherence/activity
  sliders для exploring response. V2 only on/off toggle.
- **V1 → V2 migration script** (~3-4ч) — Blueprint mentioned. Не landed.
  Required если хочешь preserve старые posteriors/graph/phase_memory.
- **Real-LLM integration test suite** (~3ч) — covered в § Testing gaps выше.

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
