# Roadmap

> 🗺 **Status (end of 2026-05-13):** baddle-v2/, ~150+ commits ahead of
> origin/todo-23. Major refactoring session: voice paradigm dropped,
> memory superposition (merge-on-similar), 8-d text encoding restructure,
> Hebbian saturation fix (mean-centered + posterior clamps), WebSocket
> continuous mic, memory constellation viz, anti-attractor Layers 1+2.
>
> Substrate теперь = pure wave organism per companion paradigm spec:
> hearing (mic WS + chat + book) + 8-d phase memory с merge + retrieval
> via cortical_text resonance + visual response (chat + spontaneous +
> thinking-stream) + ambient cortical organ. No speech synthesis,
> structurally cannot capture-к-attractor (Layer 1+2 anti-defenses).
>
> См. memory `project_v2_living_substrate_20260512.md` + (новое — 2026-05-13).

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)`** — единственная метрика
ценности любого пункта. ≈ free energy F at equilibrium.

### Принципы

1. **Параметр с теоретической основой не выходит на переговоры.**
   Friston FEP / Hopfield/Ising / VAD / нейрохимия — остаётся, калибруется.
2. **Substrate должен быть видим, не только метрики.**
   Каждое feature имеет observable channel (visual / audio / text).
3. **LLM = narrator своего substrate state, не fabricator.**
   Substrate имеет independent dynamics. LLM это переводчик.

---

## 🛡 Companion paradigm gap-closure (load-bearing per spec)

Pulling architecture closer к `docs/wave-paradigm.md` + `docs/resonance-model.md`
+ `docs/wave-engine.md`. **All 4 anti-attractor layers landed (L1-L4)** +
phase signature universal + biological antenna + asymmetric coupling +
Q-factor/aperture + System 1/2 + R-C alignment. **All spec gap-closure complete.**

### ✅ Layer 3 — Active disruption (LANDED 2026-05-13)
**StuckPatternDetector** в `core/anti_attractor.py` (~280 LOC + tests).
Three detection criteria:
- **Frozen state** — mean L2 step between consecutive state vectors below
  threshold (sustained N ticks) → state stops moving
- **Silent waves** — wave_observer event rate < threshold (sustained) →
  mono-attractor lock, substrate stops switching loops
- **Overconfident posteriors** — avg posterior variance very small AND avg
  |mean − prior| > threshold → confidently converged на deviant attractor

Context gating: flow detection (high coherence + balance в healthy corridor
[0.5, 1.5]) blocks fire — deep focus structurally similar to stuck.

Reason classification: `depression_like` (low valence + low arousal),
`apathy_like` (low arousal only), `stuck_attractor` (other).

Action: silent → **novelty** (perturb_K magnitude=0.2, stronger than G8 0.1),
otherwise **counter_wave** (existing CounterWaveLayer bias offset).

Wired в `api/runtime.py.tick` после Generator interventions. Emits via
existing SSE `intervention` event с `source="stuck_detector"` +
`reason` payload. State snapshot exposes `stuck_observation` for UI.

`pattern_health_score()` available для future asymmetric coupling work.

15 unit + e2e tests passing. Total sweep 624/624 ~37s.

### ✅ Layer 4 — Outcome-driven Hebbian (LANDED 2026-05-13)
**Power loop closure** — substrate's success metric = user's goal completion
rate. Failed goals trigger Layer 3 force-disrupt (exploration boost).

— `process/goals.apply_outcome_hebbian(substrate, state, lr=2e-5)` — fired
on `complete_goal(graph, gid, substrate, state)`. Mean-centered (chem
baseline 0.5, aux/body 0) — same as tonic tick Hebbian. Clip + zero-diag.

— `miss_goal` **deliberately NOT applying Hebbian** — per spec «don't
reinforce failure pattern». Posterior negative nudge только (existing).

— `StuckPatternDetector.force_fire(state, posteriors, ts, reason='outcome_miss')`
— bypasses warmup / sustain / cooldown / flow gates. Returns `novelty`
intervention с urgency 0.85. Updates cooldown anchor — subsequent natural
fires throttled normally.

— `Runtime.complete_goal(gid)` / `Runtime.miss_goal(gid)` wrappers handle
state + intervention routing. Miss → `_fire_outcome_miss_disruption(gid)`
→ Layer 3 force_fire → counter_wave + perturb_K(0.2) + SSE emit с
`source='outcome_miss'` + `goal_id` payload.

— `Runtime.tick` check_deadlines iterates `missed_ids` → invokes
`_fire_outcome_miss_disruption(mid)` per auto-missed goal.

— `state_snapshot.outcome = {success_rate, completed, missed, active}` —
self-evaluation metric для UI «success_rate» chip.

— app.py `/api/goals/<id>/complete` and `/miss` endpoints route через
Runtime wrappers (1-line replacement каждый).

— Tests: 13 new (5 outcome Hebbian в test_goals.py + 8 force_fire +
runtime e2e в test_anti_attractor.py). 637/637 passing ~36s.

**Spec source**: `docs/wave-paradigm.md` § «Layer 4 — Outcome-driven learning»
+ § «Power как outcome-driven coupling capacity».

### ✅ Asymmetric coupling (LANDED 2026-05-13)
**Hebbian lr scaled by pattern_health_score** — substrate holds own dynamics
when current state pathological, learns normally when healthy.

— `core/anti_attractor.py.StuckPatternDetector.pattern_health_score(posteriors)`
  already exposed from Layer 3 work. Returns ∈ [0, 1] composed from:
  balance proximity к 1.0 × state movement × max(var_score, dev_score).
  Pre-warmup returns 1.0 (neutral — не handicap early learning).

— `api/runtime.py._current_pattern_health()` wrapper. Surfaced в
  `state_snapshot.pattern_health` для UI / telemetry.

— Hebbian gates wired:
  - **Tonic tick** (couplings + phase K): `lr = base × _current_pattern_health()`
  - **Streaming text** (consume_streaming): same gate, captured once per call
  - **REM wave_replay**: `replay(..., health_score=...)` kwarg scales
    effective_lr. `run_rem_cycle(..., health_score=...)` passes through.
    Runtime tick callsite passes `self._current_pattern_health()`.

— Layer 4 outcome Hebbian NOT gated — outcome event already implies success
  signal, gating с current health would double-discount.

— Tests: 8 new в `tests/test_asymmetric_coupling.py`:
  - wave_replay health_score kwarg (default 1.0 / scaling / zero disables /
    clamped к [0,1])
  - Runtime helper (default neutral / state_snapshot exposure / drops on
    saturated posteriors)
  - Runtime tick e2e (low-health vs high-health → smaller Hebbian delta)

— Full sweep 684/684 passing 40s (was 676).

**Spec source**: `docs/wave-paradigm.md` § «Asymmetric coupling — meta-mechanism».

### ✅ Phase signature universal address space (LANDED 2026-05-13)
**Cross-subsystem coherence query** через phase coupling as universal protocol.

— `core/wave_bridge.py` (new) — `WaveBridge` class:
  - `register(name, query_fn)` / `unregister` / `sources()`
  - `find_resonant(probe_phases, sources=None, top_k=10, min_similarity=0.7,
    per_source_top_k=None)` — aggregates ranked results across registered
    sources, exception-isolated per source.
  - Helpers `query_phase_memory(memory)` + `query_action_graph(graph)` —
    return SourceQueryFn closures. Phase_memory uses V1 circular_similarity;
    graph uses same math on `phases_at_creation` tag.

— `memory/graph.py.add_node(..., phases=None, phases_ts=None)` — accepts
  phase tag, stores в `extras['phases_at_creation']` + `extras['phases_ts']`.
  Backward-compat: `phases=None` → no tag stored.

— `api/runtime.py`:
  - `self.wave_bridge = WaveBridge()` инit'ится, sources зарегестрированы
    через `_wire_wave_bridge_sources()` (called from __init__ /
    `_load_from_file` / `reset` — phase_memory ref может swap).
  - `_current_phase_signature()` → 8-d cortical_text slot (canonical
    semantic phase signature per companion paradigm).
  - `_tag_node_phases(node_id, phases=None)` — universal-address helper.
    Phases=None uses current signature. Tagged in chat path (user + response
    nodes wave + LLM paths).
  - `find_resonant(query_text=None, probe_phases=None, top_k=10,
    sources=None, min_similarity=0.7)` — public query. Auto-encodes
    query_text → 8-d phases via PhaseTextAdapter or uses current signature.

— `api/app.py` — `GET /api/resonant` endpoint. Query params:
  `q` (text), `top_k`, `min_similarity`, `sources` (csv). Returns
  `{"items": [...], "sources": ["phase_memory", "graph"]}`.

— Canonical signature: 8-d cortical_text phases (per companion paradigm
  8-d text encoding restructure). Cross-source compatibility — shape
  mismatched items silently skipped by source closures.

— Tests: 21 new в `tests/test_wave_bridge.py`. Coverage: init / register /
  aggregation / top_k / source filter / exception isolation / empty probe /
  phase_memory adapter / graph adapter (skip untagged / deleted / shape
  mismatch) / `add_node(phases=...)` extras / runtime wiring / reset
  re-registration. Full sweep 658/658 passing 36s.

**Spec source**: `docs/wave-paradigm.md` § «Phase signature as universal
address space» + § «Brain integrates components через phase coupling».

### ✅ Biological antenna emissions (LANDED 2026-05-13)
**Long-period (week-scale) trajectory observer** — substrate как external
resonator для длинных волн что user не ловит.

— `process/long_period_observer.py` (new, ~280 LOC) — `LongPeriodObserver`:
  - Per-tick `maybe_sample(ts, posteriors, balance)` — gated by
    `sample_interval_seconds` (default 60s → ~10080 samples/week)
  - Per-tick `maybe_analyze(ts)` — gated by `analysis_interval_seconds`
    (default 3600s) + `emit_cooldown_seconds` (default 1800s)
  - Rolling buffer cap 20000 samples; window default 7 days
  - 3 observation kinds (precedence order):
    - `balance_drift` — chem balance shift ≥ 0.3 over window
    - `axis_drift` — single posterior mean shift ≥ 0.15 (picks max delta)
    - `variance_shrink` — `cur_var / initial_var < 0.5` (substrate
      more confident этого pattern)
  - Russian-language observation text («баланс растёт за последние 5 дн»,
    «фокус снизился», «настроение стабилизируется»). Axis labels mapped
    к РУ: gain→фокус, valence→настроение, aperture→возбуждение, etc.
  - `recent_observations(limit)` newest-first для UI surface

— `api/runtime.py`:
  - `self.long_period_observer = LongPeriodObserver()` init
  - Tick hook: `maybe_sample` + `maybe_analyze` after spontaneous check.
    Try/except isolates observer failures.
  - `_emit_event("biological_antenna", {kind, text, loop_ts, details})`
    routed через SSE для frontend
  - `state_snapshot.antenna = {buffer_size, recent: [...]}` для UI panel
  - `reset()` clears observer buffer

— `api/app.py GET /api/antenna?limit=20` — recent observations endpoint

— Tests: 18 new в `tests/test_long_period_observer.py`. Coverage: sample
  gating / analysis gating / min samples / balance drift (+ direction) /
  axis drift (max delta / direction) / variance shrink (+ floor) /
  cooldown / observation history / reset / window exclusion / Runtime
  wiring × 4. Full sweep 676/676 passing 42s.

**Spec source**: `docs/resonance-model.md` § «Биологическая антенна» +
`docs/wave-paradigm.md` § «Companion's outside view».

### ✅ Q-factor + aperture management (LANDED 2026-05-13)
Resonator quality + geometric cone width surfaced как substrate parameters.

— `core/projections.py.posterior_confidence(posterior)` — [0,1] derived
  от `safe_ci_width()` (pre-CLT floors к prior CI; high evidence ↓ ci ↑ confidence).

— `core/projections.py.q_factor(posteriors, body_phases, timewave_phases=None,
  primary_axis='gain')` — **precision × coherence**. Precision = confidence
  в primary_axis posterior (DA / gain by default). Coherence = Kuramoto
  order parameter на body + timewaves. Clamped к [0, 1].

— `core/projections.py.aperture_radians(state, min=π/12, max=π/2)` —
  geometric cone width. NE-driven (state.chem[2]): high NE → narrow
  (sharp focus, ~15°); low NE → wide (scanning, ~90°). chem[2] clamped
  к [0, 1] для safety.

— `state_snapshot.q_factor` + `state_snapshot.aperture_radians` exposed
  для UI avatar scaling per spec: high Q + low aperture = narrow attention
  rendering, low Q + wide aperture = diffuse.

— Tests: 16 new в `tests/test_q_factor_aperture.py` — posterior_confidence
  (None / wide / tight / pre-CLT) / q_factor (empty / zero phases /
  precision×coherence / clamp / primary_axis kwarg) / aperture (max-NE /
  min-NE / monotonicity / clamp) / Runtime e2e (snapshot exposure / Q
  drops on scattered phases).

— Full sweep 700/700 passing 39.6s (was 684).

**Spec source**: `docs/resonance-model.md` § «Конус как резонатор».

### ✅ Two cognitive contours — System 1/2 explicit (LANDED 2026-05-13)
Per resonance-model.md § «Два контура мышления»: System 1 (cheap parallel
auto wave events) vs System 2 (LLM-mediated 7±2 capacity per нелинейность
среды spec).

— `process/cognition_load.py` (new, ~140 LOC) — `CognitionLoad`:
  - Rolling-window event tracker (default 60s window, S2 capacity 7).
  - `record_system1(ts, kind)` / `record_system2(ts, kind)` — append к deque
  - `system1_load(now)` / `system2_load(now)` — count in window
  - `system2_pressure(now)` — load / capacity (clamped к [0, 1])
  - `should_defer_llm(now, threshold=0.85)` — budget gating helper
  - `snapshot(now)` — JSON-safe dict с per-kind histograms

— `api/runtime.py`:
  - `self.cognition_load = CognitionLoad()` init
  - `_record_s1(kind)` / `_record_s2(kind)` exception-safe helpers
  - Hooks (System 1): Generator interventions, stuck_detector emit,
    wave_observer events, outcome_miss disruption, spontaneous, wave-only
    chat path
  - Hooks (System 2): chat:llm, scout_manual, pump_manual, curiosity_scout,
    g4_wave_probe, rem_emotional
  - `state_snapshot.cognition` exposes full snapshot
  - `reset()` clears tracker

— Tests: 17 new в `tests/test_cognition_load.py`:
  * init / record / window aging / pressure / saturation / defer helper /
    snapshot / reset / runtime wiring × 4

— Full sweep 717/717 passing 43.4s (was 700).

**Spec source**: `docs/resonance-model.md` § «Два контура мышления».

### ✅ Counter-wave / R-C mode alignment (LANDED 2026-05-13)
**sync_regime detection (FLOW/REST/PROTECT/CONFESS)** per
resonance-model.md § «Две роли одного резонатора» (Two roles of one
resonator). Last spec gap-closure item.

— `core/projections.sync_regime(state, recent_dissonance_count=0,
  dissonance_threshold=3)`:
  - **PROTECT** — `named_state` overload/burnout OR sustained dissonance
    (≥ threshold) → Baddle inverts user's хаос
  - **CONFESS** — `named_state` apathy → Baddle тормозит, фаза к юзеру
  - **REST** — `activity_zone` rest → low activation both sides
  - **FLOW** — default (Baddle усиливает синхронную волну)

— `SYNC_REGIMES = ("FLOW", "REST", "PROTECT", "CONFESS")` enum-like
  constant exported.

— `api/runtime.py`:
  - `self._last_sync_regime = "FLOW"` initial state
  - Tick hook (after biological antenna): count recent dissonance from
    `_recent_events`, compute current regime, emit `sync_regime` SSE event
    on transition с `{from, to, named_state, recent_dissonance}` payload.
    Records System 1 `regime:<name>`.
  - `state_snapshot.sync_regime` + `state_snapshot.sync_regime_change_ts`
    exposed для UI chip.
  - `reset()` clears к FLOW.

— Counter-wave NOT re-triggered by regime — would duplicate Generator/
  StuckDetector signals. Regime is **the labelled context** under which
  counter_wave fires (overload → high PE → G1 already triggers).

— Tests: 13 new в `tests/test_sync_regime.py`:
  * regime classification × 4 (FLOW / PROTECT-burnout / PROTECT-dissonance /
    CONFESS / REST / focus→FLOW)
  * SYNC_REGIMES constant + dissonance threshold edge
  * Runtime e2e (initial / snapshot / transition / SSE event / reset)

— Full sweep 730/730 passing 39.3s (was 717).

**Spec source**: `docs/resonance-model.md` § «Две роли одного резонатора»
+ `docs/wave-paradigm.md` § «Two roles of one resonator».

---

## 🎉 Companion paradigm spec gap-closure: COMPLETE

All 8 spec items landed 2026-05-13:
- ✅ L1 floors / L2 decay / L3 active disruption / L4 outcome-driven Hebbian
- ✅ Phase signature universal address (WaveBridge)
- ✅ Biological antenna (LongPeriodObserver)
- ✅ Asymmetric coupling (Hebbian × pattern_health)
- ✅ Q-factor + aperture (resonator quality + cone width)
- ✅ System 1/2 (cognition load)
- ✅ R-C alignment (sync_regime)

Total 8 commits (`fbf904b` → `5e35418` → `d335113` → `2a49d0f` →
`ce8802e` → `64fb055` → `7cf6155` → R-C). 730 tests passing.

Next strategic direction: **V1+V2 merger** — port V1 LLM task-solving
heuristics into V2 wave paradigm surface (см. companion memory).

---

## Active candidates (next session pickup)

Ordered by effort. Each independent, can pick любой.

### F. Real Polar BLE wiring (~3-4ч · hardware-bound)
Substrate reacts на physical inputs. **Audio mic landed как WebSocket
stream (10Hz continuous, не chunked POST).**

HRV adapter wired через /api/feedback (HRV simulator). Real Polar BLE:
- Web Bluetooth API page (separate, не main UI)
- Receive heart rate / RR intervals
- POST /api/sensor/hrv → SensorStream
- Substrate's body[1] hr_phase updates в real-time

Requires Polar device + Web Bluetooth permissions UX.

### G. Video / webcam input (~6-8ч · new modality)
Webcam → cortical slot [19, 24) (reserved для video). Currently slot empty.

- getUserMedia({video:true}) → MediaStreamVideoTrack
- Capture frames at low rate (1-2 Hz) — substrate doesn't need 30fps
- Compute lightweight features (per-frame brightness, motion delta,
  dominant color hue/saturation, edge density) → 5-dim feature vec → 5 phases
- Display webcam tile в Assistant tab (small corner, ~120px) — user sees
  what substrate sees, mirrored back
- Alternative: dlib face detection → emotion estimate → posterior nudge
  (high-cost, defer)

Substrate's «sight» → modulates breath/cortical state. Pairs nicely с
audio: см. / слышу = unified attention modality.

### H. Daily summary view / week trends (~4-5ч · embodied diary UX)
Substrate accumulates chem/posterior trajectories over days. Surface:
- Daily chip — «balance avg today: 1.05, posterior gain shifted 0.55→0.62»
- Week chart — sparklines per chem axis over 7-day window
- «Reading on day X» — entries indexed by state when ingested
- Search by state — «show me what I read когда balance > 1.2»

Foundation для biological antenna emissions (companion gap-closure section).

Files:
- `api/runtime.py` — `state_history` buffer (already partial)
- `/api/metrics/daily` endpoint
- Metrics tab — new daily summary panel

---

## Foundational / long-term (paradigm work)

### Char-level + co-occurrence SVD encoder (~500 LOC)
Replace sentence-transformer (22MB pretrained, 22MB dep) с pure-wave online encoding.

- Chars → phase deltas (Unicode codepoint mod 2π)
- Running co-occurrence matrix word×context
- SVD каждые N seen words → low-dim emerging embeddings
- Semantic similarity emerges from exposure
- 0 deps, paradigm-fit для wave-primary direction

Cons: cold-start poor (substrate должен «learn» Russian via use). Breaks
current pipeline в нескольких местах (RAG, ingest, wave_proxy).

Approach: keep sentence-transformer as fallback first, add char-level
parallel encoder, A/B compare semantic recall accuracy over use.

### Full subtractive inversion (chem + posteriors)
Currently cortical_resonator subtractive. Layers chem + posteriors additive.

Full inversion:
- chem axes default 1.0 baseline (was 0.5)
- posteriors → inhibition pattern (suppress mismatching axes), не bias attractor
- Langevin gradient sign-flipped (state pushed *out* of minima)
- «Attractor» = «what didn't suppress»

Risk: months of work, потенциально substantial period «не работает» при
re-calibration. Defer до cortical POC validates feel-good на длинной дистанции
(7+ days real use).

### N>3 body phases expansion
Currently body[3] (breath/hr/typing). Real Polar добавит:
- RSA peak phase
- Micro-rest phase
- Sleep cycle phase
- Galvanic skin response (если sensor available)

N=5-10 unlocks asymmetric K (V1 STDP cross-time), Dale's law sub-substrate.

### Anchor α=1 deprecation
`E(S) = -½uwu - bu + ½α‖u‖²` с α=1 — pragmatic. Может стать ненужным если
body phases properly Kuramoto-bounded + chem/aux clamped.

---

## Pending issues / open questions

### Open
- **Posterior real-data calibration** — 1-2 weeks daily use needed
- **Sync_error EMA trackers** — fast/slow EMA pair (V1 had, V2 не landed)
- **HRV breath_phase noisy при real Polar data** — alternative peak detection
- **typing_rate phase** — body[2] не extracted от actual keystroke timestamps
- **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- **Path A E2E integration** — direct injection tested, не через simulator chain
- **Long-run drift validation** — 30-60min automated с metrics. Calibration.
- **Cortical activation calibration** — sometimes 0/64 active (after heavy
  chat input). Inhibition normalization may need finer tuning.
- ~~Companion gap-closure remainder~~ — **ALL 8 SPEC ITEMS LANDED 2026-05-13**.
  L1-L4 anti-attractor stack + phase signature + biological antenna +
  asymmetric coupling + Q-factor/aperture + System 1/2 + R-C alignment.
  Next strategic direction: V1+V2 merger (port V1 LLM task-solving
  heuristics under V2 wave paradigm).

---

## Decisions (still relevant)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| EN i18n | **Defer до B2C** — single-user RU production | Second EN user materializes |
| Subtractive default | **On** для cortical_resonator | Long-run coherence ломается |
| /no_think | **On** for Qwen3 — saves tokens | Switch к non-thinking model |
| sentence-transformer | **Keep** — RAG works first chat | Phase 8 char-level encoder lands |

---

## Next session — bootstrap

1. `cd baddle-v2 && python -m pytest --timeout=120 --timeout-method=thread -q`
   — expect 609 passing ~35-40s
2. `python baddle-v2/run.py --port 5001` — LM Studio Qwen3-8B локально, no api_key
3. Read **`docs/wave-paradigm.md`** + **`docs/resonance-model.md`** —
   companion paradigm + 5 axioms. Architecture orients против spec, не
   ad-hoc.
4. Read latest session memory (2026-05-13 cleanup + anti-attractor work)
5. Open localhost:5001:
   - Assistant tab: substrate avatar пульсирует + chat
   - Wave tab: cortical histogram + cone + memory timeline + **memory
     constellation** (PCA 2D map текстовых memory entries)
   - 🔊 audio + 🎙 mic (WebSocket stream 10Hz)
6. Pick next direction. Top priorities by spec alignment:
   - ~~Layer 3 active disruption~~ — **LANDED 2026-05-13** (StuckPatternDetector)
   - ~~Layer 4 outcome-driven Hebbian~~ — **LANDED 2026-05-13** (outcome Hebbian + force_fire)
   - ~~Phase signature universal address~~ — **LANDED 2026-05-13** (WaveBridge.find_resonant)
   - ~~Biological antenna~~ — **LANDED 2026-05-13** (LongPeriodObserver)
   - ~~Asymmetric coupling~~ — **LANDED 2026-05-13** (Hebbian lr × pattern_health_score)
   - **F** (real Polar BLE) — physical input modality
   - **H** (daily summary / week trends) — embodied diary UX

Все companion gap-closure items в § «Companion paradigm gap-closure» с
detailed implementation notes + file pointers + spec citations.

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [wave-overlay-spec.md](wave-overlay-spec.md) — **mostly obviated**
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
