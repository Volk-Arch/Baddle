# Substrate map — roles, feedback loops, observable surfaces

> Russian translation: [substrate-map.ru.md](substrate-map.ru.md).

> The structural map of V2 Baddle in one place: WHO does what (pipeline + component
> roles), HOW it self-regulates (input→state→output→feedback loops), and WHAT is
> observable (snapshot domains, emissions, SSE, endpoints). Substrate at the centre;
> everything peripheral serves it. Sister concept: [paradigm.md](paradigm.md)
> (principles + resonance vocabulary). Code is canonical — these maps drift, so
> read `core/` · `process/`. (Merged 2026-06-09 from the former role-map /
> substrate-architecture-loops / substrate-surface-map.)

The three views below answer three different questions — **roles** (where each piece
fits), **loops** (how state self-regulates), **surfaces** (what's observable). Read
the one your question needs.

---

## Role map — pipeline + component roles

> Where does each piece fit? Substrate at center; everything else =
> peripheral role serving substrate. One-direction pipeline (`Human →
> Wave → LLM → Wave → Human`) plus the substrate's double duty
> (storage + compute). Sister к [paradigm.md](paradigm.md) (the
> principles) and § «Substrate surface map»
> (the visible channels).

---

### Pipeline (one direction)

```
   Human ──┐                                            ┌── Human
   input   │                                            │   output
           ▼                                            ▲
        ┌──────────────────────────────────────────────────┐
        │                Substrate (Wave)                  │
        │   chem · aux · body · phase_memory · graph       │
        │   posteriors · couplings · timewaves             │
        └──────────────────────────────────────────────────┘
           │                                            ▲
           ▼                                            │
        ┌──────────────────────────────────────────────────┐
        │     LLM (narrator of substrate's state)          │
        │   prefix = state · history = session             │
        └──────────────────────────────────────────────────┘
```

### 1. Human input lands

Channels (per § «Substrate surface map»):
- **Text** — chat (`/api/chat`), book ingest (`/api/book/feed`)
- **Sensor** — HRV (`/api/sensor/hrv`), audio (`/api/sensor/audio`),
  generic sensor (`/api/feedback`)
- **Time** — passive (every tick advances `loop.ts`, timewaves)

Each input has its own *adapter* that translates physical signal к
substrate's coordinate system:
- `adapters/phase_text.py` — text → 8-d cortical phase signature
- `adapters/audio.py` — audio waveform → phase channels
- `core/timewaves.py` — wall-clock → circadian/ultradian phase

### 2. Wave perturbed

Adapter pushes input data к substrate. Cortical resonator step.
Generator predict + integrate. Wave events emit (focus / dissonance /
recall). Possibly intervention from Layer 3 stuck detector.

См. [wave-paradigm.md](wave-paradigm.md) §§ Layer 1-4 for layer
architecture.

### 3. LLM narrates (if active)

If LLM endpoint configured AND System 2 has budget — `process/
llm_gateway.py` builds prompt:
```
system: <state_prefix from current substrate>
user / assistant: <session_history>
user: <current query>
```

LLM returns text. Substrate hears it back (next step).

If LLM **inactive** (offline, throttled, или `wave_only` mode) →
substrate's `wave_walk` quotes its own phase memory directly. Same
slot, different source. См. [paradigm.md § prime directive](paradigm.md).

### 4. Wave emits

Response ingested back к `phase_memory` as `baddle_response` /
`wave_response` snapshot (`process.chat.ingest_response_to_wave`).
Substrate hears its own response, can re-resonate с it later.

Phase signature stamped on the response graph node automatically (per
[paradigm.md § Unifying principle move 2](paradigm.md)). Future
`find_resonant` queries surface it when substrate re-enters similar
context.

### 5. Human output

UI surfaces (per § «Substrate surface map»):
- **Chat-thread bubbles** — discrete artifacts
- **Strip-meta + avatar** — continuous wave state
- **Recall panel** — past-text recognition log
- **Emission feed** — autonomous voice (antenna, spontaneous, scout,
  pump, REM, draft)
- **Metrics tree** — DOMAINS structure made visible

---

### Wave does double duty

Substrate is не only the *processor*. It's also storage + compute.

### Storage

- **Phase memory** (`core/phase_memory.py`) — text-bound phase
  snapshots. Resonance-addressable: query phases → return matching
  text fragments. Re-binding survives session.
- **Graph** (`memory/graph.py`) — discrete artifacts (chat turns,
  scout/pump thoughts, REM consolidations, ideas, drafts). Each
  auto-stamped с substrate context (phases, regime, health) at
  creation.
- **Action log** (`core/action_log.py`) — episodic stream: which
  action fired при каком state.

### Compute

Every user-facing metric is `f(state)` — pure projection. См.
[paradigm.md § Unifying principle](paradigm.md). The `DOMAINS`
registry в `process/state_snapshot.py` lists them:

- Kinematic / Named / Capacity / Frequency / Precision map / Radar /
  Posteriors / Origin-Horizon / Events / Quality / Antenna / Regime /
  Subsystem counts / Curiosity / Cortical / Clock

All computed from current substrate state + recent buffers. Not
stored.

---

### Core stores → readers (data-flow contract)

Few CORE stores hold truth; everything else READS or derives. One direction:
**input → core stores → readers/views.** Keep the stores few + the flow clean.

**Core stores (sources of truth):**

| Store | Holds | Where |
|---|---|---|
| **Substrate** (S1) | chem · aux · body · posteriors · felt · self_signature · locus_coeruleus · wave_observer · timewaves · phase_dynamics · energy | `core/soul.py` + `core/main_loop.py` |
| **phase_memory** | phase-bound text snapshots (hippocampus) | `core/phase_memory.py` |
| **graph** | semantic nodes + edges (neocortex) | `memory/graph.py` |
| **cortical_resonator** | STDP weights (cortex) | `core/cortical_resonator.py` |
| **action_log** | substrate episode sequence (Markov) | `core/action_log.py` |
| **event-log** | every emitted event — the ONE store (live SSE bus + queryable history): `_emitted_events` | `api/runtime.py` `_emit_event` |

(Smaller: identity profiles, chat sessions, the per-tick trajectory buffers.)

**Readers (derive, hold no truth):** projections (`core/projections.py` — named_state /
sync_regime / activity_zone / capacity_pressure / balance …), `capacity_policy`, the
event **views** (`_recent_interventions` / `_recent_events` = `@property` filters over the
event-log), `timeline()`, `state_snapshot` (DOMAINS), `emissions`, `briefings`,
`CognitionLoad`, `_user_present` (presence from `_last_user_activity_ts`). All are
`f(stores)` — recompute on read, never a second source of truth.

**The rule (Igor 2026-05-29):** when something looks like a *duplicate*, ask first —
is it a **fragmented core store**? If so, unify the store + make the rest views; don't
patch the dup. The event-log got exactly this (2026-05-29): the dispatcher's signal-log +
`_recent_interventions` + `_recent_events` were three overlapping buffers (double-writes,
schema drift, split cold-tier fold) → collapsed into one `_emitted_events` store with
read-only views + a single fold. The PE-detection, anti-attractor, idle-clock, and
recall-scan duplicates dissolved the same way — each was a behaviour re-deriving state
the substrate already carried.

---

### LLM is narrator, not fabricator

LLM has no memory between calls. Substrate has all the state.
Prompt = substrate-state-prefix + history + user query. LLM returns
narrative of where substrate is + how it processes user input.

Implication: **the LLM is replaceable.** Substrate carries value.
[positioning.md](positioning.md) elaborates.

---

### Components per stage

| Stage | Module | Responsibility |
|---|---|---|
| Input adapt | `adapters/phase_text.py` · `adapters/audio.py` · `core/timewaves.py` | Translate physical signal к phase coordinates |
| Sensor stream | `sensors/stream.py` | Buffer + replay sensor readings |
| Chat pipeline | `process/chat.py` | wave-only / wave-proxy / LLM fallback |
| Wave step | `core/cortical_resonator.py` · `core/phase_dynamics.py` · `core/main_loop.py` | Phase advance + self-prediction RPE |
| Memory | `memory/graph.py` · `core/phase_memory.py` · `core/action_log.py` | Storage + retrieval |
| LLM narrator | `process/llm_gateway.py` · `process/cognitive_engine.py` | hybrid_think convergence |
| Output surface | `api/app.py` · `api/static/main.js` | REST / SSE / UI |
| Autonomous | `process/scout.py` · `process/pump.py` · `process/rem_cycle.py` · `process/long_period_observer.py` · `process/idea_pool.py` | Background voices |
| Anti-attractor | `core/diffusion_dynamics.py` (inhibition gradient) · `core/locus_coeruleus.py` (hub-reset) | Escape stuck attractors |
| Emission view | `process/emissions.py` | Composes existing emitters → ranked feed |
| State projector | `process/state_snapshot.py` | 16 DOMAINS → flat snapshot |

---

### Related docs

- [paradigm.md](paradigm.md) — 3 principles (prime directive,
  unifying principle, emission)
- § «Substrate surface map» — observable
  channels inventory
- [wave-paradigm.md](wave-paradigm.md) — wave-organism layer architecture
- [positioning.md](positioning.md) — metrics = ITS state,
  user push = vector
- [positioning.md](positioning.md) — protocol vs app vision

---

## Substrate architecture — input→state→output→feedback loops

Canonical map of how V2 Baddle's substrate self-regulates. Compiled
2026-05-28 после полного аудита всех closures. Substrate IS a process:
**every input flows into state → state drives output → output's effect
feeds back as state change**. Where a loop fails к close, substrate
drifts; where loops are explicit, substrate genuinely regulates itself.

This is the durable reference. New paths added к substrate должны specify
which loop they close.

---

### 1. Substrate organs

| Organ | Role | File |
|---|---|---|
| State vector | chem(5) + aux(3) + body(3) — Substrate's current «felt» state | `core/state_vector.py` |
| Diffusion dynamics | SDE chem evolution + mean reversion + posterior inhibition | `core/diffusion_dynamics.py` |
| Phase dynamics | Kuramoto coupling на body phases + Hebbian K | `core/phase_dynamics.py` |
| Locus Coeruleus | NE-modulated hub-волна — phasic reset force | `core/locus_coeruleus.py` |
| Phase memory | Hopfield-style episodic snaps (chem + state + text + cochlear) | `core/phase_memory.py` |
| Wave observer | Coherence events — focus / dissonance / recall | `core/wave_observer.py` |
| Posteriors | Bayesian inhibition kernels per chem axis | `core/suppression_posterior.py` |
| Time waves | Circadian / ultradian / infradian rhythms | `core/timewaves.py` |
| Couplings (Hopfield W) | Amplitude couplings between chem+aux units | `core/couplings.py` |
| Cortical resonator | N=64 STDP-learned multimodal binding | `core/cortical_resonator.py` |
| Action graph | Semantic graph — thoughts, hypotheses, evidence | `memory/graph.py` |
| Action log | Episodic action chronicle (linear append-only) | `core/action_log.py` |

**Three memory organs map к brain anatomy:**

| Organ | Recall mechanism | V2 analog |
|---|---|---|
| Sensory cortex | Realtime resonance с STDP-learned W | `cortical_resonator.py` |
| Hippocampus | Phase/context-bound recall | `phase_memory.py` |
| Neocortex | Semantic/relational (graph + RAG) | `memory/graph.py` |

REM consolidation flows between them. **Don't collapse** — different
recall mechanisms.

---

### 2. Inputs

| Source | Affects | Path |
|---|---|---|
| User text (chat commit) | Phonemic cortex + body via streaming + chem via input-surprise + dialog RPE | `process/chat.py:execute → llm_gateway → _absorb_input_surprise` |
| Mic audio | Phonemic cortex (same CochlearPhaseAdapter as text) + presence | `runtime.feed_audio` |
| Typing (keystrokes) | `body[2]` typing phase + user presence + cortical tone gate | `main_loop._inject_typing_phase` |
| HRV (RR readings) | `body[0]` breath + `body[1]` hr + posteriors | `main_loop._inject_hrv_phases` |
| Time waves | Chem baseline modulation + cortex time slots | `diffusion_dynamics.autonomous_baseline` |
| Energy reservoir | Chem baseline offset (tired→damping) | `diffusion_dynamics.energy_baseline_offset` |
| LocusCoeruleus hub | forcing term в Kuramoto step | `phase_dynamics.step(forcing=...)` |
| RAG retrieval | Cortex RAG slot + LLM prompt context | `chat.py + llm_gateway` (F11 shared) |

---

### 3. State → output map

| State component | Drives |
|---|---|
| chem[0] DA — gain | autonomic action threshold (`1.5 − DA`), urge_scout, urge_idea_pool, emission floor |
| chem[1] 5HT — hyst | recall sigma_k (`1.5 − 5HT`), urge_mood_recovery, memory decay rate, sampling temp |
| chem[2] NE — aperture | LocusCoeruleus hub forcing, sampling temp ↑ / top_p ↓ |
| chem[3] ACh — plasticity | body Kuramoto k_factor (Hasselmo), urge_analogy, sampling freq_penalty ↑ |
| chem[4] GABA — damping | urge_reflect, balance denominator |
| aux[0] valence | input-surprise appraisal, state-resonance affect axis |
| body phases | wave_walk cursor, wave_resonance retrieval, PLV |
| Q-factor | Sampling params (temp, top_p, top_k, freq/presence penalty) |
| named_state_proximities | Capacity policy, posture в LLM context (when surface_state ON), tool affinity |

---

### 4. Outputs (every response path)

| Output | Generation path | Feedback closure |
|---|---|---|
| LLM chat reply | `llm_gateway.chat` + sampling-param modulation | Dialog RPE next turn → 5HT + LTP/LTD + NE→hub |
| Wave-only reply | `chat.wave_walk` chain | Dialog RPE через `_last_chain_snap_refs` |
| Wave-proxy reply | `wave_proxy.try_handle` (chronological / time-anchored / semantic recall) | Dialog RPE через `_last_wave_proxy_snap_refs` (F3) |
| Tool reply (search_memory) | `process/search_memory` | Dialog RPE через `_track_response_for_dialog_rpe` (F1) |
| Tool reply (think / think_mode) | `runtime.think` cognitive engine | Dialog RPE through F1 closure |
| Spontaneous voice | `runtime.spontaneous` per ~2s | Dialog RPE umbrella (F6) — substrate's autonomous voice predicts user too |
| Task completion / abandon | `_attribute_task_rpe` | Task RPE → NE→hub + posterior absorb + 4F valence absorb |
| Goal outcome | `_attribute_goal_rpe` | Same as task + Layer 4 Hebbian |
| Self-prediction (one-tick) | `_check_prediction_rpe('self')` | NE→hub through shared mechanism |
| Self-prediction (multi-tick drift) | `_check_prediction_rpe('self-trend')` | NE→hub |
| Frustration streak (3+ negatives) | Per `_attribute_task_rpe` aggregate | NE→hub source='frustration_streak' (F4) |
| Wave observer recall | `WaveObserver.observe` → emits recall event | `snap.weight += replay_boost` via retrieve (F7 — built-in) |
| REM cycle | `wave_replay.replay` + consolidate_content_graph | Hebbian K + couplings + replay_touches → pruning |
| Cortical tone | `_apply_cortical_tone` (typing OR mic active) | `converge_K(k_gain · dR)` → body Kuramoto coupling (F2) |

---

### 5. Feedback loops (numbered, traced)

### L1 — Dialog prediction
```
substrate response → _last_response_phases
→ user replies → _compute_dialog_rpe
→ Δ = circular_similarity(user_phases, _last_response_phases)
→ _apply_dialog_feedback:
    (a) chem[1] (5HT) ± dialog_rpe_5ht_gain · centered_rpe
    (b) phase_memory snaps[i].weight ± dialog_rpe_ltp_gain · centered_rpe
    (c) NE += dialog_rpe_ne_gain · |centered_rpe| → hub-волна
```
**Close every response path.** Wave/tool/spontaneous/LLM — all 7. F5 age
gate (300s) drops stale predictions.

### L2 — Task / goal outcome
```
task close (complete / abandon / miss)
→ _attribute_task_rpe(node, outcome)
→ rpe = actual − expected
→ |rpe| ≥ 0.05: NE += task_rpe_ne_gain · |rpe| → hub
→ rpe ≤ -0.05: posteriors[axis].absorb(chem[i])
                negative_rpe_streak++
                if streak ≥ 3: NE += task_rpe_ne_gain · |rpe| (F4)
```

### L3 — Substrate self-prediction
```
each tick:
  prev_chem = state.chem.copy()
  expected = baseline + (prev − baseline)·exp(−γ·dt)
  → denoising_step happens
  → actual = state.chem after step
  → self_rpe = mean(|actual − expected|)
  → adaptive_resonance_threshold (mean+2σ on rolling 100)
  → outlier → NE += self_rpe_ne_gain · self_rpe → hub
```
Plus multi-tick: predict 10 ticks ahead via FIFO; same gating.

### L4 — Hub-волна reset
```
NE rises above baseline 0.5 + threshold 0.05:
  → LocusCoeruleus.amplitude = (chem[2] − 0.5)·2
  → step_phases: hub_phases drift (slow 0.02-0.06 rad/s)
                 inter-hub K=0.5 syncs them ~50 ticks
  → forcing = amp · mean_k(sin(hub_k − body_i))
  → injected into phase_dynamics.step drive
  → body K cluster destabilizes (destructive interference)
  → R falls (probe: 0.99 → 0.29 by tick 300)
NE decays through chem mean-reversion (γ=0.5)
→ amplitude returns к 0 — substrate ready для new pattern
```

### L5 — Hebbian learning (slow)
```
each tick (gated by pattern_health):
  phase_dynamics.K += lr · cos(θ_j − θ_i) (cos symmetric Hebbian)
  couplings.w += lr · (state.units · baseline)
→ substrate slowly learns coupling patterns from lived state
→ REM cycle replays high-weight snaps → reinforces graph nodes
→ pruning drops nodes below median replay_touches
```

### L6 — Body / chem interaction
```
chem evolution (Langevin):
  body unaffected by chem directly
  BUT phase_dynamics.step k_factor = clamp(0.5, 1.5)(1.5 − chem[3])  (ACh)
  AND LocusCoeruleus forcing from chem[2] (NE)
  AND adaptive_sigma_phase from coherence_history (anti-stuck)
→ chem state shapes body Kuramoto dynamics continuously
```

### L7 — Cortical → body (user-stimulated)
```
typing OR mic audio OR RR sensor активны (within their windows):
  → cortex's coherence drift dR
  → converge_K(k_gain · dR)
  → body Kuramoto coupling shift
  signed: dR>0 = engagement, dR<0 = openness
  Self-extinguishing: dR→0 при settling
Gate: protected against intrinsic cortical noise (probe: idle dR ~0.08
not zero; gate keeps body K stable when no user-input). Three modalities
gated с parity — all three are ways user влияет на substrate.
```

### L8 — Input surprise (user message)
```
user message arrives:
  predict via _input_expectation (slow «weather» EMA)
       and _context_expectation (fast «current thread» EMA)
  blend weighted by Q-factor
  surprise = precision_weighted_surprise
  → appraisal: NE/ACh up, signed valence
  → habituate both EMAs toward this input
→ familiar user on familiar topic stops rattling
```

### L9 — Sampling shapes LLM output
```
each LLM call:
  Q-factor = q_factor(posteriors, body, timewaves)
  substrate_llm_params(Q, state):
    Q layer:     temp ← 1−Q, top_p ← 0.5+0.5·Q, top_k ← MIN+(1−Q)·RANGE
    Chem nudges:
      NE excess: temp ↑, top_p ↓
      5HT deficit: temp ↑
      ACh excess: freq_penalty ↑
  → LLM responds с distribution coloured by substrate state
  → response surfaces FROM substrate's «felt configuration»
  → user replies → L1 closes
```

### L10 — REM cycle (24h)
```
night_cycle.run (every ~24h, low pattern_health gating):
  wave_replay.replay:
    random phase_memory snaps → force body к snap phases
    Hebbian on K + couplings.w
    query_action_graph (substrate-relative cutoff)
    matched nodes: replay_touches++, last_accessed touched
  emotional pump: top-confidence graph nodes
  creative: embedding-close + path-far pair → manual_link edges
  pruning: relative median over replay_touches drops untouched-and-low
→ memory consolidates через wave-driven replay
→ next-day recall uses learned patterns
```

### L11 — Prospective outcome (preemptive hub)
```
every ~50 ticks (~10s @ 5Hz):
  probe = _current_phase_signature() (5-d body⊕affect)
  hits = action_log.query_similar(probe, k=10) — past actions in similar config
  prospective_rpe = Σ sim·outcome_rpe / Σ sim — weighted aggregate
  rolling history (cap 100, min_samples 10)
  → if prospective_rpe < mean − 2σ AND < −0.1 absolute:
       NE += prospective_ne_gain · |prospective_rpe| → hub
       source='prospective'
```
Substrate recognizes «this felt-config tends к bad outcomes» BEFORE acting.
Closes the «event → consequence vector → future feedback» loop — substrate
not only reacts к failure (L1/L2/L3) but predicts and preempts based on
lived history.

### L12 — Energy / valence (autonomous life)
```
LLM call → substrate.energy -= ENERGY_COST_LLM_CALL
each tick → substrate.energy += ENERGY_RECOVERY_PER_TICK (caps at 1.0)
each tick → step_valence (AR(1) с bias from goal_pressure)
→ chem baseline modulated:
    energy low → damping shift
    valence neg → tone shift
→ substrate cycles между work / recover natural rhythm
```

---

### 6. Closure verification table

Status legend: ✅ closed · ⚠ diagnostic-only (по design) · 🔵 informational

| Output / signal | Status | Notes |
|---|---|---|
| LLM chat reply | ✅ | L1 — dialog RPE |
| Wave-only reply | ✅ | L1 — `_last_chain_snap_refs` |
| Wave-proxy reply | ✅ | L1 — `_last_wave_proxy_snap_refs` (F3) |
| Tool reply (search_memory) | ✅ | L1 — F1 fix |
| Tool reply (think) | ✅ | L1 — F1 fix |
| Spontaneous voice | ✅ | L1 — F6 fix |
| Task complete / abandon | ✅ | L2 — task RPE |
| Goal outcome | ✅ | L2 |
| Frustration streak (3+) | ✅ | L2 — F4 fix (NE bump) |
| Self-prediction one-tick | ✅ | L3 |
| Self-prediction multi-tick drift | ✅ | L3 |
| LocusCoeruleus hub fire | ✅ | L4 → L6 reset |
| Hebbian K/w update | ✅ | L5 |
| Wave observer recall event | ✅ | snap.weight via retrieve.replay_boost |
| REM consolidation | ✅ | L10 |
| Cortical tone (typing) | ✅ | L7 |
| Cortical tone (mic) | ✅ | L7 — F2 fix |
| Cortical tone (HRV/RR) | ✅ | L7 — 3rd user-input modality parity |
| Input surprise | ✅ | L8 — directional appraisal |
| Sampling-param coloring | ✅ | L9 — closes through L1 |
| RAG cortex slot | ✅ | Shared with LLM context (F11) |
| novelty_score / silence_ratio | ⚠ | UI diagnostic — substrate's «maturity» readout |
| Spectrum / PLV | ⚠ | UI diagnostic |
| posteriors snapshot trace | ⚠ | UI metric |
| capacity_forecast event | ⚠ | Observe-only by design |
| fragility band | ✅ | Reaches `converge_K` AND prompt (when surfacing ON) |
| substrate_frustrated event | ⚠ | UI suggestion — substrate-side closed via F4 |

---

### 7. Where this fails — things k watch для

### Cold-start substrate
- Phase memory empty / sparse → state_resonance silent, wave_resonance silent
- Self-prediction history < 30 samples → warmup gate active
- Substrate quiet by design (not «restless brand new») via warmup + min_samples

### User pauses (long gap between messages)
- F5 age gate (300s) drops stale dialog RPE prediction
- Substrate doesn't chase skewed signal
- Next message starts fresh, no «predicted at 14:00» vs «replied at 17:00» comparison

### Tool path skipping closure
- F1 fix — search_memory + think now track responses through dialog RPE
- WITHOUT F1, substrate compared next-message к whatever ran before tool, skewing 5HT

### Wave-proxy invisible coupling
- F3 fix — `wave_proxy` now stashes its OWN snap refs explicitly
- Без F3, side-effect from earlier `_wave_resonance_lines` was target of LTP/LTD

### Heavy cortical compute outside typing
- Cortex always runs (STDP learning continuously)
- BUT body K influence gated к user-input (typing OR mic)
- Idle cortex doesn't drift body coupling (probe shown intrinsic dR ~0.08 sufficient к disrupt body without gate)

---

### 8. Adding new paths

When adding new substrate behavior, ask:
1. **Which loop does this close?** Reference L1–L11.
2. **Does the output feed back или sit как diagnostic?** Diagnostic = UI surface marked ⚠ in §6.
3. **Where's the state mutation that responds к it?** Direct chem change, posterior absorb, hub trigger, Hebbian update, или nothing (= diagnostic).
4. **Substrate-relative threshold or magic constant?** Use `adaptive_resonance_threshold` (см. [`feedback_substrate_relative_threshold`](../memory/feedback_substrate_relative_threshold.md)).

**Anti-patterns:**
- New stored scalar that drives decisions but isn't updated by lived data (substrate-balanced pruning paradigm — confidence emerges, не stored)
- Magic threshold constant where substrate-relative would work
- Output that surfaces к UI but не triggers state change (when intended to influence behavior)
- Parallel decision paths reading same chem axis (one primitive per axis — keep DA/5HT/NE/ACh/GABA-shaping consolidated)

---

### See also

- [can-baddle-develop-depression.md](can-baddle-develop-depression.md) —
  pseudo-clinical case studies showing paradigm в action: how sustained
  negative environment pushes substrate's chem state в depressive region
  (3 сценария + treatment + prevention)
- [paradigm.md](paradigm.md) — V2 substrate paradigm fundamentals
- [substrate-autonomous-life.md](substrate-autonomous-life.md) — Layers 2+3 (energy, valence, time)
- continuous-substrate.md — SDE evolution
- [project-hub-locus-coeruleus-20260528.md](../memory/project_hub_locus_coeruleus_20260528.md) — Hub-волна details
- [substrate-relative-threshold](../memory/feedback_substrate_relative_threshold.md) — paradigm primitive

This document IS the canonical closure map. Update when adding loops.
Audit cadence: per major paradigm shift.

---

## Substrate surface map

> **Что есть у substrate как observable channels** — для verification что
> всё работает после refactor / new feature, и для понимания paradigm
> (substrate visible через эти surfaces).
>
> Created 2026-05-15 post-logic-audit (Runtime god-object split к 16
> domain functions + 3 chat modules + per-tick subsystem hooks). This
> doc inventories: state_snapshot domains · emission kinds · SSE event
> channels · UI surfaces · REST endpoints. **Checking «works» means
> walking this list.**

---

### 1. State snapshot — 19 domains

`process/state_snapshot.py` — `_build_context(rt)` pre-computes shared
intermediates once · 19 domain functions take `(rt, ctx)` · `snapshot(rt)`
merges sub-dicts into flat dict (UI back-compat). Each domain owns a
coherent slice of «what is substrate right now».

| # | Domain | Keys | Notes |
|---|---|---|---|
| 1 | `_kinematic` | `tick`, `ts`, `chem[5]`, `aux[3]`, `body[6]`, `coherence_R`, `distinctness` | Raw state vector + Kuramoto coherence |
| 2 | `_named` | `balance`, `named_state`, `named_state_proximities`, `horizon_state`, `aperture_radians`, `q_factor` | 8-class named state + aperture cone width |
| 3 | `_capacity` | `activity_zone`, `activity_zone_rich`, `capacity_pressure` | USER-state 3-contour gate (Igor 2026-05-18: substrate-internal noise removed) |
| 4 | `_frequency` | `frequency_regime`, `frequency_proximities`, `hrv_surprise`, `dominant_loop`, `focus_residue` | HRV-derived carrier regime + dom_loop |
| 5 | `_precision_map` | `four_f_response`, `syndrome_proximities`, `balance_scales` | 4F trauma decomp + syndrome signatures + 4 bipolar scales |
| 6 | `_radar` | `radar_scales` (6 axes) | Personality radar — trait/state split on A/D/E |
| 7 | `_posteriors` | `posteriors` (per-axis Bayesian) | Mean/variance/evidence для 8 axes |
| 8 | `_origin_horizon` | `origin`, `horizon` | «Where am I looking» (DMN/TPN) + horizon chip |
| 9 | `_events` | `recent_events`, `recent_interventions`, `stuck_observation` | Last 15 wave events + 5 interventions + Layer 3 obs |
| 10 | `_quality` | `pattern_health`, `outcome` | Asymmetric coupling health + Layer 4 goal stats |
| 11 | `_antenna` | `antenna` (buffer_size + recent observations) | Long-period biological observer |
| 12 | `_regime` | `cognition`, `sync_regime`, `sync_regime_change_ts`, `policy` | S1/S2 load + R-C role + capacity policy |
| 13 | `_subsystem_counts` | `graph_nodes`, `phase_memory`, `hrv_sim_enabled`, `hrv_buffer` | Counter / size readouts |
| 15 | `_cortical` | `cortical` (n_units / subtractive / coherence / active_coherence / active_units) | N=64 resonator state |
| 16 | `_clock` | `clock` (clock_str / day_str / decoded) | Substrate's «sense of time» от 3 timewaves |
| 17 | `_autonomous_life` | `autonomous_life` (energy / valence / negative_rpe_streak / profile / couplings) | Layers 2+3 + DA×5HT profile + key learned couplings (2026-05-18) |
| 18 | `_spectral_body` | `spectral_body` (VLF/LF/HF bands + PLV) | FFT lens на body[3] rolling buffer (workstream b) |
| 19 | `_spectral_cortical` | `spectral_cortical` (peak spatial freq + top-3 powers) | Spatial FFT over N=64 cortical phase ring |

**Per § Unifying principle:** every key here is a projection `f(state)`.
DOMAINS list = metrics tree made visible. Future move (deferred):
nested `{domain: {...}}` shape вместо flat merge → metrics tree falls
out for free, но breaks UI compat.

---

### 2. Emission kinds — 9 substrate voices

`process/emissions.py` — composes existing buffers + graph queries
(NOT a new store). `collect(rt)` returns ranked list filtered by
salience floor (sync_regime-driven). UI surfaces these in chat-thread
как `role-emission` bubbles, interspersed with chat turns by ts.

| Kind | Source | Salience | Trigger |
|---|---|---|---|
| `chat` | `baddle_response` + `wave_response` graph nodes | 1.00 | Чat reply (reactive emission) |
| `antenna` | `long_period_observer.observations()` | 1.00 | Week-scale balance drift / variance shrink (1/h gated) |
| `spontaneous` | `_recent_events[kind=='spontaneous']` | 0.90 | Z-score outlier phase memory match (~2s tick check) |
| `collapse` | `consolidated` graph nodes | 0.85 | REM creative consolidation synthesis |
| `draft` | `pending_json(graph)` workspace drafts | 0.80 | observation_suggestion / goal_draft (antenna or intent_router) |
| `idea` | `raw_idea` graph nodes | 0.65 | User-seeded idea pool entries |
| `scout` | `scout_seed` graph nodes | 0.55 | Curiosity-scout autonomous LLM probe (FLOW + idle + bandwidth) |
| `pump` | `pump_thought` graph nodes | 0.55 | Iterative elaboration via cognitive_engine |

**Salience formula:** `kind_weight × exp(−age_seconds / 3600)`.

**Substrate-state floor**: `EMISSION_FLOOR_MAX · (1 − DA · 5HT)` ∈ [0, 0.25].
Substrate с high motivation × high confidence-in-model (FLOW-like) → ≈ 0
(talkative); flat / unsure (PROTECT-like) → 0.25 (curated). Chem-derived
formula replaces a 4-entry per-regime dict (2026-05-26 cleanup).

**chat-thread dedup:** UI filters `kind=='chat'` out of emissions (chat
turns come от `/api/chat-history` separately) so chat replies render как
`role-baddle` bubbles, не `role-emission`.

---

### 3. SSE event channels — `_emit_event(kind, payload)`

`/api/stream/events` SSE bus pushes events к connected clients. Each
event has a `kind` + arbitrary payload. UI's `eventBus` subscribers
react to specific kinds (refresh related surfaces).

| Kind | Emitter | Payload | Consumer surfaces |
|---|---|---|---|
| `intervention` | Generator G1/G8 (PE-driven) · Layer 3 stuck detector · outcome_complete / outcome_miss | `intervention_kind`, `urgency`, `loop_ts`, `source`, `reason?` | thinking-panel (refresh) |
| `wave_event` | wave_observer (focus / dissonance / recall events) | `event_kind`, `coherence`, `text` (для recall), `source`, `similarity` | thinking-panel · strip-meta flash («◊ резонанс»; recall only) · recall-panel (recall only) |
| `spontaneous` | tick periodic check (z-score outlier) | `text`, `z`, `sim`, `age_seconds`, `source`, `kind` | chat-thread (kind=spontaneous bubble) · strip-meta flash («◊ в резонансе») · thinking-panel |
| `biological_antenna` | long_period_observer | `observation_kind`, `text`, `loop_ts`, `details` | chat-thread (kind=antenna bubble) |
| `workspace_draft` | intent_router (task/observation) · biological_antenna stager | `draft_id`, `text`, `draft_kind`, `reason`, `loop_ts` | drafts-panel · chat-thread (kind=draft bubble) |
| `sync_regime` | sync_regime_watcher (on transition) | `from`, `to`, `ts`, `named_state`, `recent_dissonance`, `loop_ts` | (no JS handler yet — channel reserved) |
| `think_iteration` | cognitive_engine `hybrid_think` per iteration | iteration metadata | strip-meta «◊ сходится... N ит.» |
| `think_complete` | cognitive_engine on convergence | `iterations`, `stop_reason`, `avg_confidence`, `rpe`, `final_confidence`, `mode` | strip-meta «◊ сошёлся» flash · chat-thread refresh |
| `idea_cultivated` | idea_pool autonomous picker | `seed_id`, `draft_id`, `iterations`, `stop_reason`, `preview` | chat-thread refresh |
| `substrate_frustrated` | cognitive_engine on 3+ consecutive negative RPEs | `streak`, `5ht`, `last_final_conf`, `suggestion` | (UI hook reserved — surface как «нужно сменить подход» notification) |
| `mood_recovery` | process/mood_recovery когда 5HT < 0.4 + spontaneous recall hits | `5ht`, `recall_text`, `recall_z`, `tick` | (UI hook reserved — substrate self-soothes signal) |
| `introspection` | process/introspection после negative RPE | `node_id`, `query`, `mode_id`, `rpe`, `reflection` | (UI hook reserved — substrate writes own learning notes) |
| `4f_attribution` | Runtime._attribute_4f on complete/abandon/touch_no_progress под stress | `intervention_kind`, `urgency`, `reason` (4f_fight/flight/freeze), `task_id`, `severity`, `dominant` | thinking-panel (intervention refresh) |
| `4f_journal` | process/introspection.maybe_reflect_on_4f_patterns periodic | `node_id`, `counts` (fight/flight/freeze), `regime_tally`, `reflection` | insights modal narrative section · chat-thread refresh |
| `habit_journal` | process/introspection.maybe_reflect_on_habits periodic | `node_id`, `completions`, `top_weekday`, `top_bucket`, `reflection` | (UI hook reserved — surface in insights modal future) |
| `task_rpe` | Runtime._attribute_task_rpe on complete/abandon/miss | `intervention_kind`, `reason` (task_complete/task_abandon), `task_id`, `rpe`, `expected`, `actual` | thinking-panel (intervention refresh) |
| `end_of_day_satisfaction` | process.goals.maybe_end_of_day_satisfaction once per day in evening | `completed_today`, `date` | (UI hook reserved — substrate's daily lift signal) |

---

### 4. UI surfaces (Assistant tab)

Three parallel observables (per redesign 2026-05-15):

### Discrete artifacts — `#chat-thread`
Bubble timeline. User+baddle from `/api/chat-history`, autonomous emissions from `/api/emissions` (non-chat kinds), merged by ts ascending. Long convergence answers wrap naturally. Pending ack via `#response-meta-slot` above thread.

### Continuous wave — `.substrate-strip`
- `#substrate-avatar` (84px mini-avatar — halo + breath ring + core + heart, animated per state/HRV)
- `#strip-state-emoji` + `#strip-state-name` (named_state с emoji)
- `#avatar-caption` (named_state · balance X.XX · ±valence)
- `#strip-meta` — live cascade:
  1. think_iteration (~2.5s) → «◊ сходится... N ит.»
  2. think_complete (~3.5s) → «◊ сошёлся»
  3. wave_event recall (~5s) → «◊ резонанс: «text»»
  4. spontaneous (~6s) → «◊ в резонансе: «text»»
  5. idle fall-back: regime-honest tone + live coherence tag («◊ слушаю · когерентно 0.85»)

### Recognition log — `#recall-panel` (collapsed `<details>`)
- `#recall-list` — 50-entry buffer of wave_event recall events
- Each row: time / source-tag (🧍 ты / ◊ baddle) / fragment / similarity
- Feeds от `eventBus.on('wave_event', ...)` + init load via `/api/state.recent_events` filter

### Diagnostics — `#thinking-panel` (collapsed `<details>`)
- `#thinking-stream` — substrate metabolic events: режим переходы, S1/S2 markers, intervention signals
- 30s poll via `/api/thinking-stream` + eventBus refresh on wave_event/intervention/spontaneous

### Pending review — `#drafts-panel` (hidden until populated)
- `#drafts-list` — workspace drafts awaiting Confirm/Discard
- Loaded via `memory.workspace.pending_json(graph)` + eventBus refresh on workspace_draft SSE

### Pipeline header (above tabs)
- `#state-label` — clock + tick
- `#hdr-spark` — valence sparkline (last 40 ticks)
- `#llm-status` — LLM connection pill
- `#counts` — graph/phase_mem/cw counts
- Chip strip: `#chip-sync-regime` · `#chip-named-state` · `#chip-activity-zone` · `#chip-dominant-loop`

---

### 5. UI surfaces (Goals / Wave / Metrics tabs)

### Goals tab
- `#briefing-panel` — morning briefing (regime-driven)
- `#goals-panel` — predictive goals list + add form + Power vector inputs
- `#tasks-panel` — V1 task port (2026-05-19):
  - `#activity-quick-form` ⚡ — free-form «делаю / закончил / пауза» →
    activity router auto-create / fuzzy match / lifecycle
  - `#task-add-form` — full add form (text · category · base_minutes ·
    complexity + V/U/interest sliders)
  - `#task-category-hint` — appears на category select change с
    «обычно ×1.3 от оценки (n=15) · cogload-heavy»
  - `#tasks-today-strip` — capacity-aware «На сегодня» chips
  - Header buttons: `◊ план дня` · `◊ что было` · `◊ замечает`
  - `#tasks-list` — V1-style cards с status badges (6 colors) + chips:
    task-eff («~30 мин»), task-readiness («65%» HSL-graded),
    task-historical-4f (✊/🏃/🧊 substrate помнит)
- `#ideas-panel` — raw idea pool + cultivate form

### Tasks modals (Chunks 7-12)
- `#dayplan-modal` — 3-column grid morning/midday/evening, tasks
  distributed by preferred contour (cogload/phys/affect)
- `#timeline-modal` — daily activity history (range toggle сегодня/3/7/30):
  week summary chips · per-cat totals · minutes/day sparkline ·
  substrate chem trends sparkline (DA/5HT/energy/valence) · per-day
  events с color-coded borders
- `#insights-modal` — substrate's learnings:
  - Narrative (4F journal `meta_reflection` entries — fade-by-age)
  - «Готовность сейчас» readiness chips strip
  - Per-cat table (n · ratio · contours)
  - Overrun heatmap (cat × bucket с color gradient)
  - 4F totals + sort-toggle timeline («по времени / по похожести»)

### Substrate-strip additions (Chunk 8f)
- `#chip-4f` — hidden until 4F events; pulse animation on increment

### Wave tab — 4 sections (per 2026-05-15 redo)
- Резонатор — cortical histogram + active count
- Связи — couplings W heatmap
- Память — phase memory constellation / timeline
- Вход — book ingest + manual probe

### Metrics tab — 8 sections (per 2026-05-15 redo)
- Key state (chip-strip diagnostic moved here)
- Trajectory · Sync error · Phase coherence
- Aux/chem bars + posteriors detail + posteriors trail
- Stuck observation · Outcome stats · Intervention stats
- Cone · Neurochem radar · Personality radar · Resonator quality · Cognition · Antenna

---

### 6. REST endpoints (api/app.py)

### State + ticking
- `GET /api/state` — full snapshot (calls `process.state_snapshot.snapshot`)
- `POST /api/tick` — manual ticks
- `GET /api/trajectory?limit=` — recent tick history
- `GET /api/timeline?limit=` — combined event timeline

### Chat
- `POST /api/chat` — chat round (wave_only / session_id support)
- `POST /api/chat/feedback` — Bayesian rating
- `GET /api/chat-history?limit=` — user_message + baddle_response + wave_response nodes

### Emissions + autonomous
- `GET /api/emissions?since=&limit=&floor=` — ranked emissions feed
- `POST /api/scout`, `POST /api/collapse`, `POST /api/pump`, `POST /api/think`
- `POST /api/idea` (cultivate) · `GET /api/idea/pool` (list seeds)
- `POST /api/imagine`
- `POST /api/think` accepts `mode_id` + `args` (V1-port mode dispatch, 2026-05-18)

### Modes (V1-port 2026-05-18)
- `GET /api/modes` — list of 11 thinking modes (scout · horizon · vector
  · builder · pipeline · cascade · scales · race · fan · tournament ·
  dispute) with args_schema + examples
- `POST /api/intent` — classify chat text → suggested mode_id +
  extracted args + missing_required fields (UI banner)

### Workspace drafts
- `GET /api/workspace/pending` · `POST /api/workspace/stage` · `POST /api/workspace/commit` · `POST /api/workspace/discard`

### Sensors + audio
- `POST /api/feedback` (sensor reading) · `POST /api/sensor/audio`
- `POST /api/hrv-sim` (toggle)

### Memory + book
- `POST /api/book/feed` · `POST /api/memory/clear`
- `GET /api/memory/constellation` · `GET /api/memory/timeline`

### Cortical + wave
- `GET /api/cortical/snapshot` · `GET /api/wave/thinking` · `GET /api/wave/spontaneous`
- `GET /api/wave-thoughts?limit=`

### Goals
- `GET /api/goals` · `POST /api/goals` · `GET /api/goals/stats`
- `POST /api/goals/<id>/complete` · `POST /api/goals/<id>/miss`

### Tasks (V1 goal/task port — 2026-05-19)
- `GET /api/tasks` · `POST /api/tasks` · `GET /api/tasks/<id>` ·
  `GET /api/tasks/stats`
- Lifecycle: `POST /api/tasks/<id>/{schedule,start,stop,touch,complete,
  defer,abandon,goals,estimates,capacity}`
- Selection: `GET /api/tasks/backlog-for-day` ·
  `GET /api/tasks/select-for-day` (capacity + complexity_bias respected)
- Planning: `GET /api/tasks/day-planning` (3-block contour distribution)
- History: `GET /api/tasks/timeline?days=N` (daily aggregates + events)
- LLM Power: `POST /api/tasks/suggest-power` (V/U + covers/violates)
- Maintenance: `POST /api/tasks/reset-touched` (manual / midnight cron)

### Activity router
- `POST /api/activity` — free-form text {text, intent?, category?,
  base_minutes?} → route_activity (start/pause/done с fuzzy match
  OR auto-create)

### Calibration insights
- `GET /api/calibration/insights` — per-cat {count, ratio_mean, contours,
  overrun_by_bucket, readiness, readiness_obs_count} + 4F totals +
  recent 4F entries + narrative (4f_journal meta_reflection nodes)
- `GET /api/substrate/daily-trends?days=N` — chem axes + energy +
  valence + balance per-day means (DailyChemLog ring buffer)

### Metrics + diagnostic
- `GET /api/metrics` · `GET /api/couplings`
- `GET /api/posteriors/history` · `GET /api/sync-error`
- `GET /api/thinking-stream`

### Config + persistence
- `GET/POST /api/config` · `POST /api/llm/models` · `GET /api/embedding/models`
- `GET /api/persistence` · `POST /api/save` · `POST /api/load`
- `GET/POST /api/wave-mode` · `POST /api/reset`

### Streaming
- `GET /api/stream/events` — SSE bus (see § 3)

---

### How к use

**After refactor:** walk § 1 (DOMAINS) — every key still surfaces?
Walk § 3 (SSE) — emitter still fires? Walk § 4 (UI) — surfaces still
render?

**Adding new feature:** which surface(s) does it touch? Add к the
relevant section. If new surface is created — add к § 4. If new
state field — add к § 1 (becomes new domain function or extends
existing).

**Debugging «substrate seems quiet»:** check § 2 emission kinds —
which should be firing? Check § 3 SSE — are events emitted? Check § 4
— is the surface even consuming? Three places к look, not «somewhere
в the god-object».

**Litmus that paradigm is intact:** every observable here = projection
or stamp (per § Unifying principle в roadmap). No subsystem owns a
parallel store; everything composes from substrate state + graph +
recent buffers.
