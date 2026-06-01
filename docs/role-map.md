# Role map — pipeline + component roles

> Where does each piece fit? Substrate at center; everything else =
> peripheral role serving substrate. One-direction pipeline (`Human →
> Wave → LLM → Wave → Human`) plus the substrate's double duty
> (storage + compute). Sister к [paradigm.md](paradigm.md) (the
> principles) and [substrate-surface-map.md](substrate-surface-map.md)
> (the visible channels).

---

## Pipeline (one direction)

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

Channels (per [substrate-surface-map § 6](substrate-surface-map.md)):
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

UI surfaces (per [substrate-surface-map § 4](substrate-surface-map.md)):
- **Chat-thread bubbles** — discrete artifacts
- **Strip-meta + avatar** — continuous wave state
- **Recall panel** — past-text recognition log
- **Emission feed** — autonomous voice (antenna, spontaneous, scout,
  pump, REM, draft)
- **Metrics tree** — DOMAINS structure made visible

---

## Wave does double duty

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

## Core stores → readers (data-flow contract)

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

## LLM is narrator, not fabricator

LLM has no memory between calls. Substrate has all the state.
Prompt = substrate-state-prefix + history + user query. LLM returns
narrative of where substrate is + how it processes user input.

Implication: **the LLM is replaceable.** Substrate carries value.
[positioning.md](positioning.md) elaborates.

---

## Components per stage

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

## Related docs

- [paradigm.md](paradigm.md) — 3 principles (prime directive,
  unifying principle, emission)
- [substrate-surface-map.md](substrate-surface-map.md) — observable
  channels inventory
- [v1/architecture-rules.md](v1/architecture-rules.md) — 10 «как делать» rules (V1-архив)
- [wave-paradigm.md](wave-paradigm.md) — wave-organism layer architecture
- [foundation.md](foundation.md) — why Baddle exists
- [autonomy-framing.md](autonomy-framing.md) — metrics = ITS state,
  user push = vector
- [positioning.md](positioning.md) — protocol vs app vision
