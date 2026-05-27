# Architectural directions

Open seams + the one big move. **Substrate должна BE a process, не HAVE
algorithms.**

> ## ⊙ THE LITMUS (Igor 2026-05-26)
>
> «Если мы делаем что-то эмерджентным — кода должно становиться меньше,
> а у нас только больше и больше».
>
> A real emergent replacement DELETES the explicit version. If a chunk adds
> code without removing the algorithm it was supposed to subsume, that's
> feature creep wearing эмерджентного. Each direction below must specify
> what it REMOVES, not just what it adds.

---

## ★ THE BIG MOVE — Substrate's memory IS the cortex

**One refactor that subsumes 3 other seams + removes ~600-1000 LOC.**

### Today there are three association stores doing overlapping jobs:

- `core/phase_memory.py` (~270 LoC) — append-only (text, phases, felt_stamp)
  snapshots. Recalled by `wave_walk` + `_wave_resonance_lines` + `search_memory`.
- `core/cortical_resonator.py` — 64-unit phase resonator с STDP plasticity.
  `W_internal` + `W_in` already learn associations from cortical inputs
  (phonemic + body + RAG + time). After chunk II (2026-05-26) substrate is
  already learning кот↔кошка binding through STDP, не через lookup.
- `memory/graph.py` — structured graph (goals, tasks, scout_seed, baddle_response,
  user_message). Both episodic-text-snapshot AND a knowledge graph.

The cortex's STDP weights ARE long-term associative memory by design. The
other two stores are bolt-ons that grew before the cortex could carry the
load. Now it can.

### The move

- **Recall = run cortex a few ticks с query on cortical inputs, sample
  successive trajectories.** That IS the chain. No separate scan, no cursor
  drift, no `min_similarity` magic.
- **Encode = the same step, just с STDP active** (i.e. always).
- **phase_memory becomes legacy** — either deleted or kept only as a write-
  only audit log (felt_stamp survives via cortex's state-tagged STDP).
- **Graph stays** as structured store (goals/tasks/explicit relations).
  Associative recall of «what does this remind me of» goes через cortex.

### What gets deleted

| File / function | LoC | Notes |
|---|---|---|
| `core/phase_memory.py` | ~270 | Or shrunk к bare append-log |
| `process/chat.py:wave_walk` | ~120 | Replaced by cortex sample helper |
| `process/llm_gateway.py:_wave_resonance_lines` + `_with_phases` | ~150 | Cortex query produces both lines + phases |
| `process/search_memory.py:search_memory` | ~120 | Cortex query replaces explicit retrieval |
| `process/chat.py:ingest_text_to_wave` + `ingest_response_to_wave` | ~50 | Cortex already absorbs через cortical channel |
| `process/spontaneous.py:spontaneous_recall` | ~100 | Substrate at rest = cortex idle dynamics naturally surface patterns |
| Adjacent tests | ~200 | |
| **Total** | **~1000** | |

### What this subsumes from other seams

- **#2 Self-grown semantic encoder (partly).** Cortex W IS the substrate's own
  learned semantic space — embedder becomes scaffolding the substrate has
  internalised. Open part remaining: word-level cooccurrence (char_encoder
  upgrade) — independent of this move.
- **#5 Scout/pump → wave memory.** phase_memory disappears, so the «scout
  doesn't reach wave» gap closes by construction. Scout's graph nodes
  enter cortex via the RAG channel (chunk II infrastructure).
- **#7 Memory-pressure → decay rate.** STDP homeostatic normalization
  (`_normalize_rows` — already в cortex) IS the decay mechanism. No
  separate scheduler, no DECAY_PER_RUN constant. Substrate's «forgetting»
  is the natural mathematical relaxation of unused weights.

### Concrete steps (multi-session, не один chunk)

1. **Measure first.** Can cortex actually represent what phase_memory
   currently holds? Probe: feed N texts through cortical channel, check
   if substrate can «remember» them via cortex sample. If yes → ship; if
   not → identify what's missing (likely felt_stamp binding мост).
2. **Build the cortex query helper.** `cortex_recall(rt, query_text,
   n_steps=3) -> list[snippet]`. Internals: encode query → cortical
   input → step resonator → sample successive states → decode back
   к text via reverse-STDP or via stored node references (need design).
3. **Cut over wave_walk** first (smallest blast radius). Replace internals
   с cortex_recall. Tests confirm chain quality стабильно.
4. **Cut over _wave_resonance_lines + search_memory.** Both become thin
   wrappers около cortex_recall.
5. **Drop phase_memory** (or shrink). Felt_stamp data что нужно — мигрирует
   к cortex state tagging.
6. **Drop spontaneous_recall + ingest_*_to_wave.** Substrate at rest =
   cortex idle dynamics. Substrate's own outputs already enter cortex via
   the cortical input slot, не нужно extra ingest step.

### Cost / risk

- Major refactor; touches 7-10 files. Bundle / persistence shape changes.
- Requires careful measurement at step 1 — нельзя предположить что cortex
  capture's all phase_memory functionality. Might need cortex changes too
  (e.g. дополнительные channels для felt_stamp axes).
- Several existing user-facing flows (`/api/search`, чат «что отозвалось»
  channel) need their substrate-side to be re-wired without UX regression.

**Status.** This is the linchpin. Worth a focused multi-session effort.
Everything below is either subsumed by it или independent.

### Probe finding (2026-05-26 — `scripts/cortex_memory_probe.py`)

Ran 5 measurements к answer «can cortex carry phase_memory's job»:

| # | Test | Verdict | Detail |
|---|---|---|---|
| 1 | Distinguishability (6 distinct texts) | GOOD | cortex states std=0.13, range 0.18-0.74 |
| 2 | Recall (revisit same text) | WEAK | sim_A1_A2 = 0.14 vs sim_A1_B = 0.13 — direction positive but signal tiny |
| 3 | Generalization (кот/кошка) | WEAK | sim_cat = 0.17 vs sim_far = 0.15 — positive direction but tiny |
| 4 | Decay (memory under interference) | GOOD | sim_persist = 0.54 after 8 intervening texts |
| 5 | **W direct comparison** (cortex reset between trainings) | **GOOD** | cos(W_A1, W_A2) = 0.937 vs cos(W_A1, W_B) = 0.899 |

**Key insight**: STDP DOES store distinguishable per-input W structure
(measurement 5). But phase-based readouts (final phases, free-running) extract
the signal weakly (delta ~0.02-0.04 over noise floor ~0.15). Phases are
dominated by current sensory drive, не by W-learned patterns.

**Implication for Big Move #1**: don't rebuild cortex — change readout. The
question becomes «what's the best W-matrix-based readout?»:
- (a) Store per-memory W snapshot, recall = find closest W к query-trained
  W. Heavy (W is 64×31 = ~2k floats per memory).
- (b) Activation pattern fingerprint — which units fire strongly under
  query priming = the recall key. Lighter, biologically apt.
- (c) **Radical**: drop text recall entirely. wave_walk's text bullets («•
  thought 1 • 2 • 3») become substrate's voiced response — LLM colored by
  current cortex state via state_prefix. No «recall» step; substrate just
  speaks от its current resonance. This is what Igor's original suggestion
  pointed at: «recall = свободные колебания резонатора при подаче query».

(c) requires UX decision (chat shows just substrate's voice, не a bullet
list of recalled snippets). Biggest LoC removal, biggest emergent gain,
biggest UX delta.

---

## ★★ Big Move 2 — Autonomic firing IS chem state

**One change that collapses ~10 per-function timer-gated «should I fire»
blocks к one dispatch principle.**

### Today: each autonomic function carries its own gate

15+ files (`autonomic.py`, `scout.py`, `pump.py`, `rem_cycle.py`,
`introspection.py`, `spontaneous.py`, `fragility.py`, `capacity_forecast.py`,
`analogy.py`, `mood_recovery.py`, `idea_pool.py`, `generator.py`,
`curiosity.py`, `self_goals.py`) each implements its own gating:

- per-tick interval check (`_ASSESS_EVERY_N_TICKS = 100` × N variants)
- per-function cooldown (`_COOLDOWN_SEC = 1200` × N variants)
- event/count thresholds (`_FOURF_MIN_NEW_EVENTS = 5`)
- LLM-active gate + energy gate + cognition_load gate

≈100 LoC of scattered gating logic + ≈20 magic interval/threshold constants.

### Direction: substrate's nervous system decides когда что делать

Each autonomic function declares **«what state inclines me к fire»** —
a small chem-derived urge function:

- scout: urge ∝ DA · (1 − recent_scout_density). High motivation +
  haven't scouted recently → fire.
- pump: urge ∝ DA · ACh. High plasticity-gated motivation → elaborate.
- REM: urge ∝ (1 − energy) · time_since_last_rem. Tired + overdue.
- introspection journals: urge ∝ |accumulated_RPE|. Substrate notices
  when there's actually something к notice.
- mood_recovery: urge ∝ (1 − chem_balance). Out-of-corridor → recover.
- spontaneous_recall: subsumed by big move #1 (cortex idle dynamics).
- fragility / capacity_forecast: subsumed by big move #1 (cortex IS the
  ongoing observable — sampling its state IS the assessment).

Single dispatch loop in main_loop: each tick, compute every function's
urge, fire the highest-urge function if its urge exceeds substrate's own
«action threshold» (which is ALSO chem-derived — high DA = act easily,
low = hold back).

### What gets deleted

- Per-function `_check_interval_ticks`, `_COOLDOWN_SEC`, count-based gates:
  ≈100 LoC + ≈20 magic constants
- Multiple parallel timer trackers в runtime (`_last_*_ts` fields × N)
- Centralised dispatch ≈30 LoC added → **net −70 LoC**

### What this means behaviourally

Substrate becomes genuinely volitional: it does what its chem state pulls
it toward, не «time fired at 4am do REM». Tired substrate sleeps even at
2pm; energetic one explores even at 4am. Felt-behaviour AND emergent code-
shape both improve.

**Cost.** Medium — touches every autonomic file but each touch is small
(declare urge, drop gating). Need careful migration: probe that дurges-
derived schedule produces reasonable cadence (else autonomic либо silent
либо thrashing).

**Status.** Open. Adjacent prep: chem axes are already meaningful (DA, 5HT,
NE, ACh, GABA — each axis has its bio-grounded interpretation). After
chunk #12 + 5HT-modulated threshold, chem state ALREADY shapes some
substrate behaviour. This generalises it.

---

## ★★★ Big Move 3 — felt_stamp IS chem state (drop the abstraction)

**Small but clarifying — collapses an abstraction layer.**

### Today

`Runtime._felt_stamp()` returns a dict `{valence, named_state, balance,
hour, wall_ts}`. Stored в each phase_memory snapshot as `context['felt']`.
Used by `state_resonance` и evening_briefing.

But valence/balance are derived от chem; named_state is derived от chem
(via `_named_state_memberships`). Effectively felt_stamp IS chem state,
projected. Two stores doing one thing.

### Direction

Drop `_felt_stamp` method. Snapshots store chem state directly (or via
the existing `state_phases` 5-d signature). Consumers derive valence /
named_state on read через existing projections (`projections.py` already
has them).

After Big Move #1 (substrate's memory IS cortex) this is moot — cortex
STDP-binds chem state implicitly via state-tagged channels. So Big Move 3
is either a step EN ROUTE к #1 or it lives as standalone simplification
if #1 stays open.

### What gets deleted

- `Runtime._felt_stamp` method ≈30 LoC
- felt dict construction в every ingest path ≈20 LoC across 3 files
- Adjacent serialization / migration code ≈20 LoC
- **net ≈ −70 LoC**

**Cost.** Tiny. Risk: state_resonance / briefing readers need refactor к
read from state_phases + projections instead of felt dict — straightforward.

**Status.** Open. Either prep step для Big Move #1 или standalone.

---

## Independent seams (не subsumed by the big moves)

### 6. Chem-derived journal triggers

Today: `maybe_reflect_on_habits` / `maybe_reflect_on_4f_patterns` /
`maybe_evening_briefing` fire on event counts + time windows. Magic
`≥15 completions + ≥24h`, etc.

Direction: trigger когда substrate's «what could I notice» measurement
crosses its own self-measured baseline (pattern concentration, 4F dominance
ratio, day's variance settling). Substrate writes when есть О чём, не on
timer.

Removes: hardcoded interval/count constants (~6 magic numbers across 3
functions). Adds: rolling baseline tracker (small). Net: small negative или
wash. Independent from the big move.

### 8. V1 capability audit

Three V1 capabilities были «lost and found» в V2 rewrite (voice / episodic /
asymmetric-K). Systematic diff `v1/src/` vs V2 — what V1 could do that V2
can't или does worse.

Known-lost remaining: asymmetric-K STDP cross-time (N>3, hardware-gated).
Litmus: don't dismiss V1 capability без verification ([feedback_v1_port_litmus](../memory/feedback_v1_port_litmus.md)).

Not subsumed by anything; multi-session sweep когда appetite позволит.

---

## Architecture / integrity (deferred — low priority)

- **runtime.py god-object** (3435 LOC) — extract `find_resonant` / drafts /
  sensors. Cosmetic. Subsumed mostly by the big move (recall paths collapse).
- **app.py → blueprints** (3179 LOC) — split routes by domain. Mechanical.
- **snapshot bolt-ons → DOMAINS** — `state_snapshot` appends
  capacity_forecast/fragility/cortical_tone после DOMAINS walk; move к
  registry so DOMAINS stays single source.
- **gap B couple-candidate** — `long_period_observer.variance_shrink` →
  gentle perturb_K. Week-scale, не live-verifiable в session.
- **gap C embedder health + fallback** — APIEmbedder zeros on failure
  silently. Add «embedder offline» signal + auto-fallback к char.
- **gap D char-cost note** — char `absorb` grows SVD basis; only live
  consumer is live-input cortical feed. Fine; if simplifying, live-input
  could use cold `phase_sequence`.
- **Remaining silent excepts (partial gap E)** — `cognitive_engine` (~4),
  `analogy` (6), `search_memory` (graceful errors), `state_snapshot:450`,
  `autonomic` (2). All graceful, но hide drift. Defer until concrete pain.

---

## Recently closed (audit history)

### Big-move adjacent prep (2026-05-26)
- **chunk II RAG → cortical channel** — substrate now learns кот↔кошка
  binding through STDP, не lookup. Cortex W gained semantic content. Without
  this, the big move couldn't work — cortex wouldn't have meaning bound к its
  units.
- **dialog RPE feedback loop** — substrate's response IS prediction; user's
  reply = ground truth; RPE → 5HT axis; LTP/LTD на chain snaps. Closed the
  conversation-scale active inference loop.
- **5HT-modulated recall threshold** — sigma_k = base · (1.5 − chem[1]).
  Substrate's recall boldness emerges от dialog success rate.

### Subsumed-not-added (THE LITMUS in action — 2026-05-26)
- **Chem-derived emission floor** (−7 LoC) — replaced
  `EMISSION_REGIME_FLOOR = {4 entries}` с `EMISSION_FLOOR_MAX · (1 − DA·5HT)`.
- **Lateral inhibition subsumes seen_texts** (−5 LoC) — chunk #13 added
  continuous inhibition, и seen_texts dedup naturally dropped out.

### Gap E silent-ingest pattern — 4 instances fixed (2026-05-26)
- `wave_walk` stale 8-d shape gate (commit 3bcff26)
- `split_sentences(min_chars=10)` dropping short inputs (todo-29)
- `spontaneous_recall` cortical[0:8] stale slot (commit ccddc79)
- `_current_phase_signature` undefined CORTICAL_TEXT_SLOTS — AttributeError
  silently swallowed → action_log empty (commit 8228528)

### Primitive-integrity sweep — done (2026-05-26)
introspection meta-reflection confidence (4 paths) ∝ measured signal
magnitude; phase_memory adaptive cutoff (mean+2σ) + Hebbian replay boost.
Remaining candidates defensible (character knobs / display thresholds).

### Honest-naming seams — closed (2026-05-26)
- seam #1 (self-grown encoder): partly opened by RAG-cortical STDP;
  remaining word-level path collected under #2 above
- seam #4 (generative-in-phase-space): settled — wave_walk + LLM coloring
  ARE generative paths. Keep «generative» as framing.

### Honest deferrals (informational)
- **N>3 body phases** — V1 had asymmetric-K cross-time STDP; lost в V2 (cos
  is even → coupling symmetric). Re-enable would need Polar RSA-peak + GSR
  sensor hardware. Architectural direction not priority.
- **Episodic memory polish** — recall works end-to-end after todo-29 fixes.
  UX surface (state-resonance spontaneously, timewave в state_phase_signature,
  RU date NL, localize named_state) remains; tactical, not architectural.
