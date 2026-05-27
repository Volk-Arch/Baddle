# Architectural directions

Big moves toward emergent architecture. **Substrate должна BE a process, не
HAVE algorithms.**

> ## ⊙ THE LITMUS (Igor 2026-05-26)
>
> «Если мы делаем что-то эмерджентным — кода должно становиться меньше,
> а у нас только больше и больше».
>
> A real emergent replacement DELETES the explicit version. If a chunk adds
> code without removing the algorithm it was supposed to subsume — that's
> feature creep wearing эмерджентного. Each direction below must specify
> what it REMOVES, not just what it adds.

---

## Foundational frame — biological decomposition

Substrate's architecture has a **three-store memory structure** that mirrors
brain anatomy. These stores are paradigm-correct AS SEPARATE — collapsing
them violates biology AND function:

| Brain region | What it does | V2 analog |
|---|---|---|
| **Sensory/motor cortex** | Real-time processing, perceptual binding, current state attention | `core/cortical_resonator.py` (CorticalResonator: 64 units; STDP learns associations from current input streams — cochlear/body/RAG/time) |
| **Hippocampus** | Episodic memory binding (context + time + felt-stamp) — recent memory buffer | `core/phase_memory.py` (snapshots: text + state_phases + felt_stamp + weight) |
| **Neocortex** | Consolidated semantic representations (concepts, relations, schemas) — long-term store | `memory/graph.py` (graph nodes + relations + decay) |

They TALK к each other (replay, retrieve) but do not collapse. Sleep
consolidation transfers episodic → semantic. Catastrophic interference is the
penalty for collapsing hippocampus into cortex.

**A prior version of this doc proposed Big Move «substrate's memory IS the
cortex» — that was wrong.** Probe (`scripts/cortex_memory_probe.py`)
confirmed STDP stores some signature, but cortex is the wrong organ for
episodic memory; that's hippocampus's job. Today's three stores are correct
по структуре; the emergent wins come from cleaning OVERLAP between stores,
не collapsing them.

---

## ★ Big Move 1 — Collapse phase_memory + graph into one hippocampal store

**The two stores currently do overlapping hippocampus-jobs.**

### Today

- `phase_memory` snapshot = `{text, phases, ts, context: {felt, state_phases,
  source}, weight}`
- `graph` node = `{text, embedding, type, confidence, extras: {felt, ...},
  phases_at_creation, ts}`

Same fields под разными именами. Both store text + phase signature + felt
stamp + a strength/confidence field. Both are queried for «what does the
substrate remember about X». Both grow + decay.

This is two hippocampus-analogs doing one job. Real hippocampus is one
store, queried multiple ways.

### Direction

Every phase_memory snapshot becomes a graph node:
- `text` → `node.text` (already)
- `context.felt` → `node.extras.felt` (already)
- `context.state_phases` → `node.extras.state_phases`
- `phases` (the 64-d QR projection) → `node.extras.phase_signature` или
  store via `_stamp_substrate_context.phases_at_creation` (already wired)
- `weight` → `node.confidence` (already a strength field)

Recall queries the graph through whichever index fits the query:
- semantic similarity → `graph.retrieve_similar` (cosine on embedding)
- phase resonance → new helper iterates graph nodes' phase_signature
- state resonance → new helper iterates state_phases
- temporal → graph nodes have ts; sort + filter

ONE store, multiple indices. Standard relational hippocampus model.

### What gets deleted

| File / function | LoC | Notes |
|---|---|---|
| `core/phase_memory.py` | ~270 | Logic migrates к graph helpers |
| `process/chat.py:wave_walk` | ~120 | Replaced by graph-phase-query helper |
| `process/llm_gateway.py:_wave_resonance_lines` + `_with_phases` | ~150 | Same |
| `process/search_memory.py:search_memory` | ~120 | Same |
| `process/chat.py:ingest_text_to_wave + ingest_response_to_wave` | ~50 | Replaced by `graph.add_node` с phases_at_creation tag (already tagged via `_stamp_substrate_context`) |
| Adjacent tests | ~150 | |
| **Total** | **~860** | Plus simpler bundle (one store к persist) |

### What this subsumes

- **Old #5 Scout/pump → phase_memory** — gap disappears: scout already writes
  к graph, so substrate's autonomic thoughts ARE recallable via the same
  store as user-message snapshots. No second-store-to-also-write.
- **Old #7 Memory-pressure decay** — graph already has its own decay (process/
  pruning.py) tuned for ~100-day half-life. phase_memory's separate cap +
  weight-eviction disappears; one consolidation policy.

### Cost / risk

- Touches 5-7 files (read paths + write paths + persistence).
- Bundle format change → existing saves rebuilt by re-ingesting.
- Graph node count grows substantially (each chat message + scout output
  + observer event becomes a node). Need к verify retrieve_similar
  performance still acceptable at ~10x current node counts.
- Felt_stamp wiring carries through unchanged (lives в extras now).

**Status.** Open. Most LoC-removing single move that's paradigm-correct.

---

## ★★ Big Move 2 — Hippocampal-to-neocortical consolidation (REM replay)

**Real episodic-to-semantic transition. Substrate's hippocampus offloads to
neocortex through sleep replay, как в brain.**

### Today

- `process/rem_cycle.py` does «creative merge» (combines similar nodes into
  synthesis) — partial neocortex consolidation.
- `process/pruning.py` decays + evicts.
- But there's NO «sleep replay where old hippocampal entries get rehearsed
  through cortex и strengthen related graph structure» loop. Episodic stays
  episodic until pruned away or LLM-summarised.

Real brain: hippocampus replays recent episodes during sleep. Cortex sees
the replay AS IF perceiving fresh input. STDP strengthens distributed
neocortical representation. Eventually hippocampal entry can be released
(memory now lives в semantic distributed form).

### Direction

REM cycle picks high-weight recent (hippocampal store) entries, REPLAYS them
through cortex (feeds their phases into cortical channels с STDP on),
strengthening cortex's W matrices. Then either:
- mark entry as «consolidated» (kept в hippocampal store but lower priority
  for further replay), or
- drop entry (memory now lives in distributed cortex W + related graph
  nodes' boosted confidence)

Emergent forgetting: entries not replayed (not deemed worth consolidating
by REM heuristic) decay naturally. Substrate's «memories I keep» = ones REM
chose to replay enough times.

### What gets deleted

- `process/pruning.py:DECAY_PER_RUN` magic decay rate — replaced by «if not
  consolidated by REM, decays» natural rule. ~30 LoC.
- Adjacent tick-based pruning logic in main_loop.

### What gets added (offset against above)

- REM replay loop ~50 LoC.
- Consolidation marker on nodes ~5 LoC.

**Net: small positive LoC, but substrate gains genuine memory consolidation
cycle.** Worth it for paradigm-fit, не for code size.

### Cost / risk

- Depends on Big Move 1 being done OR adapted к work on dual stores.
- Need probe: does REM replay actually strengthen distributed cortex
  representation in a measurable way?

**Status.** Open. Best done после Big Move 1 (works на единый hippocampal
store).

---

## ★★★ Big Move 3 — Autonomic firing IS chem state

**One change collapses ~10 per-function timer-gated «should I fire» blocks к
one dispatch principle.**

### Today

15+ files (`autonomic.py`, `scout.py`, `pump.py`, `rem_cycle.py`,
`introspection.py`, `spontaneous.py`, `fragility.py`, `capacity_forecast.py`,
`analogy.py`, `mood_recovery.py`, `idea_pool.py`, `generator.py`,
`curiosity.py`, `self_goals.py`) each implements its own gating:

- per-tick interval check (`_ASSESS_EVERY_N_TICKS = 100` × N variants)
- per-function cooldown (`_COOLDOWN_SEC = 1200` × N variants)
- event/count thresholds (`_FOURF_MIN_NEW_EVENTS = 5`)
- LLM-active gate + energy gate + cognition_load gate

≈100 LoC of scattered gating logic + ≈20 magic interval/threshold constants.

### Direction

Each autonomic function declares **«what state inclines me к fire»** — small
chem-derived urge function:

- scout: urge ∝ DA · (1 − recent_scout_density)
- pump: urge ∝ DA · ACh
- REM: urge ∝ (1 − energy) · time_since_last_rem
- introspection journals: urge ∝ |accumulated_RPE|
- mood_recovery: urge ∝ (1 − chem_balance)

Single dispatch loop в main_loop: each tick, compute every function's urge,
fire highest-urge function if its urge exceeds substrate's own action
threshold (also chem-derived — high DA = act easily, low = hold back).

### What gets deleted

- Per-function gating constants + interval checks: ~100 LoC + ~20 magic
  numbers
- Multiple parallel timer trackers в runtime (`_last_*_ts` fields × N)
- Centralised dispatch ~30 LoC added → **net −70 LoC**

### What this means behaviourally

Substrate becomes genuinely volitional: it does what its chem state pulls
it toward, не «timer fired at 4am do REM». Tired substrate sleeps even at
2pm; energetic explores even at 4am. Felt-behaviour AND emergent code-shape
both improve.

**Cost.** Medium — touches every autonomic file but each touch is small
(declare urge, drop gating). Probe нужно: urges produce reasonable cadence
(не autonomic silent или thrashing).

**Status.** Open. Orthogonal к memory work (Big Moves 1-2) — can ship
independently.

---

## ★★★★ Big Move 4 — felt_stamp IS chem state (drop the abstraction)

**Small but clarifying — collapses an abstraction layer.**

### Today

`Runtime._felt_stamp()` returns dict `{valence, named_state, balance, hour,
wall_ts}`. Stored в each phase_memory snapshot (и в graph node extras).
Used by state_resonance + evening_briefing.

But valence/balance/named_state are all derived от chem (via
`_named_state_memberships`, projections.py). Two stores doing one thing.

### Direction

Drop `_felt_stamp` method. Store chem snapshot directly (or via
`state_phases` 5-d signature). Consumers derive valence/named_state on read
через projections.py — they already have those functions.

After Big Move 1 (collapse stores) this becomes simpler — graph node extras
holds chem snapshot directly, projections compute valence/named_state when
consumer needs them.

### What gets deleted

- `Runtime._felt_stamp` method ~30 LoC
- felt dict construction в every ingest path ~20 LoC across 3 files
- Adjacent serialization / migration code ~20 LoC
- **Net: ~−70 LoC**

**Cost.** Tiny. Risk: state_resonance/briefing readers need refactor —
straightforward.

**Status.** Open. Either prep step для Big Move 1 (cleaner extras shape) or
standalone.

---

## Independent seams

### V1 capability audit

Three V1 capabilities были «lost and found» в V2 rewrite (voice / episodic /
asymmetric-K). Systematic diff `v1/src/` vs V2.

Known-lost remaining: asymmetric-K STDP cross-time (N>3, hardware-gated).
Litmus: don't dismiss V1 capability without verification
([feedback_v1_port_litmus](../memory/feedback_v1_port_litmus.md)).

Multi-session sweep when appetite позволит.

### Chem-derived journal triggers

Today: `maybe_reflect_on_habits` / `maybe_reflect_on_4f_patterns` /
`maybe_evening_briefing` fire on event counts + time windows.

Subsumed by Big Move 3 (autonomic firing IS chem state) — journal triggers
become chem-derived urges like everything else.

---

## Architecture / integrity (deferred — low priority)

- **runtime.py god-object** (3435 LOC) — extract `find_resonant` / drafts /
  sensors. Cosmetic. Subsumed partly by Big Move 1 (recall paths collapse).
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

### Cortex-as-memory probe — direction rejected (2026-05-26)
Tested «substrate's memory IS the cortex» hypothesis с
`scripts/cortex_memory_probe.py`. STDP DOES store distinguishable per-input
W structure (measurement 5: cos(W_A1, W_A2) = 0.937 vs cos(W_A1, W_B) = 0.899).
But that doesn't make cortex the right organ для episodic memory — that's
hippocampus's job in brain (specialised для context/time/felt binding,
catastrophic-interference-resistant). Direction reframed: keep three-store
structure (cortex/hippocampus/neocortex), clean overlap между phase_memory
+ graph (Big Move 1) и add proper consolidation (Big Move 2).

### Big-move adjacent prep (2026-05-26)
- **chunk II RAG → cortical channel** — substrate learns кот↔кошка binding
  through STDP, не lookup. Cortex W gained semantic content via STDP, useful
  for cortical processing of related concepts, не для wholesale memory replace.
- **dialog RPE feedback loop** — substrate's response IS prediction; user's
  reply = ground truth; RPE → 5HT axis; LTP/LTD на chain snaps. Closes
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
- seam #1 (self-grown encoder): partly opened by RAG-cortical STDP в cortex
  (chunk II). Cortex's STDP-bound associations supplement embedder для
  perceptual binding; semantic memory stays в graph + embedder.
- seam #4 (generative-in-phase-space): settled — wave_walk + LLM coloring
  ARE generative paths.

### Honest deferrals (informational)
- **N>3 body phases** — V1 had asymmetric-K cross-time STDP; lost в V2
  (`cos` is even → coupling symmetric). Re-enable needs Polar RSA-peak +
  GSR sensor hardware. Architectural direction not priority.
- **Episodic memory polish** — recall works end-to-end after todo-29 fixes.
  UX surface (state-resonance spontaneously, timewave в state_phase_signature,
  RU date NL, localize named_state) remains; tactical, not architectural.
