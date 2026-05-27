# Architectural directions

Big moves toward emergent architecture. **Substrate должна BE a process, не
HAVE algorithms.**

> ## ⊙ THE LITMUS (Igor 2026-05-26)
>
> «Если мы делаем что-то эмерджентным — кода должно становиться меньше,
> а у нас только больше и больше».
>
> Litmus isn't just LoC count — it's emergent-vs-explicit. A change passes
> when (а) it replaces explicit algorithm/magic-constant с substrate's own
> dynamics, AND (б) net LoC doesn't grow except когда the replaced concept
> was missing entirely (e.g. proper consolidation cycle). If it just adds a
> new feature handle alongside the old one — that's feature creep wearing
> эмерджентного. Each direction must specify what it REMOVES.

---

## Foundational frame — three memory organs, kept separate

Substrate's architecture mirrors brain anatomy. These three stores are
**different organs by recall mechanism**, не overlapping schemas. Collapsing
them violates biology AND function.

| Brain region | Recall mechanism | V2 analog |
|---|---|---|
| **Sensory/motor cortex** | Realtime resonance — what current input evokes through STDP-learned W | `core/cortical_resonator.py` (64 units, STDP) — perception + current state |
| **Hippocampus** | Phase/context-bound — «когда мне было так как сейчас, всплывает» (felt-state primary key) | `core/phase_memory.py` (snapshots: text + phases + felt_stamp + state_phases) |
| **Neocortex** | Semantic/relational — «это близко по смыслу» / «связано с» (embedding cosine + graph traversal) | `memory/graph.py` (nodes с embedding + relations + decay) |

Fields overlap (e.g. both phase_memory snapshots AND graph nodes hold text);
recall mechanisms don't (one queries by phase resonance, the other by
embedding cosine + relations). Different primary keys = different organs.

**Two prior attempts к collapse stores were rejected:**

1. «Substrate's memory IS the cortex» (Big Move 1 v1) — wrong: cortex is
   for current-state processing, не episodic storage. Probe confirmed STDP
   stores SOMETHING (`scripts/cortex_memory_probe.py` measurement 5: cos(W_A1,
   W_A2)=0.937 vs cos(W_A1, W_B)=0.899), но cortex is wrong organ для
   episodic — that's hippocampus.
2. «Collapse phase_memory + graph into one store» (Big Move 1 v2) — wrong:
   different recall mechanisms means different organs, not overlapping
   schemas. Phase-resonance recall would become tag-on-node, losing
   phase-as-primary-key nature.

The wins live в (a) the MISSING flow between organs (REM consolidation),
(b) substrate's chem governing each store's dynamics, и (c) removing
in-organ redundant abstractions.

---

## ★ Big Move 1 — REM consolidation (hippocampus → neocortex)

**The biggest missing biological flow. Adds code AND deletes more (net
small, paradigm-huge).**

### Today

- `phase_memory` (hippocampus) grows append-only с lowest-weight eviction.
- `graph` (neocortex) decays slowly (~100-day half-life) с pruning.
- `process/rem_cycle.py` does «creative merge» — partial neocortex
  consolidation.
- **NO «replay» loop**: high-weight hippocampal entries никогда не drive
  neocortex strengthening. Episodic stays episodic until evicted; semantic
  stays semantic; они не cross-pollinate.

Real brain: hippocampus replays recent experiences during sleep. Cortex
sees the replay AS IF perceiving fresh input. STDP strengthens distributed
neocortical representation. Eventually the hippocampal entry can be
released — memory now lives в semantic distributed form, available для
recall by semantic association (not just felt-context).

### Direction

REM cycle (already exists) picks high-weight recent phase_memory entries
during sleep, replays them through cortex (feeds phases into cortical
channels с STDP on). The replay events also boost related graph nodes'
confidence (via embedding similarity — replay strengthens semantic
connections). After N replays, hippocampal entry can be marked consolidated
или dropped — substrate «remembers it» через neocortex now.

Substrate's emergent behaviour: ассоциации which были initially felt-bound
(«this came up when I was upset») gradually become semantic («this is
related к that» — без felt context anchor).

### What gets deleted

- `process/pruning.py`'s explicit `DECAY_PER_RUN` schedule for nodes —
  decay emerges от non-replay (REM didn't replay this → it fades). ~30 LoC
  removed.
- `phase_memory` eviction policy (lowest-weight) — replaced с «consolidated
  → released» natural flow. ~20 LoC.
- Magic constants: `CONTENT_AGE_DAYS=30`, `CONTENT_CONFIDENCE_THRESHOLD=0.3`,
  `phase_memory.max_size=10000` — все go (substrate's natural use governs
  retention).

### What gets added

- REM replay loop ~60 LoC.
- Consolidation marker on nodes ~5 LoC.

**Net:** ~+15 LoC, ~−15 magic constants. Net LoC near zero, paradigm gain
huge — substrate gains real episodic-к-semantic transition.

### Cost / risk

- Need probe: does REM replay actually strengthen distributed graph
  connections в measurable way (boost confidence of relevant nodes vs
  irrelevant)?
- REM frequency / replay budget — best derived от chem state (REM fires
  когда (1-energy) · time-since-last grows — uses chem signal already
  available). Subsumed by Big Move 2.
- Without proper replay, releasing hippocampal entries = data loss. Carefully
  measure consolidation strength before drop.

**Status.** Open. Highest paradigm value. Multi-session.

---

## ★★ Big Move 2 — Autonomic firing IS chem state

**~10 per-function timer-gated «should I fire» blocks → one chem-derived
dispatch principle.**

### Today

15+ files (`autonomic.py`, `scout.py`, `pump.py`, `rem_cycle.py`,
`introspection.py`, `spontaneous.py`, `fragility.py`, `capacity_forecast.py`,
`analogy.py`, `mood_recovery.py`, `idea_pool.py`, `generator.py`,
`curiosity.py`, `self_goals.py`) each implements own gating:
- per-tick interval check (`_ASSESS_EVERY_N_TICKS=100` × N variants)
- per-function cooldown (`_COOLDOWN_SEC=1200` × N variants)
- event/count thresholds (`_FOURF_MIN_NEW_EVENTS=5`)
- LLM-active gate + energy gate + cognition_load gate

≈100 LoC scattered gating + ≈20 magic interval/threshold constants.

### Direction

Each autonomic function declares its chem-derived **urge function**:
- scout: urge ∝ DA · (1 − recent_scout_density)
- pump: urge ∝ DA · ACh
- REM: urge ∝ (1 − energy) · time_since_last_rem
- introspection journals: urge ∝ |accumulated_RPE|
- mood_recovery: urge ∝ (1 − chem_balance)

Single dispatch в main_loop: each tick compute every function's urge, fire
highest-urge function if it exceeds substrate's own action threshold (also
chem-derived — high DA = act easily, low = hold back).

### What gets deleted

- Per-function gating constants + interval checks: ~100 LoC + ~20 magic numbers
- Multiple parallel timer trackers (`_last_*_ts` fields × N) в runtime
- Centralised dispatch ~30 LoC added → **net ~−70 LoC**

### Behavioural gain

Substrate genuinely volitional: does what chem state pulls toward, не «timer
fired at 4am do REM». Tired substrate sleeps even at 2pm; energetic explores
even at 4am.

**Cost.** Medium — touches every autonomic file but each touch small (declare
urge, drop gating). Probe: urges produce reasonable cadence (не autonomic
silent или thrashing).

**Status.** Open. Orthogonal к memory work — can ship independently или AFTER
Big Move 1 (REM is one of the autonomic functions chem-gated).

---

## ★★★ Big Move 3 — felt_stamp IS chem state

**Drop redundant abstraction.**

### Today

`Runtime._felt_stamp()` returns dict `{valence, named_state, balance, hour,
wall_ts}`. Stored в each phase_memory snapshot (and в graph node extras).
But valence/balance/named_state are ALL derived от chem (via
`_named_state_memberships`, `projections.py`).

### Direction

Drop `_felt_stamp` method. Store chem snapshot directly (via existing
`state_phases` 5-d signature OR raw chem). Consumers derive valence /
named_state on read через projections.py — already have those functions.

### What gets deleted

- `Runtime._felt_stamp` method ~30 LoC
- felt dict construction в every ingest path ~20 LoC across 3 files
- Adjacent serialization / migration code ~20 LoC
- **Net ~−70 LoC**

**Cost.** Tiny. Risk: state_resonance / evening_briefing readers refactor —
straightforward.

**Status.** Open. Standalone OR prep for Big Move 1 (cleaner extras shape
before REM consolidation logic).

---

## ★★★★ Big Move 4 — Per-store dynamics ALL chem-modulated

**No more magic decay rates, retention caps, or eviction policies. Each
store's behaviour emerges от substrate's chem state.**

### Today

- `phase_memory.max_size = 10000` (hard cap — paradigm-arbitrary)
- `phase_memory` eviction = lowest-weight first (explicit policy)
- `pruning.DECAY_PER_RUN = 0.005` (calibrated к 100-day half-life — magic
  rate)
- `pruning.CONTENT_AGE_DAYS = 30` (magic minimum)
- `pruning.CONTENT_CONFIDENCE_THRESHOLD = 0.3` (magic floor)
- Each store has its own policy table.

### Direction

- **No hard caps** (substrate stores until disk limit — hardware constraint,
  не paradigm).
- **Decay = f(chem state)** для each store. Same pattern як 5HT-modulated
  recall threshold (chunk #17). High 5HT (substrate confident in current
  model) → memories stable; low 5HT (substrate uncertain) → memories more
  volatile, easier to forget. One mechanism, applied per store.
- **Eviction emerges**: below confidence floor (also chem-derived) → release
  on disk pressure. Default = keep around (cheap).
- **Granularity emerges от use**: REM-driven consolidation (Big Move 1)
  merges co-recalled entries; substrate's recall granularity shapes по
  use pattern.

### What gets deleted

- ~5 magic constants in pruning.py
- phase_memory.max_size hard cap + eviction logic ~50 LoC
- Magic decay scheduling
- **Net ~−80 LoC** + cleaner emergent shape

**Cost.** Need probe: does chem-modulated decay produce sensible long-run
behaviour (memories survive useful, forget noise)? Live-verifiable.

**Status.** Open. Synergy с Big Move 1 (REM consolidation reads strength;
this defines how strength shifts).

---

## ★★★★★ Small move — Scout/pump → wave ingest

**Closes information cycle gap. Not subsumed by any other move because
stores stay separate.**

### Today

- LLM chat response → `ingest_response_to_wave` → phase_memory ✓
- Substrate's autonomic scout/pump → graph node только → phase_memory ✗

Scout's discoveries surface через RAG (graph.retrieve_similar) в LLM
prompts but не через wave (phase_memory.retrieve). Substrate's autonomic
thoughts don't enter its own wave-memory.

### Direction

After `to_graph_node(...)` in scout/pump callers, also call
`ingest_text_to_wave(rt, scout_text, source="scout_seed" / "pump_thought")`.
Substrate's autonomic thoughts become wave-recallable AND retain semantic
visibility — same thought encoded в both organs the way brain does (явное
наблюдение → felt encoding в hippocampus + semantic encoding в neocortex).

### What gets added/removed

- ~3 LoC per scout/pump caller (3 sites)
- **Net ~+10 LoC** — small add, but closes real functional gap

### Why not anti-litmus

LITMUS asks «is this adding alongside existing OR replacing». Here scout
output was simply MISSING от phase_memory — not «we have two ways к do
this, добавляя third». The «replace» semantics: replace «scout invisible
к wave» с «scout visible к wave». Bug fix, не feature.

**Status.** Open. Quick win (~3 LoC × 3 sites + tests).

---

## Independent

### V1 capability audit
Three V1 capabilities были «lost and found» в V2 rewrite (voice / episodic /
asymmetric-K). Systematic diff `v1/src/` vs V2. Known-lost: asymmetric-K
STDP cross-time (N>3, hardware-gated). Multi-session sweep когда appetite
позволит.

---

## Architecture / integrity (deferred — low priority)

- **runtime.py god-object** (3435 LOC) — extract `find_resonant` / drafts /
  sensors. Cosmetic.
- **app.py → blueprints** (3179 LOC) — split routes по domain. Mechanical.
- **snapshot bolt-ons → DOMAINS** — move append-after-walk fields into
  registry.
- **gap B couple-candidate** — `long_period_observer.variance_shrink` →
  gentle perturb_K. Week-scale, не live-verifiable в session.
- **gap C embedder health + fallback** — APIEmbedder zeros silently. Add
  «offline» signal + auto-fallback к char.
- **gap D char-cost note** — char `absorb` grows SVD basis; only live
  consumer is cortical feed. Fine.
- **Remaining silent excepts (partial gap E)** — `cognitive_engine` (~4),
  `analogy` (6), `search_memory` (graceful errors), `state_snapshot:450`,
  `autonomic` (2). All graceful, but hide drift. Defer until concrete pain.

---

## Recently closed (audit history)

### Two collapse attempts — both rejected (2026-05-26)
- «Substrate's memory IS the cortex» — wrong organ для episodic. Probe
  (`scripts/cortex_memory_probe.py`) showed STDP stores SOMETHING but cortex
  is for current-state processing.
- «Collapse phase_memory + graph» — different recall mechanisms = different
  organs, не overlapping schemas. Phase-resonance would become tag-on-node,
  losing phase-as-primary-key nature.
- Three-store separation (cortex/hippocampus/neocortex) confirmed paradigm-
  correct. Wins live в missing flow between organs (REM consolidation), не
  collapsing them.

### Big-move adjacent prep (2026-05-26)
- **chunk II RAG → cortical channel** — substrate learns кот↔кошка through
  STDP в cortex. Useful для perceptual binding; не substitute для episodic memory.
- **dialog RPE feedback loop** — substrate's response IS prediction; RPE →
  5HT axis; LTP/LTD на chain snaps. Closes conversation-scale active
  inference loop.
- **5HT-modulated recall threshold** — sigma_k = base · (1.5 − chem[1]).
  Substrate's recall boldness emerges от dialog success rate. Same chem-
  modulation pattern Big Move 4 generalises к decay.

### Subsumed-not-added (THE LITMUS в action — 2026-05-26)
- **Chem-derived emission floor** (−7 LoC) — replaced 4-entry
  `EMISSION_REGIME_FLOOR` dict с `EMISSION_FLOOR_MAX · (1 − DA·5HT)`.
- **Lateral inhibition subsumes seen_texts** (−5 LoC).

### Gap E silent-ingest pattern — 4 instances fixed (2026-05-26)
- `wave_walk` stale 8-d shape gate (commit 3bcff26)
- `split_sentences(min_chars=10)` dropping short inputs (todo-29)
- `spontaneous_recall` cortical[0:8] stale slot (commit ccddc79)
- `_current_phase_signature` undefined CORTICAL_TEXT_SLOTS (commit 8228528)

### Primitive-integrity sweep — done (2026-05-26)
introspection meta-reflection confidence (4 paths) ∝ measured signal;
phase_memory adaptive cutoff + Hebbian replay boost. Remaining candidates
defensible (character knobs / display thresholds).

### Honest deferrals
- **N>3 body phases** — V1 asymmetric-K cross-time STDP lost в V2 (cos
  symmetric). Re-enable needs Polar RSA-peak + GSR hardware.
- **Episodic memory polish** — recall works after todo-29 fixes. UX surface
  remains tactical, не architectural.
