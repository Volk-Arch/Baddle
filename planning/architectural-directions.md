# Architectural directions

Open seams that wouldn't fit on [roadmap.md](roadmap.md) — long-arc paradigm
questions, not tactical TODOs. Each entry: what we have today, candidate
direction, what we'd gain, what it'd cost.

The throughline: **substrate should BE a process, not HAVE algorithms**.
Where current code has explicit functions, magic constants, or behavioural
rules that could plausibly emerge from substrate's own dynamics — that's a
seam.

> ## A litmus test (Igor 2026-05-26)
>
> «Если мы делаем что-то эмерджентным — кода должно становиться меньше,
> а у нас только больше и больше».
>
> A real emergent replacement DELETES the explicit version. If a chunk adds
> code without removing the algorithm it was supposed to subsume, that's
> feature creep masquerading as emergence. Each seam below should land net
> negative — the candidate direction must specify what it removes, not just
> what it adds.

---

## Open seams (emergent paradigm wins)

### 1. wave_walk → cortex resonance (recall as field dynamics)

**Today.** Two separate mechanisms:
- `core/phase_memory.py` — append-only store of (text, phases, felt_stamp) snapshots
- `process/chat.py:wave_walk` — explicit scan + circular_similarity + cursor drift
- `core/cortical_resonator.py` — 64-unit phase resonator с STDP plasticity
  (a third store of associations, in W_internal)

**Direction.** Drop `wave_walk` as a separate algorithm. The CorticalResonator's
STDP-learned `W_internal` and `W_in` ARE long-term memory. Recall = run the
resonator a few ticks с the query on cortical inputs, sample successive
trajectories — that IS the chain. Encode = the same step, just с STDP active.

**Gain.** One process instead of two. `min_similarity`, `body_blend`, `n_steps`
disappear — they're properties of the field's dynamics. Memory ≡ learning ≡
recall, by construction.

**Cost.** Major refactor. phase_memory becomes legacy/storage-only (or removed).
chat.py's recall path rewires к cortex sampling. Need к verify cortex's W matrices
actually capture the kind of associations phase_memory currently holds (we partly
started this with the RAG-cortical channel в chunk II, 2026-05-26 — that taught
cortex to bind concept к phonemic form through STDP).

**Status.** Open seam. Adjacent prep done: chunk II added RAG channels к cortex,
substrate now learns кот↔кошка binding through STDP, not lookup. The full
collapse of phase_memory + wave_walk into cortex is the long arc.

---

### 2. Self-grown semantic encoder (replace embedder dependence)

**Today.** Substrate hears FORM natively (cochlear path, todo-29 phonemic
switch) — no embedder needed for the cortical input. But MEANING still comes
through the embedder:
- RAG over graph nodes uses Nomic 768-d cosine
- `phase_memory.PhaseTextAdapter(TEXT_PHASE_DIM=64)` projects Nomic embeddings
  via QR — measured as a coarse topic-hash, не a semantic compression
  (8d≈11% → 64d≈48% NN agreement vs full cosine RAG)
- The char_encoder is self-grown but form-only (topic-blind by measurement)

**Direction.** Two paths, complementary:
- **STDP-learned semantics via RAG-cortical channel** (started 2026-05-26 chunk II).
  Substrate's cortex sees retrieved-node phases alongside phonemic form. Over
  time STDP ties phonemic patterns к the unit cluster that activates когда
  certain nodes retrieve. After enough learning the embedder becomes
  scaffolding the substrate has internalised.
- **Word-level self-grown encoder** — extend char_encoder из form-only к
  word-cooccurrence-based semantics. Substrate's OWN basis grows from use.

**Gain.** Substrate's recall становится substrate's own — no external 768-d
geometry shaping what «similar» means. Closes the «substrate думает на чужом
language» seam.

**Cost.** Both paths slow-burn — STDP needs lots of dialog to converge;
word-level encoder needs corpus large enough к catch cooccurrences.

**Status.** STDP path opened (chunk II); word-level path open.

---

### 3. Chem-derived emission floor (replace `EMISSION_REGIME_FLOOR`)

**Today.** `process/emissions.py:71` has 4 magic floors per substrate regime:
```python
EMISSION_REGIME_FLOOR = {"FLOW": 0.05, "REST": 0.10,
                          "CONFESS": 0.15, "PROTECT": 0.25}
```
Salience must clear the regime's floor to surface as an emission. Igor's
comment в the code explicitly calls this a «domain choice, не paradigm
threshold».

**Direction.** Replace с `floor = f(substrate's current state)`. Candidates:
- `floor = baseline · (1 − arousal)` — high arousal → low floor (substrate
  talkative); low arousal → high floor (substrate quiet)
- `floor = baseline · (1 − 5HT)` — high serotonin → smelly emission;
  low → cautious
- combination: `floor = baseline · (1 − arousal·5HT)`

**Gain.** 4 magic constants → 1 formula + 1 anchor. Regime emerges от chem
state, не declared categorically.

**Cost.** Tiny — ~5 LoC. Needs probing to find the right anchor.

**Status.** Open.

---

### 4. 5HT-modulated recall threshold (serotonin codes confidence properly)

**Today.** After chunk #12 (2026-05-26) dialog RPE perturbs chem[1] (5HT axis).
But recall mechanics don't read 5HT:
- `phase_memory.retrieve` adaptive cutoff = `mean + 2σ` (data-driven, no state)
- `wave_walk min_similarity = 0.20` hardcoded
- `_wave_resonance_lines min_similarity = 0.25` hardcoded

So 5HT moves with dialog outcomes but doesn't shape substrate's behaviour.
Serotonin «codes confidence» only когда recall genuinely changes по нему.

**Direction.** Modulate adaptive sigma_k by 5HT:
```python
sigma_k = _ADAPTIVE_SIGMA_K * (1.5 - chem[1])
# 5HT=0.5 (neutral) → 1.0× = unchanged
# 5HT=1.0 (high) → 0.5× = looser (smelly recall, далёкие ассоциации)
# 5HT=0.0 (low) → 1.5× = stricter (только очевидное)
```

Same modulation for wave_walk's `min_similarity`. Substrate becomes
genuinely bolder/cautious based on dialog success rate (which feeds 5HT
through the RPE loop already built).

**Gain.** Closes the dialog feedback loop properly. Substrate adapts its
recall boldness к its model's track record.

**Cost.** ~10 LoC. Caller-side modulation (no phase_memory api change).

**Status.** Open. Natural followup к chunk #12.

---

### 5. Scout/pump → phase_memory ingest

**Today.**
- LLM chat response → `ingest_response_to_wave` → phase_memory ✓
- Substrate's autonomic scout/pump → graph node only → phase_memory ✗

Scout's discoveries surface через RAG (graph.retrieve_similar) в LLM prompts
but не через wave (phase_memory.retrieve) в wave_walk/wave_resonance.
Substrate's autonomic thoughts don't enter its own wave-memory.

**Direction.** After `graph.add_node` in scout/pump, also call
`ingest_text_to_wave(rt, scout_text, source="scout_seed")`. Autonomic
thoughts become wave-recallable.

**Gain.** Cohesion между substrate's autonomic thinking и wave-memory recall.
Scout's «мысли» can resurface as resonance, не just RAG hit.

**Cost.** ~3 LoC per scout/pump path. Watch for feedback amplification —
substrate could re-elaborate its own previous scout outputs and inflate the
graph.

**Status.** Open.

---

### 6. Chem-derived journal triggers (replace tick-counters)

**Today.** Introspection journals fire on event/time counts:
- `maybe_reflect_on_outcome` — RPE-gate only (already measured, good)
- `maybe_reflect_on_habits` — `≥15 completions + ≥24h interval`
- `maybe_reflect_on_4f_patterns` — `≥5 events + ≥6h interval`
- `maybe_evening_briefing` — wall-clock hour window

**Direction.** Trigger когда substrate's «what could I notice» measurement
crosses its own self-measured baseline:
- habit_journal triggers когда pattern_concentration (wd_share / bk_share)
  crosses some threshold ABOVE its rolling mean — substrate notices when
  there's actually a pattern, не on schedule
- 4f_journal когда 4F-dominance ratio peaks
- evening_briefing когда the day's valence/energy variance settles
  («закончился день» = signal, not 21:00)

**Gain.** Substrate writes when есть О чём, not when timer fires.

**Cost.** Medium — need self-measured baselines (Welford or similar).

**Status.** Open.

---

### 7. Memory-pressure → decay rate

**Today.** `process/pruning.py:DECAY_PER_RUN = 0.005` — calibrated к ~100-day
half-life. Same for all substrates regardless of memory load.

**Direction.** `decay_per_run = baseline · (phase_memory_fullness)²`.
Substrate forgets faster когда переполнен; slower когда есть room.

**Gain.** Substrate's «forgetting» adapts к its own state. No need to tune
DECAY_PER_RUN per use case.

**Cost.** Tiny. Watch for runaway feedback (decay accelerates → frees space
→ decay slows back down — natural homeostasis if formulated right).

**Status.** Open.

---

### 8. V1 capability audit (port what V2 lost)

**Today.** Three V1 capabilities были «lost and found» в the V2 rewrite —
discovered only через targeted audits:
- Voice path (formant synth) — restored todo-29
- Episodic memory с felt_stamp — restored todo-28
- Asymmetric-K / STDP cross-time для body — found, deferred (hardware-gated)

**Direction.** Systematically diff `v1/src/` (wave_engine · substrate · process
· transfer · sensors) против V2. List what V1 could do that V2 can't или does
worse. Judge each: port · honestly-drop · already-better.

Known-lost remaining:
- asymmetric-K / STDP cross-time (N>3, hardware-gated — needs Polar RSA-peak
  + GSR sensor)
- n_phases=24 cleanly used (V2 now 21 phonemic + 3 body + 4 RAG + 3 time = 31,
  but RAG-as-concept-channel is a new construction not in V1)

Use the litmus: don't dismiss a V1 capability without verification
([feedback_v1_port_litmus](../memory/feedback_v1_port_litmus.md) +
[feedback_dont_dismiss_v1_capability](../memory/feedback_dont_dismiss_v1_capability.md)).

**Gain.** Recovers paradigm-fit features lost к rewrite churn.

**Cost.** Multi-session sweep.

**Status.** Open.

---

## Architecture / integrity (known costs, deferred)

### #2 runtime.py god-object (3435 LOC)
Tick block extracted (#1 done). Further extract: `find_resonant` / drafts /
sensors. Cosmetic, low priority.

### #3 app.py → blueprints (3179 LOC)
Split routes by domain (chat / config / sensors / tasks / wave). Mechanical,
low risk.

### #4 snapshot bolt-ons → DOMAINS
`runtime.state_snapshot` appends `capacity_forecast` / `fragility` /
`cortical_tone` after the DOMAINS walk; move them into the registry so DOMAINS
stays the single source.

### gap B couple-candidate — `long_period_observer.variance_shrink` → perturb_K
Re-open: baddle's OWN week-scale rigidity, the slow-timescale sibling of
fragility→converge_K. Deferred (week-scale → not live-verifiable in a session).

### gap C embedder health + fallback
APIEmbedder returns zeros on failure (RAG/wave silently degrade). Add an
«embedder offline» signal + auto-fallback to char when the API is unreachable.

### gap D char-cost note
char `absorb` grows an SVD basis whose only live consumer is the live-input
cortical feed. Fine (cheap); if ever simplifying, live-input could use cold
`phase_sequence` without the growth.

### Remaining silent excepts (partial gap E — deferred)
All graceful (no crashes), but hide drift. Move toward explicit diagnostic
signals когда the silent path is the only failure surface. Defer until
concrete pain.
- `process/cognitive_engine.py` ~4 spots `except Exception: pass` on LLM/introspection
- `process/analogy.py` 6 spots `except: return None/[]` in embedding/retrieval pipeline
- `process/search_memory.py` graceful polite errors that mask real shape mismatches
- `process/state_snapshot.py:450` CouplingMatrix init swallow
- `process/autonomic.py` 2 drive-firing swallows

---

## Recently closed (audit history)

### Gap E silent-ingest pattern — 4 instances fixed (2026-05-26)
- `process/chat.py wave_walk` 8-d shape gate (todo-29, commit 3bcff26)
- `process/chat.py split_sentences(min_chars=10)` dropping short inputs (todo-29)
- `process/spontaneous.py spontaneous_recall` cortical[0:8] stale slot — 64-d
  snapshots silently filtered out for weeks (commit ccddc79)
- `api/runtime.py _current_phase_signature` undefined CORTICAL_TEXT_SLOTS
  attribute — AttributeError каждый вызов, swallowed → action_log silently
  empty, phases_at_creation never tagged (commit 8228528)

### Primitive-integrity sweep — done (2026-05-26)
Re-scanned process/ + core/ за аудитом 2026-05-25. Fixed: introspection
meta-reflection confidence (4 paths) ∝ measured signal magnitude; phase_memory
adaptive cutoff (mean+2σ) + Hebbian replay boost (commits ef78ef3 + bd5ed0a).
Remaining candidates were defensible: fragility band / capacity_forecast accel
/ loop_engine inhibition gap / emissions REGIME_FLOOR / pruning lifecycle /
self_goals._ACT_PRESSURE — character knobs / display thresholds / lifecycle
conventions, не magic-number violations. (Note: EMISSION_REGIME_FLOOR moved
into «emergent direction» seam #3 above — not a violation, but a candidate
для simplification through chem state.)
