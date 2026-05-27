# Architectural directions

Open big moves. **Substrate должна BE a process, не HAVE algorithms.**

> ## ⊙ THE LITMUS
>
> «Если мы делаем что-то эмерджентным — кода должно становиться меньше».
>
> Litmus = emergent-vs-explicit. A change passes when (а) replaces explicit
> algorithm / magic-constant с substrate's own dynamics, AND (б) net LoC не
> grows unless the replaced concept was missing entirely. Otherwise = feature
> creep wearing эмерджентного. Each direction must specify what it REMOVES.

---

## Foundational frame (don't re-derive)

Substrate's three memory organs map к brain anatomy. **Different recall
mechanisms = different organs**, не overlapping schemas. Keep separate.

| Organ | Recall mechanism | V2 analog |
|---|---|---|
| Sensory/motor cortex | Realtime resonance через STDP-learned W | `core/cortical_resonator.py` |
| Hippocampus | Phase/context-bound («когда мне было так — всплывает») | `core/phase_memory.py` |
| Neocortex | Semantic/relational (cosine + graph traversal) | `memory/graph.py` |

Two prior collapse attempts rejected (cortex IS memory, phase_memory+graph
merge — wrong paradigm directions; probe `scripts/cortex_memory_probe.py`
confirmed). Wins live в FLOW between organs (REM consolidation), не
collapsing them.

---

## ★ Big Move — REM consolidation (hippocampus → neocortex)

**The missing biological flow. Substrate's episodic-to-semantic transition
через sleep replay.**

### Today
- `phase_memory` grows + evicts; `graph` decays slowly; они NOT cross-
  pollinate. Episodic stays episodic until evicted; semantic stays semantic.
- `process/rem_cycle.py` does «creative merge» — partial step but no real
  replay loop.

### Direction
REM picks high-weight recent `phase_memory` entries, replays через cortex
(feeds phases into cortical channels с STDP on). Replay events boost related
`graph` node confidence via embedding similarity. After N replays
hippocampal entry can be marked consolidated → dropped. Substrate's «this
was felt then; now it's just known».

### Removes
- `pruning.DECAY_PER_RUN_BASE` schedule (decay emerges от non-replay)
- `phase_memory.max_size` cap + eviction policy («consolidated → released»)
- `CONTENT_AGE_DAYS`, `CONTENT_CONFIDENCE_THRESHOLD` magic constants

### Adds
- REM replay loop (~60 LoC), consolidation marker on nodes (~5 LoC)

**Net:** small positive LoC, paradigm gain large. Probe нужен: replay
actually strengthens relevant graph confidence? Drop hippocampal entries
only after measurable consolidation.

---

## V1 capability audit

Diff `v1/src/` против V2. Known-lost: asymmetric-K STDP cross-time (N>3,
hardware-gated — needs Polar RSA-peak + GSR). Multi-session sweep когда
appetite позволит. Litmus: don't dismiss V1 capability без verification
([feedback_v1_port_litmus](../memory/feedback_v1_port_litmus.md)).

---

## Architecture / integrity (deferred — low priority)

- **runtime.py god-object** (3435 LOC) — extract `find_resonant` / drafts /
  sensors. Cosmetic.
- **app.py → blueprints** (3179 LOC) — split routes по domain. Mechanical.
- **snapshot bolt-ons → DOMAINS** — `state_snapshot` appends after walk;
  move into registry.
- **gap B couple-candidate** — `long_period_observer.variance_shrink` →
  gentle perturb_K. Week-scale, не live-verifiable в session.
- **gap D char-cost note** — char `absorb` grows SVD basis; only live
  consumer is cortical feed. Fine.
- **Remaining silent excepts (partial gap E)** — `cognitive_engine` (~4),
  `analogy` (6), `search_memory` (graceful errors), `state_snapshot:450`,
  `autonomic` (2). All graceful, но hide drift. Defer until concrete pain.

---

## Honest deferrals

- **N>3 body phases** — V1 asymmetric-K lost в V2 rewrite (cos symmetric).
  Hardware-gated.
- **Episodic memory polish** — recall works after todo-29 fixes. UX surface
  (state-resonance spontaneously, timewave в state_phase_signature, RU date
  NL, localize named_state) remains tactical.
