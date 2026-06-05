# Roadmap

> ## ⊙ THE LITMUS
> **Substrate должна BE a process, не HAVE algorithms.**
> **Если делаем что-то эмерджентным — кода должно становиться меньше.**
> Litmus = emergent-vs-explicit. A change passes when (а) replaces explicit
> algorithm / magic-constant с substrate's own dynamics, AND (б) net LoC не
> grows unless the replaced concept was missing entirely. Otherwise = feature
> creep wearing эмерджентного. Each direction must specify what it REMOVES.
>
> Substrate concepts + paradigm: [../docs/](../docs/) — **how-baddle-works.md** (RU explainer) + **baddle-position-paper.md** (EN, with falsifiable claims). Все прочие docs свёрнуты в эти два; код-маппинги намеренно НЕ держим в docs (устаревают — читай код).

## Foundational frame (don't re-derive)

Substrate's three memory organs map к brain anatomy. **Different recall
mechanisms = different organs**, не overlapping schemas. Keep separate.

| Organ | Recall mechanism | V2 analog |
|---|---|---|
| Sensory/motor cortex | Realtime resonance через STDP-learned W | `core/cortical_resonator.py` |
| Hippocampus | Phase/context-bound («когда мне было так — всплывает») | `core/phase_memory.py` |
| Neocortex | Semantic/relational (cosine + graph traversal) | `memory/graph.py` |

## Architecture direction (Igor 2026-05-29)

The whole thing should resolve to ~**3–4 interacting systems**, not dozens of
modules. The shape:

| System | Role |
|---|---|
| **S1 — wave/chem substrate** | the continuous emergent PROCESS (Kuramoto body + neurochem SDE + felt-sense + self-signature + posteriors + locus_coeruleus + wave_observer). Behaviours EMERGE from its state — they are FACETS of one system, not separate engines. |
| **Memory (3 organs)** | phase_memory (hippocampus) · graph (neocortex) · cortical_resonator (cortex). |
| **S2 — LLM** | deliberate reasoning. Its tools + deep-think pipeline (`cognitive_engine`, modes, tool routing / intent selection) are **DELIBERATELY rich + explicit — the cool reasoning lives here. Do NOT "emergent-ify" S2's tooling / routing / depth; that is intentional.** |
| **Bridge** | input → S1 → (S1-confidence gates) → S2 → S2 result ingested back into S1. **Sequential.** The WEIGHT shifts toward S1 as the substrate matures (it answers from its own recall more — substrate-relative confidence, not keywords). |


## Tactical candidates
Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

- [ ] **Self-ingest** — Загрузить документацию

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **runtime.py god-object** *(cosmetic)* — 3435 LOC; further extract
  `find_resonant` / drafts / sensors.

- [x] **app.py → blueprints** *(mechanical)* — 2818-line monolith → 13 domain
  blueprints in `api/routes/`; shared `get_runtime` → `api/_core.py` (Flask-free,
  no cycle); `api/app.py` thin shell (app + ws + registration). url_map verified
  identical (111 rules), preview smoke-tested 200s across blueprints.

- [ ] **gap B couple-candidate** *(week-scale, не live-verifiable)* —
  `long_period_observer.variance_shrink` → gentle perturb_K.

- [ ] **gap D char-cost note** *(niche)* — char `absorb` grows SVD basis; only
  live consumer is cortical feed. Fine; if simplifying, live-input could
  use cold `phase_sequence`.
  
- [ ] **Remaining silent excepts (partial gap E)** *(graceful, defer until
  concrete pain)* — `cognitive_engine` (~4), `analogy` (6), `search_memory`
  (graceful errors), `state_snapshot:450`, `autonomic` (2).

- [x] **Split api/static/main.js** — 7448-line monolith → 15 feature modules
      (core/substrate/chat/avatar/wave-strips/book-cortical/metrics/tasks/
      insights/goals-modes/settings/wave-search/interaction/thread/phase-sensors),
      loaded as classic `<script>` tags in original source order. Contiguous
      slices (byte-identical reconstruction verified) so global-scope execution
      order is unchanged; the only cleanup was collapsing the 3 duplicate
      `escapeHtml` defs onto one. Organizational, not paradigm.
