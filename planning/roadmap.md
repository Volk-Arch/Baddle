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

- [ ] **Graph-core rebuild — selection, not accumulation** *(Igor 2026-06-02, architectural —
      the headline)* — The graph layer currently ACCUMULATES instead of SELECTING. Symptoms:
      scout fires endlessly and breeds near-duplicates («бесконечно похоже»); noise persists as
      confident «knowledge»; every think / scout / dialectic result is committed to graph-scope at
      the default 0.5 confidence, indistinguishable from real insight (probe 2026-06-02: median
      conf is *exactly* 0.50 — the whole confidence layer is uninformative, REM-prune can't bite).
      Rethink the core: what EARNS a place in the graph, what should never settle (noise), what
      should MERGE (near-duplicates). ✓ **Noise** DONE — S1 form-typicality gate (e521184).
      ✓ **Confidence-lifecycle** DONE (10cf4b7 + 8da9df5): work now MOVES belief — the dialectic
      grows a node's Beta evidence (thesis/antithesis = observations → variance drops, the node
      SETTLES), `is_converged` aborts on refutation («rejected» = sustained decline), `_finalize`
      drops the 0.5 floor (answer = the real outcome; resolved inherits examined evidence, max_iter
      stays raw), and REM-prune now keeps only EXAMINED / used / recent (raw scratch fades). The
      0.5-soup had structure added: examined (low-var) vs raw (high-var). REMAINING here: **scout-
      spam** (think n=3 / elaborate n=2 / scout ≤15 per fire breed raw near-dups faster than work
      examines them) + **near-duplicate merge** (on add, merge into a similar node, don't spawn). ⊙
      Shares a root with «Recall isn't resonant» below (graph/recall measures *geometry*, not
      *resonance*). ⊙ LITMUS target: dedup/merge must REPLACE the spawn-spam → net code shrinks.

- [x] **Recall isn't resonant** — *reframed + felt-weights DONE 2026-06-02 (727a2c4).* The original
      hypothesis («remove `wave_walk` / circular_similarity / the text-phase space, make recall
      resonant») was WRONG per a CLOSED decision: seam #1 (bcf07e5) measured that for TEXT wave-recall
      = cosine-RAG (same top 4/4) — semantic IS the embedder's, lives SEPARATELY in cosine/RAG
      (neocortex); three-store no-collapse (209dac4 / fce4fdb) rejected merging hippocampus (phase
      resonance) with neocortex (semantic) TWICE (catastrophic interference). So «resonance» ≠ semantic
      (category error). The RESONANT recall is the **FELT channel** — `phase_proximity`(live
      `_state_phase_signature` vs stored `state_phases`), already wired into chat via
      `llm_gateway.state_resonance_lines`. ✓ FIXED: its affect>body weights were a stale 5-d array on
      the 7-d signature → silently equal-weighted (arbitrary body cycle-phase dominated); now
      `search_memory.felt_resonance_weights(n)` derives [1×body, 2×affect] dim-aware, applied in all 3
      felt-recall paths. ⊙ Minor remaining: mood (valence/agency/burnout) is flat in-corpus → felt-
      resonance leans on arousal+body now, sharpens as mood varies across sessions; `wave_walk`'s
      RAG-redundancy (seam #1) is a SEPARATE optional cleanup, not a resonance defect — leave semantic
      separate.

- [ ] **Self-ingest** — Загрузить документацию

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **Episodic memory polish** — recall works end-to-end after todo-29 fixes.
      UX surface remaining: surface state-resonance в the UI spontaneously
      («это напоминает, когда ты…») · add timewave к `_state_phase_signature`
      (V1 time-binding → «состояние В ЭТО время») · richer RU date NL в
      `_parse_time_filter` (now only утро/вечер/…/сегодня/вчера) · localize
      `named_state` для RU display (flow → поток)

- [ ] **runtime.py god-object** *(cosmetic)* — 3435 LOC; further extract
  `find_resonant` / drafts / sensors.

- [ ] **app.py → blueprints** *(mechanical)* — 3179 LOC; split routes по
  domain (chat / config / sensors / tasks / wave).

- [ ] **gap B couple-candidate** *(week-scale, не live-verifiable)* —
  `long_period_observer.variance_shrink` → gentle perturb_K.

- [ ] **gap D char-cost note** *(niche)* — char `absorb` grows SVD basis; only
  live consumer is cortical feed. Fine; if simplifying, live-input could
  use cold `phase_sequence`.
  
- [ ] **Remaining silent excepts (partial gap E)** *(graceful, defer until
  concrete pain)* — `cognitive_engine` (~4), `analogy` (6), `search_memory`
  (graceful errors), `state_snapshot:450`, `autonomic` (2).

- [ ] **Split api/static/main.js** — 7226 LoC monolith → feature modules.
      Не paradigm shift, organizational — чтобы читаемо. Proposed layout:

      ```
      api/static/
      ├── main.js       # entry: init + refreshState orchestrator + eventBus
      ├── core.js       # escapeHtml, formatWallClockTs, common helpers
      ├── substrate.js  # avatar SVG, drawAvatar, neurochem radar,
      │                 # proximities, chem-bars, cortical, cone
      ├── chat.js       # sendChat, renderResponse, feedback, voice playback
      ├── tasks.js      # list/add/start/stop/touch/complete/defer/abandon,
      │                 # portfolio, plan edit, active task strip
      ├── goals.js      # goals list, self-goals, changelog, own_week, drafts
      ├── modes.js      # modes modal + intent detect banner + mode form
      ├── wave.js       # wave-cluster modal, recall history, memory
      │                 # timeline, constellation
      ├── metrics.js    # sync error, trajectory, influence, cognition,
      │                 # wave quality, spectrum, fragility, identity chips
      ├── modals.js     # generic modal helper + analogy + thread view +
      │                 # wave-search modals (extract ~80 LoC boilerplate × 7)
      ├── phase.js      # phase tab visualization (_phaseFetchReplay etc.)
      ├── settings.js   # config panel, LLM URL/key, embed preset, save/load
      ├── insights.js   # insights modal, 4F timeline, chem trends
      ├── audio.js      # (existing — mic + voice)
      ```

      Same template-rendering pattern + same eventBus subscriptions, just
      multiple `<script>` tags в index.html (или один bundler step если
      позже надо). Каждый file ~500 LoC = readable. Extract modal()
      helper в modals.js по ходу — saves boilerplate.
