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
      should MERGE (near-duplicates). ✓ The **noise** half is DONE — the S1 form-typicality gate
      (commit e521184) keeps key-mash from rewarding DA or escalating to S2. REMAINING here:
      scout-spam (up to 15 near-similar nodes per fire, seeded from its own recent output) +
      near-duplicate merge + the unconditional graph-scope commit at default 0.5 conf. ⊙ Likely
      shares a root with «Recall isn't resonant» below: the graph/recall layer measures *geometry*,
      not *resonance*. ⊙ LITMUS target: selection must REPLACE the unconditional commit + the
      scout-spam → net code shrinks.

- [x] **Novelty doesn't discriminate signal from noise** — *DONE 2026-06-02 (commit e521184):* the
      missing **structure term** shipped. `char_encoder.typicality` (log-prob of char transitions
      under the substrate's own self-grown co-occurrence model = form-fluency) × `information_gain`
      gates DA, and gates the chat→S2 escalation — so key-mash earns no dopamine and pulls no
      deep-think (Kahneman: S1 rejects noise before S2). Human-like: familiar form lands at once,
      unread vocabulary warms up with the corpus, gibberish never lands. §7 caveat→resolution in
      the paper. The probe trail that got here (premise overturned; all three reuse-existing-signal
      gates fail) — ⊙ FIRST answered:
      NO default/cap. The embedder DOES separate meaning from noise (nomic cos meaning–meaning 0.26
      vs meaning–noise 0.11); graph is clean 768d. The live «identical 0.6948» was a transient
      artifact — both texts were absent from the then-graph, so equidistant; once stored (a noise
      think-run left 10 nodes) the numbers diverge. Deeper truth: `novelty = 1 − nearest-memory-sim`
      measures FAMILIARITY (distance), not LEARNABILITY — a genuinely novel MEANINGFUL input is as
      far from memory as noise, so the Wundt gate suppresses both as «too alien» (familiar-from-far,
      not signal-from-noise). All three «reuse-an-existing-signal» gates were verified to FAIL:
      info_gain (distance) · think-convergence/confidence (LLM confabulates — a full deep-think on
      a noise string completed at conf 0.58) · REM-prune (noise sits AT median conf 0.50). Only zlib
      compressibility cleanly split random noise (>1.0 vs ~0.8) — but that's a NEW structural signal.
      Decision (Igor): don't bolt a gate on now — design a REAL noise-selection mechanism inside the
      graph-core rebuild. §7 caveat written into `docs/baddle-position-paper.md`.

- [ ] **Deliberate learning mode — «галочка обучения»** *(Igor 2026-06-02)* — the S1 form-gate
      (e521184) rejects unfamiliar FORM, so a brand-new vocabulary / domain only warms up PASSIVELY:
      `char_encoder.absorb` is unconditional → repeated exposure raises typicality until it lands,
      but the *meaning* of the early unfamiliar encounters is gated out meanwhile. Passive already
      satisfies «a mechanism exists» (human-like perceptual learning). For learning a new domain «с
      нуля» on purpose (a human sitting down to study), add a DELIBERATE channel that relaxes the
      gate + forces encode. Two shapes: (a) emergent — modulate the gate by **ACh** (Hasselmo
      plasticity gate); ⊙ MUST ride TONIC learning-intent ACh, NOT the phasic arousal of the current
      input, else noise lifts its own ACh and opens its own gate (self-leak). (b) explicit — a UI
      «учусь» toggle lifting plasticity for the session (no self-leak; the literal галочка).

- [ ] **Recall isn't resonant — `wave_walk` has no frequency** *(scrutinized live, 2026-06-02)* —
      In an architecture built on resonance + frequency (cone carrier ν, body Kuramoto ω, «recall
      = what surfaced when I FELT like now»), the central text-recall `process/chat.wave_walk` is
      NOT a wave and has no frequency: event-driven (once per chat message, `n_steps=3` fixed, NOT
      per-tick), a discrete geometric walk over STATIC stored phases via `circular_similarity`
      (shift-invariant — measures Δ-vector coherence, not phase-closeness; amplitude-blind). It
      rides none of the substrate's clocks (ω / ν / timewaves / 5 Hz tick) and is decoupled from
      the living state — the code says «pure text-space traversal, не body» and the cursor starts
      from `encode(user_text)`, NOT `body[:3]` (contradicting its own docstring step 1). ⊙ SAME
      root as the cochlear-recall defect found this session: `circular_similarity` is the wrong
      metric — recall computes geometry, not resonance. Direction: make recall a real RESONANCE —
      phase-proximity on the substrate's live frequency / body-state folded into the query — not
      static similarity. Bigger than the novelty gap; an architectural item. ⊙ LITMUS-positive:
      likely REMOVES the parallel text-phase space + the shift-invariant metric, replacing them
      with the substrate's own dynamics (emergent → less code).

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
