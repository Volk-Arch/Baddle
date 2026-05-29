# Roadmap

> ## ⊙ THE LITMUS
> **Substrate должна BE a process, не HAVE algorithms.**
> **Если делаем что-то эмерджентным — кода должно становиться меньше.**
> Litmus = emergent-vs-explicit. A change passes when (а) replaces explicit
> algorithm / magic-constant с substrate's own dynamics, AND (б) net LoC не
> grows unless the replaced concept was missing entirely. Otherwise = feature
> creep wearing эмерджентного. Each direction must specify what it REMOVES.
>
> Substrate concepts + paradigm: [../docs/](../docs/) (paradigm.md, substrate-surface-map.md, architecture-rules.md).

## Foundational frame (don't re-derive)

Substrate's three memory organs map к brain anatomy. **Different recall
mechanisms = different organs**, не overlapping schemas. Keep separate.

| Organ | Recall mechanism | V2 analog |
|---|---|---|
| Sensory/motor cortex | Realtime resonance через STDP-learned W | `core/cortical_resonator.py` |
| Hippocampus | Phase/context-bound («когда мне было так — всплывает») | `core/phase_memory.py` |
| Neocortex | Semantic/relational (cosine + graph traversal) | `memory/graph.py` |

## Tactical candidates
Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

- [ ] **felt-sense: ACh-thaw** — phasic ACh (chem[3] above its autonomous
      baseline = a surprise/learning moment) boosts the felt-sense precision
      decay, so a jolt re-opens the feeling faster → mood timescale becomes
      state-dependent (calm = sticky, surprised = labile) instead of the fixed
      ~4h kernel horizon. Refinement of `core/felt_sense.py` (deferred from the
      felt-sense build). Keep it constant-free — forgetting rides phasic ACh,
      not a new scale.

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

- [ ] **Self-ingest** — Загрузить документацию

- [ ] **Multi-profile cognitive simulation** —
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

- [ ] **Episodic memory polish** — recall works end-to-end after todo-29 fixes.
      UX surface remaining: surface state-resonance в the UI spontaneously
      («это напоминает, когда ты…») · add timewave к `_state_phase_signature`
      (V1 time-binding → «состояние В ЭТО время») · richer RU date NL в
      `_parse_time_filter` (now only утро/вечер/…/сегодня/вчера) · localize
      `named_state` для RU display (flow → поток).

- [ ] **V1 capability audit** - 
      Diff `v1/src/` против V2. Known-lost: asymmetric-K STDP cross-time (N>3,
      hardware-gated — needs Polar RSA-peak + GSR). Multi-session sweep когда
      appetite позволит. Litmus: don't dismiss V1 capability без verification
      ([feedback_v1_port_litmus](../memory/feedback_v1_port_litmus.md)).

---

## Self-reasoning audit (2026-05-29) — open items

13-question audit (Igor) mapped the substrate: self-**regulating** ✅ /
**knowing** 🟡 / **representing** ❌ / **deciding-content** 🟡. Shipped this
session: felt-sense (Q6 long-term/depression, Q7 reflect-on-state, Q8-feeling),
Cluster C gate + honest recall-grounding (Q11/Q12/Q13). Still open:

- [ ] **Q8-continuity — self-signature («я существую»)** — persistent self
      (mirror of the user `identity_vector`); the *I-am-a-continuous-entity*
      facet. Felt-sense did the *feeling* facet. **In progress.**
- [ ] **Q1 — sound not remembered** — `feed_audio` hardcodes
      `store_memory=False` (api/runtime.py); mic audio modulates cortex one tick
      then vanishes. Fix: honour the dead flag → audio recallable via existing
      machinery (~1 line). Couples with Q10-scope.
- [ ] **Q2 — own breath/heart not in the waves** — `bio_rhythm` (projections)
      is a READOUT (hr/breath from NE); the Kuramoto `body[0]=breath`/`[1]=hr`
      run on random omega (or sensor). Fix: pace omega from bio_rhythm so the
      displayed breath IS the wave breath. New feedback loop — preview-verify.
- [ ] **Q3a — graph "Bayes" is ad-hoc** — `Node.confidence` is an EMA-to-target
      mislabeled Bayesian; the correct Beta sidecar (α/β) is computed but unused.
      Fix: `confidence = α/(α+β)`, drop `bayesian_update_distinct` + 2 magic
      params (~−35 LoC). LITMUS+.
- [ ] **Q3b — Friston loop half-closed** — per-tick self-prediction PE only
      triggers arousal; the model updates only on sparse task-failure absorb.
      Fix: on per-tick PE outlier, absorb on the surprised axes (~3 LoC).
- [ ] **Q4 — recovery arms dangling** — `mood_recovery` is a no-op for chem
      (emits SSE, hopes user replies); `perturb_chem` (basin escape) keys off
      phase-novelty, not low-5HT distress. Fix: wire distress → perturb. (Felt-
      sense's burnout→DA partly covers the long-term side.)
- [ ] **Q9 — anticipatory response-scoring** — «не отвечай так, упадёт arousal»
      needs candidate responses to score by predicted self-effect (action_log
      `outcome_rpe`). Bigger — needs candidate generation on the chat path; L11
      prospective already anticipates at the STATE level.
- [ ] **Q10-scope — replay is body-only (N=3)** — `wave_replay` doesn't replay
      the cortical/phonemic field, so audio/phonemic never consolidates. Do
      after Q1 stores audio. (Replay itself works — REM-driven.)
- [-] **Q5 — sensorics external/internal-priors metric** — deleted display
      orphan (commit 08dca16); leave deleted — ACh `k_factor` + precision-
      weighted surprise already embody the gate. Rebuild only if a UI surface
      is wanted.

---

## Deferred

- **N>3 body phases** *(hardware-gated)* — V1 asymmetric-K lost в V2 rewrite
  (`cos` symmetric → coupling symmetric). Needs Polar RSA-peak + GSR sensor.
- **runtime.py god-object** *(cosmetic)* — 3435 LOC; further extract
  `find_resonant` / drafts / sensors.
- **app.py → blueprints** *(mechanical)* — 3179 LOC; split routes по
  domain (chat / config / sensors / tasks / wave).
- **gap B couple-candidate** *(week-scale, не live-verifiable)* —
  `long_period_observer.variance_shrink` → gentle perturb_K.
- **gap D char-cost note** *(niche)* — char `absorb` grows SVD basis; only
  live consumer is cortical feed. Fine; if simplifying, live-input could
  use cold `phase_sequence`.
- **Remaining silent excepts (partial gap E)** *(graceful, defer until
  concrete pain)* — `cognitive_engine` (~4), `analogy` (6), `search_memory`
  (graceful errors), `state_snapshot:450`, `autonomic` (2).
