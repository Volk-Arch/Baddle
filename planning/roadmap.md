# Roadmap

> ## ⊙ THE LITMUS
>
> **Если делаем что-то эмерджентным — кода должно становиться меньше.**
> Каждый chunk либо удаляет explicit algorithm, либо заменяет его на
> substrate's own dynamics. Добавил code без удаления того что он
> субсумирует → feature creep wearing эмерджентного.
>
> Open architectural seams (где это применимо): [architectural-directions.md](architectural-directions.md).
> Substrate concepts + paradigm: [../docs/](../docs/) (paradigm.md, substrate-surface-map.md, architecture-rules.md).

---

## Tactical candidates
Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

- [ ] **Sampling-parameter modulation от substrate state** — alternative
      к surface_state_to_llm. Substrate's chem влияет на LLM call
      parameters, не на prompt content: NE → temperature (high → spread
      out), 5HT → top_p / typical_p (low → narrower distribution),
      ACh → frequency_penalty (more repetition gating), hub_active →
      momentary temperature spike. LLM never sees biology text, но its
      sampling distribution shifts с substrate's state — substrate
      «colours» response through decoding, не through narration. Igor
      2026-05-28 «может ему не говорить о состоянии вообще, а только
      управлять параметрами».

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

## V1 capability audit

Diff `v1/src/` против V2. Known-lost: asymmetric-K STDP cross-time (N>3,
hardware-gated — needs Polar RSA-peak + GSR). Multi-session sweep когда
appetite позволит. Litmus: don't dismiss V1 capability без verification
([feedback_v1_port_litmus](../memory/feedback_v1_port_litmus.md)).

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
