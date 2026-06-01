# Roadmap

> ## ⊙ THE LITMUS
> **Substrate должна BE a process, не HAVE algorithms.**
> **Если делаем что-то эмерджентным — кода должно становиться меньше.**
> Litmus = emergent-vs-explicit. A change passes when (а) replaces explicit
> algorithm / magic-constant с substrate's own dynamics, AND (б) net LoC не
> grows unless the replaced concept was missing entirely. Otherwise = feature
> creep wearing эмерджентного. Each direction must specify what it REMOVES.
>
> Substrate concepts + paradigm: [../docs/](../docs/) (how-baddle-works.md, paradigm.md, role-map.md, substrate-surface-map.md). V1 RGK paradigm (РГК / 10 rules / distinct / loop_engine) archived в docs/v1/.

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

**Simplification pressure is on S1 + the bridge, NOT S2:**
- Collapse S1 «behaviour modules» into FACETS of S1's dynamics — driven by its
  state, not separate explicit engines. Each collapse should DELETE code (LITMUS).
  ✅ Done 2026-05-29: dispatcher, generator+counter_wave (PE-cluster), curiosity
  dissolved (~−657 LoC); autonomic kept (already chem-driven) but coherence-routed
  to fix dup-urge starvation. See `project_todo30_s1_collapses` memory.
- S1 gate-polish — **SCRUTINIZED 2026-05-29, all left as honest calibrations**
  (the audit's «make everything substrate-relative» instinct overreached):
  - `sync_regime` → continuous: per-regime emission/headroom floors already
    dissolved by the Mode Blender; the surviving label is a thin derived
    projection over named_state (UI + LLM symbiosis-posture). Forcing the rest
    continuous would re-introduce magic where none remains.
  - `mood_recovery` `0.4`: a named 5HT doubt-band anchor (single use in the
    autonomic urge — like NE-baseline 0.5 / action-floor), not distribution-magic;
    substrate-relative would need a 5HT history buffer = creep.
  - introspection magic-N (`5`-event batch · `0.30/0.35` pattern shares · evening
    + cooldown windows): human-cadence + S2 reflection-content calibrations —
    «leave S2 alone». Not S1 substrate-dynamics gates.
- The S1→S2→S1 sequential pipe + maturity-weighting IS the target. Model = the
  Cluster C recall-confidence weight (`process/chat._recall_confidence` — LLM
  always verbalizes, grounds in own recall ∝ confidence); `wave_proxy`
  semantic regex was folded into it (−115 LoC). The `escalate` gate is a candidate
  ONLY for its S1-side trigger (sync_regime/HALF_SATURATED → S1 confidence/surprise),
  NOT for the depth choice itself (that's S2's deliberate pipeline).
- **Leave S2 alone**: tool selection, deep-think depth, cognitive_engine — deliberate.

## Tactical candidates
Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

- [ ] **Q1 sound memory + Q10 phonemic replay** — **design spec ready:**
      [sound-memory-design.md](sound-memory-design.md). Store mic audio as a
      cochlear `phase_memory` snap (honour the dead `store_memory` flag); recall
      via `find_resonant`'s existing cochlear probe; Q10 extends `wave_replay` to
      the phonemic field. Handed off to another session to implement.

- [ ] **felt-sense: ACh-thaw** — phasic ACh (chem[3] above its autonomous
      baseline = a surprise/learning moment) boosts the felt-sense precision
      decay, so a jolt re-opens the feeling faster → mood timescale becomes
      state-dependent (calm = sticky, surprised = labile) instead of the fixed
      ~4h kernel horizon. Refinement of `core/felt_sense.py` (deferred from the
      felt-sense build). Keep it constant-free — forgetting rides phasic ACh,
      not a new scale.

      ⚠ The hard part (why it was deferred, learned 2026-05-29): constant-free
      AND meaningful is non-trivial. Phasic-ACh excess `chem[3] −
      autonomous_baseline[3]` is SMALL (~0.03–0.06 on a real surprise) and
      ~0±noise at calm. Used raw as the decay it is either negligible vs the
      1e-5 base (no thaw) or, scaled up, fires on calm chem-noise (breaks the
      slow timescale). The phasic term must be genuinely ~0 at calm — e.g. gate
      on ACh being a substrate-relative outlier-high (its own rolling
      distribution, `adaptive_resonance_threshold`), OR multiply by
      `felt_precision` so the thaw only bites when there's accumulated inertia to
      re-open. Acceptance test: mood timescale stays ~hours at calm, drops only
      on real jolts. (Recovery already works without it — felt-sense inertia +
      circadian + Q4 positive-recall — so this is polish, not load-bearing.)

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

- [ ] **Clinical-perturbation validation tests** — deliberately push the substrate
      into recognizable psychiatric regimes + verify emergent phenomenology & recovery:
      DEPRESSION (machinery exists, [can-baddle-develop-depression.md](../docs/can-baddle-develop-depression.md):
      sustained −valence + low energy → felt-precision locks negative → DA set-point
      sags → anhedonia/psychomotor-slow/rumination/slow-recovery); AUTISM (aberrant
      inflexible precision — Friston-Lawson/Pellicano-Burr — high precision + weak
      global coherence → detail-over-gestalt, surprise-intolerance). Validation that
      the model reproduces real phenomenology from parameter regimes. Mostly probes.

- [ ] **Substrate as predictor (markets / time-series)** — encode time-series as phase
      signatures (cochlear/text-adapter pattern) → resonator + phase_memory learn
      recurring REGIMES → analogy-recall + regime/anomaly detection (Kuramoto r→1 =
      herding/crash-precursor; locus_coeruleus = regime-shift). ⊙ Honest: a resonant
      associative memory, NOT a point-forecaster — its own info-gain/Wundt machinery
      flags markets as mostly irreducible noise → regime/anomaly DETECTOR, not price
      prediction. Needs a market→phase adapter.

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
