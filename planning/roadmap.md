# Roadmap

> **Status (end of 2026-05-15):** Post-merger work continuing.
> **1188/1188 tests passing.** todo-24, 49 commits ahead of main.
>
> Big 2026-05-15 session: § Personality radar **DONE (6/6 axes)** ·
> § Constants audit **DONE codebase-wide (~40 modules)** · Metrics-tab
> UI redo first pass · V1 port audit top-tier **DONE (#9, #2, #4)** —
> only #1 (DECIDE — paradigm caveat) remains in top tier.
>
> 2026-05-14: V3 merger COMPLETE (Phase 3a-3g). Substrate = pure wave
> organism per `docs/wave-paradigm.md` + `docs/resonance-model.md`.
> Companion paradigm (8/8, 2026-05-13) + V3 task-domain surface +
> WaveBridge timewave-source. Detail → memory `project_v3_phase3*` +
> `project_v2_companion_*` + `project_personality_radar_axes_20260515`
> + `project_constants_audit_20260515`.
>
> **Next: #1 transfer/analogies (DECIDE) · push origin/todo-24 · v1/
> endgame · candidates F/G/H/J · UI Wave-tab redo.**

---

## 🎯 Прайм-директива

`sync_error = d(model_prediction, user_action)` ≈ free energy F at equilibrium.

### Принципы
1. **Параметр с теоретической основой не выходит на переговоры** — Friston / Hopfield / нейрохимия остаётся, калибруется.
2. **Substrate должен быть видим, не только метрики** — каждое feature имеет observable channel.
3. **LLM = narrator своего substrate state, не fabricator** — substrate имеет independent dynamics.

---

## Post-merger consolidation — Igor's notes (2026-05-14)

V3 merger done. Igor's backlog for what's next — unordered, pick by
appetite. Endgame `git rm -r v1/...` + push to origin still pending.

**Cleanup / consolidation**
- **Move V2 → repo root.** `baddle-v2/` becomes the project. The bigger
  version of the endgame (`git rm -r v1/...` then relocate). Deliberate,
  one go — `docs/` stays.
- **V1 port audit.** ✅ DONE 2026-05-14 — `v1/src/` scan (114 files),
  9 grey-area items in § **V1 port audit findings** below; 3 top-tier
  PORTed in 2026-05-15 session (#9, #2, #4), only #1 (DECIDE) remains
  active. V1 runtime-safe to delete (zero imports от `baddle-v2/`).
- **Logic audit.** Read the whole V2 surface — where the merger
  over-complicated, where a primitive does it simpler, where a concept
  got implemented wrong. A `feedback_v2_anti_bloat` retrospective.

**UI**
- **Full UI redo, V1-style layout.** Re-lay the pages properly — group
  related panels, make it genuinely usable. Supersedes the old piecemeal
  "UI integration of new metrics" candidate.
  - ✅ Metrics-tab first pass (`38d4825`, 2026-05-15) — 8 named sections
    with dividers · chip-strip trimmed 10 → 4 essentials · 6 diagnostic
    chips relocated к «Key state» section · dead `flavor-panel` removed
    · `posteriors-trail` cold-start fixed · 2 cones disambiguated
    («Resonator field» / «Aperture cone — NE-driven»).
  - ✅ Wave-tab first pass (2026-05-15) — same metrics-section pattern,
    4 named sections: **Резонатор** (cortical + cone + phase coherence)
    · **Связи** (coupling W heatmap) · **Память** (timeline +
    constellation pair) · **Вход** (book ingest). No panels removed;
    no behavior change.
  - ✅ Assistant front page = emission feed (2026-05-15) — `Runtime.
    emissions` composes antenna + spontaneous + scout/pump/collapse/REM/
    idea graph nodes + drafts into one ranked list; UI panel between
    avatar and chat input shows last-seen-aware «X новых» badge +
    mark-as-seen ✓. Goals tab unchanged.
- **Metrics tree.** State is scattered across chips/panels — build a
  structured tree so the substrate is legible at a glance. **→ falls out
  of § Unifying principle below** — the tree IS the projection structure
  made visible; don't design it separately.

**Concept clarity (→ docs/)**
- **Role map.** Write the pipeline out: Human → Wave enriches the query →
  LLM → Wave → Human, + Wave stores memory + computes metrics. One doc,
  each component's role explicit.
- **Autonomy framing.** baddle is autonomous — the metrics shown are ITS
  state, not the user's. The user only *pushes* it; the meaningful
  quantity is the *vector* of where the user pushes — **direction AND
  rhythm**: when / how often / in what bursts the user interacts is part
  of the push, not just what they say. A behavioural-sequence signal,
  distinct from semantic content (per the Article-2 «client = vector»
  read) — composes with the timewave-source. Sharpens the companion
  paradigm (`project_philosophy_3branches` + companion memory).
- **Positioning — protocol vs app.** Vision: Baddle = a *protocol*
  between human and any LLM — the layer you route through everywhere, it
  remembers you. Architecturally consistent already (LLM is peripheral /
  swappable — `LLMConfig`, `/api/config`). But «protocol» is aspirational
  — current Baddle is «an app whose core is the substrate». The protocol
  form (middleware in any client) is a *different product surface* and
  raises the validation bar (must be invisibly-good — fast, reliable,
  never in the way). Near-term: prove the substrate's value in app-form
  first. Local LLM is a *feature*, not a compromise — it forces the
  substrate to carry the value; keep it the permanent baseline (A/B vs a
  big paid LLM measures the substrate's actual contribution).

**Testing**
- **Human-double tests.** Beyond unit tests — a synthetic user that
  replays a week of realistic usage end-to-end. Catches integration
  drift the unit suite misses.

**Resolved from the notes**
- *named_state→8* — already done (`ce66c74`): 8-region Voronoi anchors +
  `named_state` + `named_state_proximities` in `core/projections.py`,
  tested (`test_state_metrics.py`), UI has 8 colors + 8 tooltips. Only
  the `projections.py` module docstring is stale ("placeholder") — a
  trivial cleanup, fold into the logic audit.

---

## Unifying principle — substrate as single source (2026-05-14)

Emerged from the Habr-articles discussion. Reframes notes #1
(holographic), #3 (unified metrics), #5 (metrics tree) and part of #4
(logic audit) into **one direction.**

**The principle.** There is one thing — the substrate. Everything else
relates to it exactly two ways:
- **Projection** — every user-facing metric is `f(state)`.
  `core/projections.py` already proves it (`named_state`, `capacity`,
  `sync_regime`, `balance`, `q_factor` … all pure projections;
  `project(domain)` is the unified entry).
- **Stamp** — every artifact the substrate emits (graph node, draft,
  response, briefing) carries `phases_at_creation` — a compressed
  imprint of the substrate-at-creation. This *is* the «holographic
  principle» from the technotropic Habr article — Baddle already has it
  via the phase signature; no need to chase the article's literal
  fractal-code version (overkill).

It is currently **true but enforced by convention, not construction.**
Two structural moves make it real — both are *simplifications* (less
hand-code, more structure):

1. **`state_snapshot()` from a projection registry.** Today it's
   hand-assembled in `runtime.py` (~40 keys). Make it generated:
   `state_snapshot = {domain: project(domain, …) for domain in DOMAINS}`.
   `project(domain)` already hints the structure. Unifies the compute +
   API surface — and **the metrics tree (#5) falls out for free**: the
   tree IS the domain structure made visible.
2. **Rich phase-stamp automatic at `add_node`.** Today phase-tagging is
   bolted on per-call-site (chat, scout/pump/REM, drafts — each wired
   separately; Phase 3g chunk 1 did some). Make it automatic + richer:
   every node stamped `{phases, sync_regime, pattern_health}` (the
   `core/action_log.py` entry pattern) at creation. Then any artifact is
   a core-sample of the substrate **by construction** — the holographic
   principle, enforced.

**The thin verb — `emit`.** Of the four verbs (perturb → evolve →
project → emit), `emit` is the one that needs *developing*, not just
enforcing — see § **Emission** below.

---

## Emission — the substrate's outward voice (2026-05-14)

The 4th verb (perturb → evolve → project → **emit**) — and the one that
needs *developing*, not just enforcing. It is also, per the «why would a
user return» discussion, **the product surface that creates the return
loop**: «what it did while you were away» *is* the emission feed.

**Currently scattered.** Baddle already emits — biological-antenna
observations, scout/pump graph nodes, spontaneous z-score recall, REM
emotional/creative output, intent-router + antenna workspace drafts, the
morning briefing. But every emitter has its own surfacing path: there is
no single emission channel, no shared salience, no «since you were last
here» cursor. Emissions scroll by as SSE events or land in disparate
buffers.

**Anti-bloat shape — a view, not a subsystem.** Per the unifying
principle, emission-as-first-class is NOT a new store — it's a
*composition over what already emits*:
- **Unified `emissions()` view** — one query over the existing emitters
  (graph nodes by kind + antenna buffer + spontaneous), returning a
  ranked feed.
- **Salience** — curated, not dumped. Gated by substrate state (PROTECT
  emits less; high `pattern_health` surfaces more) — the antenna's
  1/hour throttle, generalised.
- **Last-seen cursor** — so «what's new since you were here» works (the
  one genuinely new piece — session threading has turn-indices, not an
  emission-review timestamp).
- **Front page = the emission feed.** The UI redo's first screen for a
  returning user *is* this — not the chat box.

**Composes with the rest.** The rich stamp (Unifying principle, move 2)
is the foundation — once every emitted artifact carries
`{phases, regime, health}`, the feed becomes queryable + rankable
(`find_resonant` over emissions = «show me what resonates with my state
right now»). It unifies candidate J (cultivated ideas are emissions),
the antenna, spontaneous recall, the briefing — into one outgoing voice.

**Reactive vs proactive.** A chat reply is *reactive* emission
(perturb → … → emit-in-reply). The return loop is fed by *proactive*
emission — the substrate speaking unprompted. Keep the distinction: the
feed is the proactive channel.

**✅ MVP + salience gating landed 2026-05-15.** `Runtime.emissions` +
`GET /api/emissions` + `#emissions-panel` в Assistant tab между avatar
и input. Composition over what already emits (antenna · spontaneous ·
scout/pump/collapse/REM/idea graph nodes · pending drafts). Each item
scored = `kind_weight × exp(−age/3600s)`; substrate sync_regime sets
the «curation level» floor (FLOW 0.05 → PROTECT 0.25). Ranking
switches от pure-recency к salience-desc; recency still contributes
via age-decay term. `since_ts` (client localStorage cursor) + `floor`
override (debug / «show everything») both supported via endpoint
query params. Per-kind weights: antenna 1.0 / spontaneous 0.9 /
collapse-rem-draft 0.85-0.8 / idea 0.65 / scout-pump 0.55.

---

## Personality radar — substrate as mirror (2026-05-15) — ✅ 6/6

Manifestation of § Unifying principle + § Emission as a UI feature. 6
bipolar axes, Bayesian-grounded, substrate showing the user themselves
as continuum-positions (not labels). All 6 shipped — A truth_source ·
B DMN/TPN bias · C engagement (Σ precision) · D agency · E focus
(Q-factor) · F tempo (HRV). UI panel в Metrics tab (Wave 1 `57192c8`).
Detail + 6-axis table в memory `project_personality_radar_axes_20260515`.

**✅ Trait/state split** (2026-05-15) — radar axes A · D · E carry
`trait_position` (slow priors baseline) alongside `position` (current
state). A/D via `precision_proximities` с neutral chem + actual
posterior precision; E via `mean(posterior_confidence)` separate from
the Q-factor mix. C/F/B stay single (inherently single time-scale).
UI renders trait as a faded dashed marker the state dot orbits.
Surfaces divergence honestly («обычно фокус, сейчас многомерность»).

## § Constants audit — codebase ✅ DONE (2026-05-15)

~40 modules surveyed across `core/`/`process/`/`memory/`/`adapters/`/
`api/`. All follow «expose-as-kwarg» OR «module-level-named-const»
discipline; `precision_map.py` was the localized exception (refactored
`c70ffa2` — 6 magic literals → named consts, `RADAR_BALANCED_THRESHOLD`
unified between `precision_scales` и `projections._scale_dict`).
Behaviour identity preserved (1188 tests passing). Remaining: a
calibration pass (c → b) когда real-user-data materialises — not
blocking. Detail → memory `project_constants_audit_20260515`. Confirms
paradigm-fit at code-hygiene level (`feedback_v1_port_litmus`).

---

## V1 port audit — findings (2026-05-14)

Full `v1/src/` scan vs `baddle-v2/` provenance map + the merger plan's
«What NOT to port» list. **Bottom line:** the merger was executed with
discipline — substrate math, wave engine, graph ops, Cognitive Engine,
LLM tool suite all have provenance-commented V2 homes; everything on the
explicit drop list (21 detectors, `nand`, `cognitive_loop`,
`mode_blender`, dual-resonator, EMA/RollingBuffer) is correctly absent.
`v1/` is runtime-safe to delete *now* (zero imports / path-refs from
`baddle-v2/` — all `v1` mentions are provenance comments). git history
retains `v1/` regardless, so none of the below *blocks* deletion — but
each needs an explicit keep/drop call so nothing vanishes silently.

9 grey-area items, ordered by confidence it's a real gap:

### 1. `transfer/analogies.py` + `transfer/refine.py` — analogy probe/refine UX
**Confidence: MEDIUM · Action: DECIDE (keep paradigm-neutral part / drop)**
- **What:** on a sync deficit (empty content / axis mismatch / phase
  mismatch) V1 probes the user with an analogy question («вспомни случай
  когда…»), scores the answer's resonance (embedding cos-sim vs a
  target-state seed), and blends chem toward the target. `refine.py`
  reformulates rejected responses through the user's known patterns
  (past accepted analogy answers + their own chat text). A whole
  `/analogy/answer` endpoint + 16-question library (V1 W16.2 / W16.5).
- **Verdict:** MISSED? — no V2 counterpart, not on the drop list.
- **Paradigm caveat:** the «blend chem toward target» piece writes to
  the *user-side* resonator — incompatible with V2's single-resonator
  companion paradigm. But the probe-question + resonance-scoring +
  response-refinement *pattern* is paradigm-neutral.
- **Action:** real keep-or-drop decision. If kept, port only the neutral
  probe/score/refine, drop the chem-blend.

### ✅ Ported in 2026-05-15 session

- **#9 `substrate/horizon.py:to_llm_params`** — precision → LLM
  temperature/top_p modulation. Landed `f570f22` as
  `core/projections.substrate_llm_params(q_factor)` (V1 formula exact)
  + `LLMConfig.substrate_modulation = True` default. Composes с
  § Unifying principle (4th proof of projection-registry).
- **#2 `memory/graph_logic.py:score_action_candidates`** — per-variant
  RL readout. Landed `6698988` as `ActionGraph.score_action_candidates`.
  Closes the RL loop (storage без readout was half-wired).
- **#4 `wave_engine/proxy.py` Roles 4 & 5** — chronological + time-
  anchored chat recall. Landed `4b23298` in `process/wave_proxy.py`
  с regex intent gates + dispatch к `Runtime.resonant_at_time`.

### 1. `transfer/analogies.py` + `transfer/refine.py` — analogy probe/refine UX
**Confidence: MEDIUM · Action: DECIDE (keep paradigm-neutral part / drop)**
- **What:** on sync deficit V1 probes user with an analogy question,
  scores answer's resonance (embedding cos-sim vs target-state seed),
  AND blends chem toward target. `refine.py` reformulates rejected
  responses through user's known patterns. `/analogy/answer` endpoint
  + 16-question library (V1 W16.2 / W16.5).
- **Paradigm caveat:** «blend chem toward target» writes к *user-side*
  resonator → incompatible с V2 single-resonator companion paradigm.
  But probe-question + resonance-scoring + response-refinement *pattern*
  is paradigm-neutral.
- **Action:** keep-or-drop decision. If kept, port only the neutral
  probe/score/refine, drop the chem-blend.

### Deferred / note (#3 + #5–#8)

- **#3 `loop_engine.LoopCalibration`** — Welford per-loop weights tied
  к the full 5-loop engine (deferred к «V4» per merger plan). Note as
  deferred-with-V4.
- **#5 `simulate_text` / `generator.rollout`** — «what if I say X?»
  playground. No V2 equivalent. DECIDE if wanted (likely intentional cut).
- **#6 `event_compressor.py`** — HRV event-based compression
  (100–1000× log reduction). V1 doc itself says rolling buffer
  «достаточно». Revisit if long-term HRV history matters (couples с
  candidate H daily-summary).
- **#7 `force_synthesize_top` + `solved_archive`** — tied к dropped
  `cognitive_loop`/`nand` + goal-FSM; `_finalize` in Cognitive Engine
  arguably subsumes. CONFIRM subsumed, else note dropped.
- **#8 `patterns.py` + `suggestions.py` + `recurring.py` / `plans.py`**
  — weekday-pattern detector; V2 covers the *shape* via workspace-draft
  + briefing + goals; specific weekday×category detector unported.
  Couples с metrics-tree / candidate H.

**Top-tier recommended order:** **#9 ✅** · **#2 ✅** · **#4 ✅** · #1
(decide). None block the `v1/` deletion or the move-to-root.

---

## Active candidates

Ordered by effort. Independent — pick любой.

### F. Real Polar BLE (~3-4ч · hardware-bound)
HRV adapter wired via `/api/feedback` (HRV simulator). Real Polar:
- Web Bluetooth API page (separate)
- Receive RR intervals → POST `/api/sensor/hrv`
- body[1] hr_phase updates real-time

Requires Polar device + Web Bluetooth permissions UX.

### G. Video / webcam input (~6-8ч)
Webcam → cortical slot [19, 24) (reserved для video, currently empty).
- `getUserMedia({video:true})` → MediaStreamVideoTrack
- 1-2 Hz frames (no need 30fps)
- Lightweight features (brightness, motion, hue, edge density) → 5-d → 5 phases
- Display webcam tile в Assistant tab (~120px corner)

### H. Daily summary / week trends (~4-5ч · embodied diary UX)
Substrate's chem/posterior trajectory over days surfaced:
- Daily chip — «balance avg today: 1.05»
- Week sparklines per chem axis
- Search by state — «показать что я читал когда balance > 1.2»

Foundation для surfacing biological antenna observations.

Files: `api/runtime.py` state_history buffer + `/api/metrics/daily` + Metrics tab panel.

### I. Time-keyed retrieval — время как ось памяти (~3-4ч remaining)
**Foundation DONE (`b4bcb8d`):** WaveBridge `query_timewaves` source —
derives a node's circadian/ultradian/infradian signature от `created_at`,
ranks by *weighted* `phase_proximity` (not shift-invariant
`circular_similarity`). `phase_proximity` gained per-channel weights;
`TimeWaves.phases_at` + `week_seconds_from_iso`; `Runtime.resonant_at_time`
+ `GET /api/resonant/time`.

Features still open on top of the source:
- **Rhythmic déjà vu** — substrate спонтанно surface'ит память от «этого
  часа суток на прошлой неделе». Circadian-резонанс как spontaneous
  trigger (`process/spontaneous.py` — add a timewave-probe source).
- **Rhythm-aware briefing** — morning briefing подтягивает «что ты обычно
  делаешь в этот час» из time-keyed памяти (composes with candidate H +
  the Phase 3f briefing).
- **Temporal pattern surface** — «ты в это время суток читаешь физику» —
  concrete pairing of time и content (LongPeriodObserver sees drift,
  time-key sees the specifics).
- **UI** — surface `/api/resonant/time` somewhere (composes with the UI
  redo + metrics tree above).

### J. Idea cultivation — ✅ DONE (full mode, 2026-05-15)
Drop a raw idea → substrate develops it through `hybrid_think` → result
lands as a workspace draft. Pure composition над existing infra.

- ✅ **Entry point** (`3568c61`) — UI «Идеи» в Goals tab + `/api/idea`
  + `/api/idea/pool`. Seed: `raw_idea` node, `topic='idea_pool'`,
  phase-stamped.
- ✅ **On-demand cultivation** — «Развей» button → `hybrid_think`.
  Surface — staged as workspace draft (Phase 3d). Seed `cultivated_into`
  edge + `cultivation_draft_id` linkage.
- ✅ **Autonomous picker** — tick-loop hook (curiosity-gated, 10 min
  cooldown) picks oldest pending pool seed, cultivates via
  `cultivate_idea(seed_id=…)`. The «inversion» — substrate работает
  through the backlog itself. `_pick_pool_seed()` FIFO over pending
  seeds.

---

## Foundational / long-term (paradigm work)

### Char-level + co-occurrence SVD encoder (~500 LOC)
Replace sentence-transformer с pure-wave online encoding. Chars → phase
deltas, running co-occurrence + SVD каждые N words. Cold-start poor
(substrate learns via use). Approach: keep ST as fallback, add char-level
parallel, A/B accuracy over use.

### Full subtractive inversion (chem + posteriors)
Currently cortical_resonator subtractive; chem + posteriors additive.
Full inversion: chem default 1.0, posteriors → inhibition pattern,
Langevin gradient flipped, «attractor» = «what didn't suppress».
Months of work — defer до cortical POC validates 7+ days real use.

### N>3 body phases expansion
body[3] (breath/hr/typing) → 5-10. Real Polar adds: RSA peak / micro-rest
/ sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

### ~~Anchor α=1 deprecation~~ — REFUTED 2026-05-15
**Tested. Load-bearing.** Dropped default к α=0 (3 tests fail, state
saturates к clamps); к α=0.5 (2 tests fail, equilibria shift). Stability
requires α > spectral radius of `w`; biology_init couplings put that
radius just below 1, so α=1 is the safe-side calibrated value — class
(b), not (c). Empirical finding documented in `core/energy.py`
docstring. Don't re-attempt without re-deriving coupling spectrum first.

---

## Pending / open issues

Hardware/data-dependent (need real use):
- **Posterior real-data calibration** — 1-2 weeks daily use needed
- **HRV breath_phase noisy при real Polar** — alternative peak detection
- **Long-run drift validation** — 30-60min automated с metrics
- **Cortical activation calibration** — sometimes 0/64 active after heavy chat

Modest scope (not core paradigm):
- **typing_rate phase** — body[2] не extracted от keystroke timestamps (couple с UI work)
- **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- **Path A E2E integration** — direct injection tested, не chain

---

## Decisions (still relevant)

| Item | Decision | Re-trigger |
| --- | --- | --- |
| EN i18n | Defer до B2C — single-user RU production | Second EN user materializes |
| Subtractive default | On для cortical_resonator | Long-run coherence ломается |
| /no_think | On для Qwen3 | Switch к non-thinking model |
| sentence-transformer | Keep — RAG works first chat | Char-level encoder lands |

---

## Next session bootstrap

1. `cd baddle-v2 && python -m pytest --timeout=120 --timeout-method=thread -q` → 1188 passing ~60s
2. `python baddle-v2/run.py --port 5001` — LM Studio Qwen3-8B локально
3. Read latest session memory (MEMORY.md recent-state + radar/audit entries)
4. **Open:** push origin/todo-24 (49 behind) · `git rm -r v1/...` endgame · V1-port #1 DECIDE
5. Open `localhost:5001`. Substrate avatar + chat + Goals tab + new Metrics-tab sectioning
6. Pick from **Post-merger consolidation** (Igor's notes) or candidates F / G / H / J

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
