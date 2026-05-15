# Roadmap

> **Status (end of 2026-05-15):** Post-merger work continuing. **1150/1150
> tests passing.** todo-24, 28 commits ahead of main.
>
> 2026-05-15 session: § Personality radar **DONE — all 6 axes shipped**
> (Wave 1 · 2 · F · B); V1 port audit #9 added (precision → LLM temp/top_p
> — verified gap, PORT).
>
> 2026-05-14: **V3 merger COMPLETE** — Phase 3a-3g done, V2's wave substrate
> carries V1's full task-solving surface (composed, not rewritten). + post-
> merger WaveBridge timewave-source. Substrate = pure wave organism per
> `docs/wave-paradigm.md` + `docs/resonance-model.md`. Companion paradigm
> (8/8 spec items, 2026-05-13) + V3 task-domain surface. Phase detail →
> memory `project_v3_phase3*` + `project_v2_companion_*`.
>
> **Next: Wave B (last radar axis), then post-merger consolidation.**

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
- **V1 port audit.** ✅ DONE 2026-05-14 — full `v1/src/` scan (114 files,
  cross-referenced with provenance comments + the «What NOT to port»
  list). Verdict: merger disciplined, V1 runtime-safe to delete (zero
  imports/path-refs from `baddle-v2/`), but **8 grey-area items** fell
  between «ported» and «explicitly dropped» — see § **V1 port audit
  findings** below. Decisions pending; do before move-to-root.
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
  - 🟡 Wave tab redo (not yet started) — 2 cones could fully merge later;
    memory timeline/constellation pair could share section. Lower
    priority — Wave tab is already focused.
  - 🟡 Assistant/Goals tabs — no current changes. Consider if «emission
    feed» (§ Emission) lands as front page of Assistant.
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

---

## Personality radar — substrate as mirror (2026-05-15)

Manifestation of § Unifying principle + § Emission as a UI feature. **6
bipolar axes, Bayesian-grounded**, substrate showing the user themselves
as continuum-positions (not labels). V1 had the idea as personality scales
(introversion ↔ extraversion); V2 generalises through precision_map's
Friston-frame + 2 direct projections от existing primitives. Polar labels
are personality-style; clinical/diagnostic terms forbidden in UI per
precision_map docstring («direction shift, not diagnosis») and
`feedback_adhd_modeling`.

The 6 axes (decided + shipped this session):

| # | Pole 1 ↔ Pole 2 | Source | Status |
|---|---|---|---|
| **A** | Концептуалист ↔ Сенсорик | `balance_scales.truth_source` (priors / sensory likelihood) | ✅ Wave 1 `57192c8` |
| **B** | Поглощённость задачей ↔ Свободный поиск | `dmn_tpn_scale(origin_window)` — DMN↔TPN bias from rolling origin samples | ✅ Wave B `bced251` |
| **C** | Активность ↔ Покой | `engagement_scale(posteriors)` — Σ posterior confidence | ✅ Wave 2 `6aeb9b0` |
| **D** | Своя ось ↔ Внешняя | `balance_scales.agency` (4F fight↔fawn) | ✅ Wave 2 (free) |
| **E** | Фокус ↔ Многомерность | `focus_scale(q_factor)` — Q узкий конус | ✅ Wave 2 `6aeb9b0` |
| **F** | Стабильный темп ↔ Спайки | `tempo_scale(frequency_proximities)` — HRV long/short_wave | ✅ Wave F `b5feb20` |

**Wave B implementation note.** Per `feedback_adhd_modeling` — СДВГ-
spectrum = DMN→TPN transition difficulty, NOT switch frequency. The
substrate metric is the autonomous-vs-user_input ratio over a rolling
window (deque maxlen=300, ≈60 s @ 5 Hz), sampled at end of each tick;
other origins (decay / hrv / sensor) are ignored. Falls back к placeholder
when fewer than 60 task-or-autonomic ticks have been recorded.

**Trait vs state split — deferred follow-up.** The 6 axes are currently
mixed по time-scale: C/E lean *trait* (read posteriors → slow), A/D lean
*state* (instantaneous chem → volatile), F/B sit on rolling windows
(~minute). User sees one position without knowing «это я сейчас или я
в принципе». Honest Bayesian split: each axis = pair `(trait_position,
state_position)` — trait from posterior means (the priors layer),
state from momentary StateVector (the likelihood layer). UI render
trait as line/background + state as dot orbiting it. NOT active —
flag for a future wave (couples with broader audit because trait
projections may surface more (c) coefficients).

**§ Constants audit — radar path DONE** (`c70ffa2`). 6 magic literals in
`precision_map.py` extracted к named module constants. `RADAR_BALANCED_
THRESHOLD` unified between `precision_scales` и `projections._scale_dict`
(was duplicated). All classified (c) at site. **Behaviour identity** —
1150/1150 tests still pass.

**§ Constants audit — codebase DONE** (2026-05-15). **~40 modules
surveyed** across `core/` (14) + `process/` (20) + `memory/` (2) +
`adapters/` (8) + `api/` (2) — **all follow «expose-as-kwarg» OR
«module-level-named-const» pattern**. `precision_map.py` was the
localized exception (refactored above). No further extraction required.
The Wave-2/F/B projections (`engagement_scale`, `focus_scale`,
`tempo_scale`, `dmn_tpn_scale`) introduced ZERO new magic. Detail в
memory `project_constants_audit_20260515.md`. Remaining: a calibration
pass (c → b) when real-user-data materialises — «when sample set
appears» work, not blocking. The discipline confirms paradigm-fit at
the level of code hygiene (per `feedback_v1_port_litmus`).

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

### 2. `memory/graph_logic.py:score_action_candidates` — per-action-variant RL readout
**Confidence: MEDIUM (VERIFIED) · Action: PORT — highest priority**
- **What:** given an `action_kind` + variants (e.g. `sync_seeking` tones
  caring / ambient / curious / …), scans closed action→outcome pairs and
  returns `{variant: mean −delta_sync_error}` — *which response variant
  has historically reduced sync_error*, with an optional time-of-day
  filter.
- **Verdict:** MISSED? — **verified by direct grep.** The *storage*
  landed (`memory/graph.py close_action` writes `delta_sync_error`;
  `core/action_log.py` records `outcome_rpe`) but there is **no
  variant-quality readout**. `action_log` has transitions / `most_likely_
  next` (Markov bigrams = *sequence*), not variant-quality. The merger
  plan's Phase 3a explicitly framed action memory as «load-bearing for
  the RL signal… per-action RPE» — storage without readout = the RL loop
  is half-wired.
- **Action:** port the readout. Clearest gap, plan-intended, small.

### 3. `capacity/loop_engine.py:LoopCalibration` — auto-calibrated loop weights
**Confidence: MEDIUM-LOW · Action: DEFER — rides with the V4 loop engine**
- **What:** Welford running stats per loop over `activation × Δsync_error`;
  after a CLT minimum (30 obs) loops that systematically reduced
  sync_error get a weight boost, ones that increased it get suppressed.
  Plus `attribute_action_outcome` for explicit accept/reject credit.
  Identity behaviour until 30 observations.
- **Verdict:** MISSED? — V2 has the `dominant_loop` *label* projection
  but no calibration/feedback mechanism. Matches `feedback_auto_
  calibration_pattern` (auto-calibratable → live from tick 0).
- **Caveat:** tied to the full 5-loop engine, which the plan deliberately
  deferred to «V4». Calibration arguably rides with it.
- **Action:** note as deferred-with-V4 so it isn't forgotten if the loop
  engine ever lands.

### 4. `wave_engine/proxy.py` Roles 4 & 5 — chronological + time-anchored chat recall
**Confidence: MEDIUM-LOW · Action: QUICK CHECK then cheap wire**
- **What:** wave first-responder. Role 4 = time-anchored patterns
  («обычно по утрам» — circadian-phase filter); Role 5 = chronological
  recall («как я был вчера» — `reconstruct_phases_for_time` drives the
  resonator to a past time-attractor, then wall-clock-filters). V2's
  `process/wave_proxy.py` ports `proxy.py` lines **1–200 only** (intent-
  gate + Role 1 recall) — Roles 4 & 5 (lines 196–605) unported.
- **Verdict:** MISSED? (partial) — the substrate-side retrieval-by-time
  primitive *did* land post-merger (`b4bcb8d` timewave-source +
  `phase_proximity` + `resonant_at_time`). The user-facing **chat
  handlers** («вчера»-style queries → reconstructed card) may not be
  wired into `/api/chat`.
- **Action:** check whether `/api/chat` routes relative-day queries; if
  not, cheap to wire on top of the timewave-source.

### 5. `wave_engine/session.py:simulate_text` / `generator.py:rollout` — what-if rollout
**Confidence: LOW · Action: DECIDE — likely a deliberate cut**
- **What:** snapshot → run a hypothetical input forward → capture the
  coherence trajectory → restore (no mutation). Powered a «wave thoughts
  playground» (`POST /wave/rollout`) — «what if I say X?» preview.
- **Verdict:** MISSED? — no V2 equivalent. But a playground/debug
  feature, not core.
- **Action:** decide if the playground is wanted; otherwise note dropped.

### 6. `sensors/event_compressor.py` — HRV event-based compression
**Confidence: LOW · Action: REVISIT with daily-summary (candidate H)**
- **What:** logs only state-changing HRV events (zone transitions,
  anomaly spikes, autonomic strain, baseline shifts) instead of raw RR —
  100–1000× log reduction.
- **Verdict:** MISSED? — V2 `sensors/pipeline.py` exists, no event-
  compression equivalent. Efficiency/observability, not a substrate
  capability. The V1 docstring itself says a rolling buffer is
  «достаточно».
- **Action:** low priority — likely fine. Revisit if long-term HRV
  history matters (couples with candidate H — daily summary / week
  trends).

### 7. `memory/graph_logic.py:force_synthesize_top` + `memory/solved_archive.py`
**Confidence: LOW · Action: CONFIRM subsumed, else note dropped**
- **What:** `force_synthesize_top` — forced LLM synthesis of the top-N
  verified nodes (V1 DMN-converge + graph-tab autorun). `solved_archive`
  — snapshots the full content-graph + state trace when a goal resolves,
  for replay.
- **Verdict:** MISSED? — but `force_synthesize_top` is tied to the
  dropped `cognitive_loop`/`nand` autorun, and `solved_archive` to the
  dropped goal-FSM. The Cognitive Engine's `_finalize` arguably subsumes
  «synthesize the answer».
- **Action:** confirm `_finalize` covers the synthesis need; if so, note
  these dropped-with-their-host-subsystems.

### 8. `process/patterns.py` + `process/suggestions.py` + `storage/recurring.py` / `plans.py` — weekday-pattern detection + recurring habits
**Confidence: LOW · Action: couples with metrics-tree / daily-summary**
- **What:** `patterns.py` detects weekday×category anti-patterns («3
  Thursdays skipped breakfast»); `suggestions.py` turns 6 trigger
  sources into draft suggestion cards; `recurring.py` / `plans.py` track
  recurring goals + habit adherence.
- **Verdict:** MISSED? (partial) — V2 *has* observation→suggestion drafts
  (`memory/workspace.py` + Phase 3d), `process/briefings.py`,
  `process/goals.py` — covers the *shape*. The specific weekday-pattern
  *detector* has no V2 home.
- **Action:** low priority — the workspace-draft + briefing infra covers
  the shape; the weekday-pattern detector is plausibly an intentional
  task-domain reduction. Couples with the metrics-tree / candidate-H
  work.

### 9. `substrate/horizon.py:to_llm_params` — precision → LLM temperature/top_p modulation
**Confidence: HIGH (VERIFIED) · Action: PORT**
- **What:** V1 `Horizon.to_llm_params()` derives `{temperature, top_k, top_p,
  novelty_threshold}` from `effective_precision` (the cone metric). Formula:
  `T = clamp(1.0 − precision, 0.1, 1.5)` — high precision (narrow cone) → low
  T (sharp choice); low precision (wide cone) → high T (exploratory). Wired
  in `process/nand.py:450`. Parallel paths: `effective_temperature()` from
  NE/aperture (`T₀·(1 − κ·aperture)` — stress → sharper); DMN-specific
  `T = baseline − dopamine` in `process/cognitive_loop.py` for pair-selection
  softmax.
- **Verdict:** MISSED — **verified by direct grep.** V2 has `precision_map.py`
  (Phase 3c) — the concept landed — but `llm_gateway.py:438` passes static
  `self.config.temperature` straight through. No call-site modulates
  temperature by precision/q_factor/aperture/sync_regime. (A3 substrate-
  derived budget modulates `max_tokens`, not temperature.) Same shape as #2 —
  concept ported in V3, readout/wire didn't.
- **Action:** port the wire. Minimal: `substrate_llm_params(state_snapshot) ->
  dict` in `process/` returning `{temperature, top_p}` from `precision`;
  `LLMConfig.substrate_modulation: bool = True` opt-in; `LLMGateway._call_api`
  overrides config-defaults when enabled. Composes with § Unifying principle
  («temperature = projection of substrate state», fourth proof of the
  projection registry idea).

**Recommended order:** #2 + #9 (port — clearest, plan-intended, both readout-
over-storage gaps) → #1 (decide) → #4 (quick check) → #3 / #5–8 (note/defer).
None block the `v1/` deletion or the move-to-root — but settle #1 + #2 + #9
first.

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

### J. Idea cultivation — a feed baddle develops itself (Igor, 2026-05-14)
A dedicated «new idea» input — the user drops a raw idea, baddle
**develops** it autonomously (elaborates, explores, deepens) rather than
just filing it. Sparked by the «incoming ideas» Habr post — but inverted:
not an inbox the user sorts, an inbox baddle *works*.

Composes on machinery that already exists — `process/cognitive_engine.py`
`hybrid_think` («пока не сойдётся»), `process/scout.py` (adjacent
thoughts), `process/pump.py` (iterative elaboration),
`process/thought_tools.py` (rephrase / elaborate / smartdc),
`memory/workspace.py` (draft staging). Not new substrate — an entry point
+ wiring.

- **Entry point** — UI input + `/api/idea` → seed a graph node, tagged
  into an «idea pool».
- **Cultivation** — the autonomous loop (curiosity / DMN / REM) picks
  from the pool during idle ticks and works it through pump / scout /
  hybrid_think. The genuinely autonomous reading of note #7 — baddle has
  a creative life of its own that the user feeds.
- **Surface** — the developed result lands as a workspace draft for
  review (Phase 3d Drafts panel — already there).
- **MVP vs full** — MVP: explicit «develop this» button → `hybrid_think`
  on demand. Full: baddle picks ideas up on its own, paced by curiosity.

Files: UI input + `/api/idea` endpoint + an idea-pool node tag +
curiosity/REM hook in the tick loop.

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

### Anchor α=1 deprecation
`E(S) = -½uwu - bu + ½α‖u‖²` с α=1 — pragmatic. Может быть лишним если
body phases properly Kuramoto-bounded + chem/aux clamped.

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

1. `cd baddle-v2 && python -m pytest --timeout=120 --timeout-method=thread -q` → 1150 passing ~55s
2. `python baddle-v2/run.py --port 5001` — LM Studio Qwen3-8B локально
3. Read latest session memory (`project_v3_phase3*` + MEMORY.md recent-state)
4. **Endgame still open:** `git rm -r v1/...` + push origin/todo-24 (12 behind)
5. Open `localhost:5001`. Substrate avatar + chat + Goals tab (briefing/tools/capacity)
6. Pick from **Post-merger consolidation** (Igor's notes) or F / G / H / I

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
