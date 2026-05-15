# Roadmap

> **Status (end of 2026-05-15):** Post-merger work continuing.
> **1224/1224 tests passing.** todo-24, 64 commits ahead of main.
>
> Substrate = pure wave organism per `docs/wave-paradigm.md` +
> `docs/resonance-model.md`. Companion paradigm (8/8, 2026-05-13) + V3
> merger COMPLETE 2026-05-14 (Phase 3a-3g) + WaveBridge timewave-source.
> Detail of completed work → memory entries (radar axes, constants
> audit, V3 phase3a-g, companion paradigm).
>
> **Next:** push origin/todo-24 · `git rm -r v1/...` endgame · V1-port
> #1 transfer/analogies (DECIDE) · candidates F/G/H.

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
- **Full UI redo, V1-style layout** — ✅ first passes landed 2026-05-15:
  Metrics-tab sectioning, Wave-tab sectioning, Assistant front page =
  emission feed. Remaining: Goals tab redo if needed, mobile
  responsiveness, salience-based ranking iterations.
- **Metrics tree** — falls out of § Unifying principle (the tree IS the
  projection structure made visible).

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

**✅ Landed 2026-05-15** — `Runtime.emissions` + `/api/emissions` +
`#emissions-panel`. Salience gating by sync_regime (FLOW 0.05 floor →
PROTECT 0.25). Detail в memory + commit history.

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

9 grey-area items. **3 top-tier ported 2026-05-15** (#9 substrate→LLM
modulation · #2 score_action_candidates · #4 wave_proxy Roles 4&5 —
see git log). Only **#1** active; #3 + #5-#8 deferred/note.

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

None of #1 / #3 / #5-#8 block the `v1/` deletion or the move-to-root.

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

1. `cd baddle-v2 && python -m pytest --timeout=120 --timeout-method=thread -q` → 1224 passing ~65s
2. `python baddle-v2/run.py --port 5001` — LM Studio Qwen3-8B локально
3. Read MEMORY.md recent-state pointer
4. **Open:** push origin/todo-24 (64 behind) · `git rm -r v1/...` endgame · V1-port #1 DECIDE
5. Open `localhost:5001`. Assistant emission feed · Metrics-tab sectioning · Wave-tab sectioning
6. Pick from **Post-merger consolidation** (Igor's notes) or candidates F / G / H

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
