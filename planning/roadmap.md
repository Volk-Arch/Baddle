# Roadmap

> ## 📖 Read first (before touching anything)
>
> 1. **[docs/paradigm.md](../docs/paradigm.md)** — 3 principles:
>    prime directive (sync_error) · unifying principle (substrate as
>    single source) · emission (4th verb). Reference для **что мы
>    измеряем + что есть substrate + как он говорит**.
> 2. **[docs/substrate-surface-map.md](../docs/substrate-surface-map.md)**
>    — inventory observable channels: 16 state_snapshot domains · 9
>    emission kinds · 9 SSE events · UI surfaces · REST endpoints.
>    Используется для verification что всё работает после refactor.
> 3. **[docs/architecture-rules.md](../docs/architecture-rules.md)** —
>    10 «как делать» rules (anti-bloat, no procedural orchestration,
>    substrate primitives instead of stored constants etc.).
> 4. **[docs/wave-paradigm.md](../docs/wave-paradigm.md)** +
>    **[docs/resonance-model.md](../docs/resonance-model.md)** —
>    wave-organism paradigm detail.
>
> Read these первыми — потом roadmap внизу = pure action list над
> stable conceptual foundation.

---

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

# Post-merger consolidation — checklist

V3 merger done. Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

**Cleanup / consolidation**
- [ ] **Move V2 → repo root** — `baddle-v2/` becomes the project;
      `git rm -r v1/...` then relocate. `docs/` stays.
- [x] **V1 port audit** (2026-05-14) — 9 grey-area items в § V1 port
      audit ниже; 3 top-tier ported 2026-05-15 (#9 / #2 / #4); #1
      active (DECIDE). `v1/` runtime-safe to delete.
- [x] **Logic audit** (2026-05-15, `caa4548`) — 7 findings в
      `logic audit 2026-05-15`. Litmus passes на surface
      level; **Runtime = implicit god-object** (3332 LOC, 70+ methods,
      sequencer для cross-subsystem coordination). Recommended
      sequence D→F→G→E→A→B would drop Runtime к ~2400 LOC. Quick
      wins not applied — explicit decision needed per item.

**UI** (per § Unifying principle + § Emission)
- [x] **Metrics-tab redo** (2026-05-15) — 8 sections, chip-trim 10→4,
      dead flavor removed, 2 cones disambiguated.
- [x] **Wave-tab redo** (2026-05-15) — 4 sections (Резонатор / Связи /
      Память / Вход).
- [x] **Assistant front page = emission feed** (2026-05-15) — between
      avatar и input; last-seen cursor; salience gating.
- [x] **Assistant tab — chat-thread redesign** (2026-05-15) — chat-
      messenger paradigm replaces panel-stack. Original 3 chunks + 4
      follow-on items:
      - A bubble thread (`5cc57d9`) · B live substrate strip (`b141aec`)
        · C cleanup orphans (`504c030`)
      - **Follow-on:** 5-point polish — header de-dup / settings
        consolidation / livelier avatar / bubble compaction (`551c93b`)
      - **Follow-on:** recall log panel («Узнавания substrate») as
        third surface — past text re-surfaces при phase-match (`c9a7f19`)
      - **Paradigm fixes:** wave-layer persistence (`ef3f967`) + wave
        UI discretization (strip-meta gains coherence ticker +
        wave_recall) (`d00d0ef`)
      Net: ~-290 LOC. Three parallel surfaces теперь: chat-thread
      (discrete artifacts) · strip-meta + avatar (continuous wave) ·
      recall-panel (recognition log). Backend: `/api/chat-history`
      includes `wave_response`; wave-only mode persists symmetric с
      LLM-mode. Detail в commit messages.
- [x] **Wave-layer persistence violation fix** (2026-05-15, `ef3f967`).
      `cortical_resonator.from_dict` + `wave_observer.from_dict` re-init
      operating-state fields (phases/activation/_coh_history/etc.) so
      substrate re-settles в landscape после load. Structural / learned
      preserved. 4 roundtrip tests updated к new contract.
- [x] **Wave UI discretization fix** (2026-05-15, `d00d0ef`). Strip-meta
      gains continuous wave channel per option 3: live cortical coherence
      tag in idle («◊ слушаю · когерентно 0.85»), wave_event recall
      path («◊ резонанс: «text»»). Chat-thread остаётся discrete
      artifact surface; continuous wave + avatar = parallel channel.
- [ ] **Goals tab redo** — current functional; revisit if needs surface.
- [ ] **Metrics tree** — falls out of § Unifying principle.

**Concept clarity (→ docs/)**
- [ ] **Role map** — pipeline doc: Human → Wave → LLM → Wave → Human +
      Wave stores memory + computes metrics. One doc, components explicit.
- [ ] **Autonomy framing doc** — baddle is autonomous; metrics shown
      are ITS state, не user's. User's *push* = vector (direction +
      rhythm — when / how often / в каких бёрстах). Composes с
      timewave-source. Sharpens companion paradigm.
- [ ] **Positioning — protocol vs app** — Vision: Baddle = protocol
      между человеком и any LLM. Near-term: prove value app-form first;
      protocol = different product surface (must be invisibly-good).
      Local LLM = feature не compromise (forces substrate to carry value).

**Testing**
- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

---

# V1 port audit — findings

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

## Detail on #1 (the active DECIDE)

V1 `transfer/analogies.py` + `transfer/refine.py`: on sync deficit
probes user с analogy question, scores answer's resonance (embedding
cos-sim vs target-state seed), AND blends chem toward target.
`refine.py` reformulates rejected responses through user's known
patterns. `/analogy/answer` endpoint + 16-question library (V1 W16.2 /
W16.5).

**Paradigm caveat:** «blend chem toward target» writes к *user-side*
resonator → incompatible с V2 single-resonator companion paradigm. But
probe-question + resonance-scoring + response-refinement *pattern* is
paradigm-neutral.

**Action:** keep-or-drop. If kept, port only the neutral probe/score/
refine, drop the chem-blend.

- [x] **#9 substrate→LLM modulation** (2026-05-15) — `substrate_llm_params(q_factor)`
- [x] **#2 score_action_candidates** (2026-05-15) — per-variant RL readout
- [x] **#4 wave_proxy Roles 4 & 5** (2026-05-15) — chronological + time-anchored
- [ ] **#1 transfer/analogies + refine** — DECIDE (paradigm caveat ниже)
- [-] **#3 LoopCalibration** — deferred-with-V4 loop engine
- [-] **#5 simulate_text / generator.rollout** — DECIDE if playground wanted (likely cut)
- [-] **#6 event_compressor.py** — revisit с candidate H (long-term HRV history)
- [-] **#7 force_synthesize_top + solved_archive** — confirm subsumed by Cognitive Engine `_finalize`
- [-] **#8 patterns/suggestions/recurring** — V2 covers shape; weekday×category detector unported, couples с metrics-tree

---

# Candidates
Ordered by effort. Independent — pick любой. `[ ]` open · `[-]` blocked.

## Active Candidates
- [-] **F. Real Polar BLE** (~3-4ч, blocked: hardware) — Web Bluetooth
      page, RR intervals → `POST /api/sensor/hrv`, body[1] hr_phase
      real-time. Requires Polar device + permissions UX.
- [ ] **G. Video / webcam input** (~6-8ч) — `getUserMedia({video})` →
      cortical slot [19, 24) (reserved). Lightweight features
      (brightness, motion, hue, edge density) → 5-d phases. Webcam tile
      в Assistant tab (~120px corner).
- [ ] **H. Daily summary / week trends** (~4-5ч · embodied diary) —
      substrate's chem/posterior trajectory over days; daily chip
      (balance avg), week sparklines, search by state.
      Files: `api/runtime.py state_history buffer` + `/api/metrics/daily`
      + Metrics-tab panel. Foundation для surfacing biological antenna.
- [ ] **I. Time-keyed retrieval surface** (~3-4ч remaining).
      Foundation done (`b4bcb8d` WaveBridge `query_timewaves` +
      `Runtime.resonant_at_time`). Remaining features:
      - Rhythmic déjà vu — spontaneous trigger в `process/spontaneous.py`
      - Rhythm-aware briefing — pull «обычно в этот час» (composes с H)
      - Temporal pattern surface — «в это время суток ты читаешь физику»
      - UI — surface `/api/resonant/time` somewhere (composes с UI redo)

## Foundational / long-term (paradigm work)
- [ ] **Char-level + co-occurrence SVD encoder** (~500 LOC) — replace
      sentence-transformer с pure-wave online encoding. Chars → phase
      deltas, running co-occurrence + SVD каждые N words. Cold-start
      poor (substrate learns via use). Approach: keep ST fallback +
      char-level parallel, A/B accuracy over time.
- [-] **Full subtractive inversion (chem + posteriors)** — months
      work, defer до cortical POC validates 7+ days real use. Currently
      cortical_resonator subtractive; chem + posteriors additive. Full
      inversion: chem default 1.0, posteriors → inhibition pattern,
      Langevin gradient flipped, «attractor» = «what didn't suppress».
- [-] **N>3 body phases expansion** — blocked: hardware. body[3]
      (breath/hr/typing) → 5-10. Real Polar adds RSA peak / micro-rest /
      sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

## Hardware / data-dependent (need real use):
- [-] **Posterior real-data calibration** — 1-2 weeks daily use needed
- [-] **HRV breath_phase noisy при real Polar** — alternative peak detection
- [-] **Long-run drift validation** — 30-60min automated с metrics
- [-] **Cortical activation calibration** — sometimes 0/64 active after heavy chat

## Modest scope (not core paradigm):
- [ ] **typing_rate phase** — body[2] не extracted от keystroke timestamps (couple с UI work)
- [ ] **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- [ ] **Path A E2E integration** — direct injection tested, не chain

## Decisions (still relevant)

| Item | Decision | Re-trigger |
| --- | --- | --- |
| EN i18n | Defer до B2C — single-user RU production | Second EN user materializes |
| Subtractive default | On для cortical_resonator | Long-run coherence ломается |
| /no_think | On для Qwen3 | Switch к non-thinking model |
| sentence-transformer | Keep — RAG works first chat | Char-level encoder lands |

# Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
