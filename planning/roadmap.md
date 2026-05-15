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

## Post-merger consolidation — checklist (2026-05-14)

V3 merger done. Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

**Cleanup / consolidation**
- [ ] **Move V2 → repo root** — `baddle-v2/` becomes the project;
      `git rm -r v1/...` then relocate. `docs/` stays.
- [x] **V1 port audit** (2026-05-14) — 9 grey-area items в § V1 port
      audit ниже; 3 top-tier ported 2026-05-15 (#9 / #2 / #4); #1
      active (DECIDE). `v1/` runtime-safe to delete.
- [ ] **Logic audit** — read V2 surface, где merger over-complicated,
      где primitive does simpler. `feedback_v2_anti_bloat` retrospective.

**UI** (per § Unifying principle + § Emission)
- [x] **Metrics-tab redo** (2026-05-15) — 8 sections, chip-trim 10→4,
      dead flavor removed, 2 cones disambiguated.
- [x] **Wave-tab redo** (2026-05-15) — 4 sections (Резонатор / Связи /
      Память / Вход).
- [x] **Assistant front page = emission feed** (2026-05-15) — between
      avatar и input; last-seen cursor; salience gating.
- [x] **Assistant tab — chat-thread redesign** (2026-05-15) — three
      chunks shipped: A bubble thread (`5cc57d9`) · B live substrate
      strip (`b141aec`) · C cleanup orphans (`504c030`). Chat-messenger
      paradigm: long convergence answers wrap naturally в bubbles;
      antenna/spontaneous/scout emissions interspersed in timeline by
      ts; continuous «о чём думает» = strip-meta line, regime-honest
      fall-back. Net: -290 LOC, 1224/1224 passing. Backend: /api/chat-
      history includes wave_response; wave-only mode persists symmetric
      с LLM-mode. Full spec ↓.
- [ ] **Wave-layer persistence violation fix** (~30min, found
      2026-05-15). `cortical_resonator.phases` + `activation` +
      `wave_observer._coh_history` persist через session boundary,
      violating «State не persisted» paradigm rule. Fix: from_dict
      reset операционные fields, keep structural weights/baselines.
      Detail в memory `project_wave_persistence_violation_20260515`.
- [ ] **Wave UI discretization fix** (~1-2ч, found 2026-05-15). Chunk A
      chat-thread squeezed wave-mode replies into LLM-mode plain
      bubbles. Wave's continuous resonance trajectory rendering
      (wave-chain-list) orphaned. Verify strip-meta currently surfaces
      continuous state; if не — extend к live coherence + recent
      resonance fragments. Detail в memory
      `project_wave_discretized_ui_20260515`. Three fix options;
      option 3 («separate continuous + discrete channels») simplest.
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

## Assistant chat-thread redesign — paradigm-aligned UI (next)

The current Assistant tab feed («Substrate говорит») was the
consolidation of 3 panels (response + emissions + thinking events).
Right move — но fed mixes continuous и discrete poorly. Igor's
diagnosis 2026-05-15:

> «Куда будут выводиться огромные результаты исследований? Тоже в это
> маленькое окошко?» (truncated chat-row не подходит для long converged
> answers)
> «"О чём думает substrate" не должно быть отдельной строкой которая
> постоянно обновляется?» (continuous state ≠ discrete event log row)

### Architectural rationale

Substrate emits two kinds of signal:
- **Continuous state** — sync_regime / named_state / chem balance /
  dominant_loop / live resonance. Updates per tick. Smooth. **NOT
  events**.
- **Discrete emissions** — chat reply (kind=chat), antenna observation,
  spontaneous recall, scout/pump/REM thought, workspace draft. Each
  has ts, lives as a graph node OR a recent_events entry.

User-facing conversation is a *thread* of turns с emissions
**interspersed by ts**: antenna at 12:34 belongs между chat msg at
12:30 и chat msg at 12:35.

### V1 reference

V1 had `assist-messages` bubble container с `assist-msg assist-user` /
`assist-msg assist-assistant` (chat-messenger layout). 28+ card types
(brief / dialectic / briefing / observation_suggestion / ideas_list /
…) rendered as specialised bubbles в the same flow. Server-side
persistence (`/assist/chat/append` + `/history`).

### Target layout

```
┌─────────────────────────────────────────┐
│ [avatar(mini)] · FLOW · gain-high       │  ← continuous strip
│ ◊ слушаю · в резонансе: «…»             │     (live, updates per tick)
├─────────────────────────────────────────┤
│ 🧍 ты:        Что ты думаешь о связи... │
│ ◊ baddle:     Я заметил что posterior.. │  ← chat thread (scrollable)
│ ◊ baddle:     (длинный converged ответ) │     bubbles by role
│ 👁 antenna:   Третий вечер подряд...    │     emissions interspersed
│ 🧍 ты:        А если по другому?        │     by ts
│ ✨ spontaneous: Вспомнилось «...»       │
│ ◊ baddle:     ...                        │
├─────────────────────────────────────────┤
│ [chat input...........] [Send]          │  ← sticky bottom
│ [chip] [chip] [chip] [chip]             │
└─────────────────────────────────────────┘
[▸ События substrate] (collapsed)
```

### Key design rules

1. **Chat-thread bubbles, не compact rows** — bubble = standard chat
   widget. Long convergence результат естественно fit'ит как assistant
   bubble (как в ChatGPT). User scroll'ит timeline.
2. **«О чём думает substrate» = live status line** в header. NOT a row
   в feed. Continuous-state surface, updates per tick. Shows
   sync_regime + named_state + dominant_loop OR recent resonance
   fragment OR «◊ собираюсь сходиться» when convergence в процессе.
3. **Emissions interspersed в thread по ts** — antenna / spontaneous /
   draft / scout / pump etc. появляются как neutral-center bubbles
   между user и baddle turns. Timestamp-honest: emission в 12:34
   стоит между msg-в-12:30 и msg-в-12:35.
4. **Avatar shrinks к mini-icon** в header (continuous indicator), не
   доминирует.
5. **Input sticky at bottom**, chip-tools под input (already done в
   prior chunk — keep).
6. **События substrate (metabolic)** остаются в `<details>` collapsed
   — диагностика, не conversation.

### Chunked plan

- [ ] **A. Chat-thread layout** (~2-3ч)
  - Replace `#emissions-panel` ul-rendering с bubble-thread container.
    `.thread-bubble` styles per role (user / baddle / emission).
  - Load history from `/api/chat-history` (existing). Reverse chronology
    (oldest top, newest bottom).
  - Splice emissions (chat/antenna/spontaneous/scout/etc) by ts into
    same scroll container.
  - Auto-scroll к bottom on new arrival; preserve scroll position when
    user scrolled up.
  - Long bubbles wrap naturally; max-width ~75%, hidden overflow none.
  - Drop the old «🌀 substrate сошёлся» meta — instead set a small
    badge on the assistant bubble itself.

- [ ] **B. Live status strip** (~1-1.5ч)
  - Replace big `#substrate-avatar-panel` block с compact header strip:
    avatar mini (40px) + sync_regime badge + named_state + named_state
    emoji + tiny meta line.
  - Tiny meta line shows: «◊ слушаю» (idle) / «◊ сходится...»
    (convergence в процессе, derived от cognition_load + recent
    think_iteration SSE) / «◊ в резонансе: «...»» (когда wave_proxy
    fired recently — extract last `recall` event text).
  - Updates на каждом `state` SSE / poll cycle.

- [ ] **C. Cleanup** (~30мин)
  - Remove old `substrate-avatar-panel` section entirely (mini lives в
    new header).
  - Remove `loadLastResponse` JS (history now drives the thread).
  - Remove dead `response-text` / `response-meta` / `response-actions`
    refs in JS (those were already orphaned после 1-точка-выхода
    commit но stubs остались — clean them).
  - Drop `EMISSION_KIND_META.chat` distinct prominence styling — chat
    bubbles in the thread already get role-based rendering.

### What this earns

- **Big results fit**: bubble = standard, long text wraps without
  feeling cramped.
- **«О чём думает» continuous**: live status line obvious, не competing
  с emissions as a row.
- **Conversation mental model**: matches how users think about chatting
  с substrate.
- **Emissions in context**: substrate's outside-view observations land
  in the timeline they happened, not in a parallel digest.
- **1 точка входа + 1 точка выхода preserved**: input field stays
  single; thread IS the single output surface.

### What NOT to do

- Не превращать обратно в 3+ panels.
- Не вырезать emissions из thread — substrate's outside-view voice is
  load-bearing.
- Не делать fake «typing» indicator — substrate не печатает, у него
  есть convergence state (`is_converged()` / `cognition_load`).
- Не мигрировать chat persistence на client-side localStorage —
  `/api/chat-history` (server, graph-backed) уже работает.

---

## Emission — the substrate's outward voice (2026-05-14)

**Status: ✅ shipped 2026-05-15** — `Runtime.emissions` + `/api/emissions`
+ `#emissions-panel` в Assistant tab. Salience gating по sync_regime
(FLOW 0.05 floor → PROTECT 0.25). The paradigm explanation below is
**reference doc, не open action items** — kept так что future sessions
have context if iterations needed.

---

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

9 grey-area items. None block `v1/` deletion or move-to-root.

- [x] **#9 substrate→LLM modulation** (2026-05-15) — `substrate_llm_params(q_factor)`
- [x] **#2 score_action_candidates** (2026-05-15) — per-variant RL readout
- [x] **#4 wave_proxy Roles 4 & 5** (2026-05-15) — chronological + time-anchored
- [ ] **#1 transfer/analogies + refine** — DECIDE (paradigm caveat ниже)
- [-] **#3 LoopCalibration** — deferred-with-V4 loop engine
- [-] **#5 simulate_text / generator.rollout** — DECIDE if playground wanted (likely cut)
- [-] **#6 event_compressor.py** — revisit с candidate H (long-term HRV history)
- [-] **#7 force_synthesize_top + solved_archive** — confirm subsumed by Cognitive Engine `_finalize`
- [-] **#8 patterns/suggestions/recurring** — V2 covers shape; weekday×category detector unported, couples с metrics-tree

### Detail on #1 (the active DECIDE)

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

---

## Active candidates

Ordered by effort. Independent — pick любой. `[ ]` open · `[-]` blocked.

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

---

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

---

## Pending / open issues

Hardware / data-dependent (need real use):
- [-] **Posterior real-data calibration** — 1-2 weeks daily use needed
- [-] **HRV breath_phase noisy при real Polar** — alternative peak detection
- [-] **Long-run drift validation** — 30-60min automated с metrics
- [-] **Cortical activation calibration** — sometimes 0/64 active after heavy chat

Modest scope (not core paradigm):
- [ ] **typing_rate phase** — body[2] не extracted от keystroke timestamps (couple с UI work)
- [ ] **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- [ ] **Path A E2E integration** — direct injection tested, не chain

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
