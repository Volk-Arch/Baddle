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
> 4. **[docs/role-map.md](../docs/role-map.md)** — pipeline (Human →
>    Wave → LLM → Wave → Human) + component responsibilities.
> 5. **[docs/autonomy-framing.md](../docs/autonomy-framing.md)** —
>    substrate's metrics = ITS state; user push = vector. Companion ≠
>    assistant. Why substrate sometimes сопротивляется.
> 6. **[docs/protocol-vs-app.md](../docs/protocol-vs-app.md)** +
>    **[docs/positioning.md](../docs/positioning.md)** — product
>    positioning (protocol surface vision · AGI/AHI complement framing).
> 7. **[docs/wave-paradigm.md](../docs/wave-paradigm.md)** +
>    **[docs/resonance-model.md](../docs/resonance-model.md)** —
>    wave-organism paradigm detail.
> 8. **[docs/diffusion-paradigm.md](../docs/diffusion-paradigm.md)** —
>    substrate as subtractive diffusion paradigm. **DONE 2026-05-16**:
>    chem evolution + posteriors + projections rewritten к kernel-bank-
>    derived fuzzy formulas; ~80 magic constants eliminated; Layer 3
>    anti-attractor retired. Read как paradigm reference + retrospective.
> 9. **[docs/substrate-now.md](../docs/substrate-now.md)** — substrate
>    current state described через formulas (2026-05-16 synthesis).
>    «Каждая формула буквально описывает состояние». Read first для
>    understanding what substrate IS today.
> 10. **[docs/c8-health-checks.md](../docs/c8-health-checks.md)** —
>    post-rewrite paradigm verification (7/8 automated checks pass).
>
> Read these первыми — потом roadmap внизу = pure action list над
> stable conceptual foundation.

---

# Post-merger consolidation — checklist

Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

**Testing**
- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.
- [ ] **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- [ ] **Path A E2E integration** — direct injection tested, не chain


# Candidates
Ordered by effort. Independent — pick любой. `[ ]` open · `[-]` blocked.

> **Note on categories:** «Surfaces / leverages existing substrate
> properties» (find_resonant / phase_memory / wave_walk / auto-stamp —
> all уже shipped, see [substrate-surface-map § 6](../docs/substrate-surface-map.md))
> vs «New capability adapters» (sensors / encoders / hardware). First
> category ships UI / hooks / tests over existing primitives — paradigm-
> agnostic, safe parallel к diffusion work.

## Substrate-native surfaces (exposing existing properties)

Substrate is already wave-organism с resonance-addressable memory.
Below items expose / leverage that property — **не new capability**.

- [x] **Wave-driven graph development** — DONE 2026-05-17.
      `process/wave_search.py:maybe_wave_search` autonomic hook —
      substrate's current 8-d cortical-text phase signature →
      `find_resonant(top_k=5, sources=['phase_memory'], min_similarity=
      HALF_SATURATED)` → если top match ≥ threshold, `pump_node`
      elaborates resonant past content (depth=None lets substrate's
      plasticity decide via `substrate_pump_depth`).
      Gates: LLM available · cognition_load not deferring · cooldown
      300s (separate от curiosity scout) · user idle ≥ 30s · phase
      memory non-empty. Hook wired в Runtime.tick autonomous-probe
      section alongside maybe_scout + maybe_cultivate_autonomous.
      Emits `wave_search` SSE event for UI surfacing. Substrate's
      «associative thought» loop — its CURRENT state pulls relevant
      past content к elaborate без user prompt.
- [x] **UI wave search surface** — DONE 2026-05-17. Click any of 4
      substrate chips (sync_regime / named_state / activity_zone /
      dominant_loop) → modal showing artifacts resonant с substrate's
      current 8-d phase signature (via existing `/api/resonant` —
      probe = current state when no query). Header shows current
      named_state · sync_regime · activity_zone · dominant_loop vocab.
      Body lists items с similarity % + kind/source + text snippet.
      Empty-state copy для cold-start. Escape + backdrop close.
- [x] **Wave cluster visualization** — DONE 2026-05-17. New «Кластер
      резонанса» section в Wave tab. Probe text → `/api/resonant?q=...`
      top-K → Canvas radial cluster: probe golden centre, items orbital
      at radius ∝ (1 - similarity), stable angle от content hash. Edges
      encode similarity strength (alpha + width). Source-colored dots
      (phase_memory teal · graph gold · timewaves purple). Concentric
      guides show high/mid/low-sim rings. Empty-state copy для cold-start.
- [x] **Associative search validation** — DONE 2026-05-17.
      `process/validate_resonance.py:probe_resonance(rt)` runs 8 canonical
      probes (деньги · страх · фокус · отдых · работа · любовь · тело · цель)
      against `Runtime.find_resonant`. Per-probe report: count + hits above
      50% / 70% bands + mean similarity + top-5 items. Overall: total hits,
      empty count, source distribution, phase_memory_size, graph_node_count.
      Endpoint `GET /api/validate_resonance` + UI button «▶ Probe set» в
      Wave tab под cluster section с collapsible result table. Diagnostic —
      Igor eyeballs substrate's «coverage» в semantic space at glance.
      Future char_encoder cutover gate will extend с ST-vs-char rank
      correlation на same probe surface.
- [x] **Wave animation polish** — DONE 2026-05-17. Avatar gets 2 new
      live SVG rings:
      `#avatar-typing-ring` (purple-dashed) — body[2] live phase
        oscillation, opacity ∝ recent typing motion (substrate's «3rd
        body phase» visible — joins existing breath/HR rings).
      `#avatar-chat-ripple` — fires on user submit (cyan, in-going) +
        substrate response arrival (gold, out-going). Wave propagates
        outward 40→150px over 1.3s, fade. `triggerAvatarChatRipple(
        direction)` exposed для future emit hooks.
      Pure SVG attribute updates inside existing `drawAvatar` rAF loop —
      no new render path. Composes existing avatar infrastructure.

## Active Candidates (new capability / adapter additions)
- [ ] **Full goal/task system port от V1** — **unblocked 2026-05-16**
      (diffusion paradigm landed; port в subtractive-frame compatible —
      apply fuzzy-formula pattern для V1 contour defaults / anchors).
      Substrate-aware match projections already ported (`4c948ff` —
      fatigue / strain / bucket). Remaining V1 bits:
      - Tasks backlog (separate от goals) — categories + complexity bins
        + per-category default contours (`v1/src/io/routes/tasks.py`)
      - Goal × task linking (task covers recurring + constraint
        simultaneously)
      - LLM-powered Power estimation («🤖 Оценить» button →
        `/tasks/suggest-power` calls LLM для V/U + per-category
        interest/contours suggestion)
      - Activity timeline + auto-task creation от activity events
      - Tasks panel UI — see `v1/templates/index.html` line 514+ tasks-
        panel as reference («Backlog задач» + category/complexity/
        duration form + V/U/interest grid)
      - effective_duration_minutes UI surfacing on goal cards
      - Overrun calibration loop (V1 task_state_match.py bottom half) —
        per-(category, bucket) posteriors; needs actual/estimated time
        tracking
- [ ] **V1-port #1 transfer/analogies + refine** — **unblocked
      2026-05-16** (diffusion landed; chem-blend still incompatible с
      single-resonator paradigm, port ONLY probe/score/refine pattern).
      V1 `transfer/analogies.py` + `refine.py`: on sync deficit probes
      user с analogy question, scores answer's resonance (embedding
      cos-sim vs target-state seed). Refine reformulates rejected
      responses. `/analogy/answer` endpoint + 16-question library.
      **Drop chem-blend** (V2 single-resonator). Port probe/score/refine
      mechanism — paradigm-neutral, useful for «sync deficit» recovery.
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
      Sub-task: port V1 `event_compressor.py` (port audit #6) для long-
      term HRV/event stream compression — current `_recent_events`
      capped к 100, недостаточно для week+ history.
- [x] **I. Time-keyed retrieval surface** — DONE 2026-05-17.
      Rhythmic «déjà vu» spontaneous trigger: `process/spontaneous.py:
      time_keyed_recall(runtime)` probes via `TimeWaves.phases_at`
      (current circadian/ultradian/infradian position) → surfaces graph
      nodes от similar past time-of-day. Anti-duplicate on node_id.
      Wired в Runtime.tick: cadence 150 ticks (~30s @ 5Hz), cooldown
      600s между fires, idle ≥ 60s gate (only at rest, no interruption).
      Min graph size 10 nodes, min node age 2h (no fresh creations
      surfacing as «déjà vu»). Emits as `spontaneous` event с
      `source='time_recall'` — existing UI emissions pipeline picks up.
      Rhythm-aware briefing + temporal pattern detection deferred (need
      H daily summary stratum first).
- [ ] **Multi-profile cognitive simulation** — **unblocked 2026-05-16**
      (diffusion landed; per-profile setup = seed kernel banks с
      profile-specific patterns). Composes existing Runtime — add
      `BADDLE_PROFILE` env var к pick bundle, switcher в Settings modal.
      Seed kernels (gain/plasticity high для «Творец», hyst/damping high
      для «Аналитик» etc.). Comparative demo: same chat → different
      substrate-modulated LLM params (via substrate_llm_params) per
      profile.
- [ ] **Day planning surface** — V1's day-block planning (composes с
      `capacity_pressure` + `dominant_loop` + `focus_residue`). Likely
      merge с «Full goal/task port от V1» above — V1 routes share
      `v1/src/io/routes/plans.py` + tasks.py. ⏸ Partially deferred —
      composes projections that may rewrite в workstream c.5.

## Foundational / long-term (paradigm work)
- [ ] **Char-level + co-occurrence SVD encoder** — primitive **DONE
      2026-05-17** (`core/char_encoder.py` ~220 LOC + Runtime wiring +
      `state_snapshot.text_encoder` + persistence). Substrate's text-domain
      wave encoder: vocab 86 (cyrillic+latin+digits+punct), cooccur matrix
      86×86, lazy SVD recompute @ 500 chars → 32-dim embedding + per-char
      phase from 2D SVD projection. Auto-absorb от chat (user + response) +
      book ingest. Live verified cos-similarity ordering: similar phrases
      0.87, digits vs text 0.27, cross-language 0.04.

      **Remaining work — ST cutover when basis matures:**
      - **Quality gate** — probe set (~20 sentence pairs labeled similar/
        different), measure rank-correlation char_encoder cos vs ST cos
        on substrate's accumulated corpus. Trigger cutover when correlation
        > 0.7 (tens of thousands of chars from daily use typical).
      - **Cutover** — `git rm` sentence-transformer dependency, switch
        phase_memory + cortical_text_adapter + find_resonant к
        `rt.char_encoder.embed()`. Per `feedback_direct_rewrite_not_ab` —
        no flag, no A/B, one commit. Rollback = `git revert`.
      - **Wave-pure text path** (optional, после cutover) — `phase_sequence
        (text)` can feed `cortical_resonator` text slot directly. Bypasses
        embedding-к-phase compression altogether — text как wave signal.
- [-] **N>3 body phases expansion** — blocked: hardware. body[3]
      (breath/hr/typing) → 5-10. Real Polar adds RSA peak / micro-rest /
      sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

## Hardware / data-dependent (need real use):
- [-] **Posterior real-data calibration** — 1-2 weeks daily use needed
- [-] **HRV breath_phase noisy при real Polar** — alternative peak detection
- [-] **Long-run drift validation** — 30-60min automated с metrics
- [-] **Cortical activation calibration** — sometimes 0/64 active after heavy chat

## Decisions (still relevant)

| Item | Decision | Re-trigger |
| --- | --- | --- |
| EN i18n | Defer до B2C — single-user RU production | Second EN user materializes |
| Subtractive default | On для cortical_resonator | Long-run coherence ломается |
| /no_think | On для Qwen3 | Switch к non-thinking model |
| sentence-transformer | Keep — RAG works first chat | char_encoder cos-similarity rank-correlates с ST > 0.7 на probe set |

# Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
