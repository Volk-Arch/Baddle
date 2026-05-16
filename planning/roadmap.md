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
>    paradigm exploration: substrate as diffusion process. Three
>    workstreams (theory · FFT lens · code). Cortical layer = first
>    piece shipped. Read for paradigm-level context, не immediate work.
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

- [ ] **Wave-driven graph development** (~3-4ч) — autonomic loop hook:
      substrate's current phase signature → `find_resonant` returns
      related graph node → pump elaborates. Closes curiosity loop
      («not only «explore», но «знает откуда»). New `process/wave_
      search.py` или extend `curiosity.maybe_scout`.
- [ ] **UI wave search surface** (~2ч) — click substrate-strip / chip /
      named_state → fires `find_resonant(current phases)` → list of
      resonant artifacts. Surfaces existing API; «дай мне всё что
      я был в этом mood».
- [ ] **Wave cluster visualization** (~3-4ч) — probe text → `find_
      resonant` top-K → force-directed graph render. «Деньги» probe
      surfaces all phase configs. New section в Wave tab.
- [ ] **Associative search validation** (~2ч) — test harness: corpus
      feed → probe set → verify `find_resonant` returns sensible
      neighbors. Quality benchmark, не new feature.
- [ ] **Wave animation polish** — propagation viz on chat events;
      phase oscillation visible on avatar.

## Active Candidates (new capability / adapter additions)
- [-] **Full goal/task system port от V1** ⏸ **paused pending diffusion
      paradigm decision** (heavy additive-frame calibration cost — V1
      anchors / complexity bins / contour defaults could be throw-away
      if workstream c lands; см. docs/diffusion-paradigm.md). Resume
      после c-status known (either c green AND ported в subtractive,
      OR c cold AND additive frame stable). Substrate-aware match
      projections already ported (`4c948ff` — fatigue / strain /
      bucket) survive either way. Remaining V1 bits if resumed:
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
- [-] **V1-port #1 transfer/analogies + refine** ⏸ **paused pending
      diffusion decision** (chem-blend math — workstream c.3 rewrites
      chem dynamics, port would be throw-away). DECIDE keep/drop after
      c-status known.
      V1 `transfer/analogies.py` + `refine.py`: on sync deficit probes
      user с analogy question, scores answer's resonance (embedding
      cos-sim vs target-state seed), AND blends chem toward target.
      Refine reformulates rejected responses. `/analogy/answer` endpoint
      + 16-question library. **Paradigm caveat:** chem-blend writes к
      user-side resonator → incompatible с V2 single-resonator companion
      paradigm. Probe/score/refine *pattern* paradigm-neutral. **If
      kept:** port only neutral probe/score/refine, drop chem-blend.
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
- [ ] **I. Time-keyed retrieval surface** (~3-4ч remaining).
      Foundation done (`b4bcb8d` WaveBridge `query_timewaves` +
      `Runtime.resonant_at_time`). Remaining features:
      - Rhythmic déjà vu — spontaneous trigger в `process/spontaneous.py`
      - Rhythm-aware briefing — pull «обычно в этот час» (composes с H)
      - Temporal pattern surface — «в это время суток ты читаешь физику»
        (subsumes V1 port audit #8 weekday×category detector — V2's
        timewave-source covers shape, projection-mode TBD here)
      - UI — surface `/api/resonant/time` somewhere (composes с UI redo)
- [-] **Multi-profile cognitive simulation** ⏸ **paused pending
      diffusion decision** (per-profile chem baseline + posterior
      priors — workstream c.2 rewrites posteriors interface; profile
      calibration would be throw-away). Resume after c-status. Composes
      existing Runtime — add `BADDLE_PROFILE` env var к pick bundle,
      switcher в Settings modal. Comparative demo: «Аналитик» vs «Творец»
      vs default — same chat → different responses per profile.
- [ ] **Day planning surface** — V1's day-block planning (composes с
      `capacity_pressure` + `dominant_loop` + `focus_residue`). Likely
      merge с «Full goal/task port от V1» above — V1 routes share
      `v1/src/io/routes/plans.py` + tasks.py. ⏸ Partially deferred —
      composes projections that may rewrite в workstream c.5.

## Foundational / long-term (paradigm work)
- [ ] **Char-level + co-occurrence SVD encoder** (~500 LOC) — replace
      sentence-transformer с pure-wave online encoding. Chars → phase
      deltas, running co-occurrence + SVD каждые N words. Cold-start
      poor (substrate learns via use). Approach: keep ST fallback +
      char-level parallel, A/B accuracy over time.
- [-] **Substrate as diffusion paradigm** — full spec moved к
      [docs/diffusion-paradigm.md](../docs/diffusion-paradigm.md).
      Reframes prior «full subtractive inversion» → «substrate as
      generative model в phase space».

      **Already shipped (first piece):** cortical_resonator subtractive
      (default Runtime) + wave persistence fix (`ef3f967`) = cortical
      layer уже diffusion-paradigm operational.

      **Three workstreams** (see doc для detail):
      - **a. Theory** — FEP в subtractive frame derivation. Paper-shape
        doc, не code. **a.1 + a.2 + a.4 + a.5 SHIPPED** (2026-05-16) →
        `docs/fep-subtractive-derivation.md` (a.1: FEP refresher +
        subtractive algebra + equivalence proof + 5 paradigm differences ·
        a.2: PE_sub formal + belief-update gradient + ≤ 20 LOC
        pseudocode · a.4: wave_walk paradigm-relabel + kernel cache
        identification + 4 generation paths mapped · a.5: 9 testable
        predictions + pre-launch baseline protocol + decision matrix —
        **the c.9 cutover gate reference**). a.3 (diffusion lit mapping)
        reserved для future session, не blocking. Active — gates c
        criterion #2 **COMPLETE для c.9 purposes**.
      - **b. FFT lens** — spectral decomposition tooling. **SHIPPED**
        (commits 511ef44 + 4790a41, 2026-05-16). `process/spectral.py`
        primitives + 2 state_snapshot DOMAINS (spectral_body /
        spectral_cortical) + UI Metrics tree entries + PLV cross-coupling
        pairs + HRV VLF/LF/HF band powers extending `_frequency` DOMAIN.
      - **c. Code** (full chem + posteriors inversion) — gated by
        3-criterion triplet: (1) cortical POC validates 7+ days —
        **deferred к post-c.10 retrospective per Igor 2026-05-16**
        («7 days будет как полностью доделаем, не сейчас») · (2) theory
        derivation green ✅ COMPLETE (a.1+a.2+a.4+a.5 shipped; c.9 gate
        reference в fep-subtractive-derivation.md § 6.4 + worked
        generation example § 7) · (3) observable additive-frame limit
        partially confirmed (pre-work 2026-05-16 — substrate-side drift
        through named_state regions IS structural).
        - **c.1 SHIPPED** (2026-05-16) — `subtractive_chem` flag reserved
          on Runtime + Substrate, default False, no-op marker; c.2-c.10
          will gate behaviour off it. Plus paradigm flag accessible via
          `rt.subtractive_chem` and propagates through Runtime.reset.
        - c.2-c.10 pending: posteriors interface split (SuppressionPosterior
          per a.4 § 7.4 sketch) · chem dynamics rewrite · anchor
          redefinition · projection rewrites · test paradigm split ·
          A/B run · calibration period · cutover decision (c.9 gate
          per a.5) · additive deprecation.

      **Drift problem trigger (session 2026-05-16):** projection-layer
      smoothing experiment **SHIPPED** (pre-work pass — EMA на
      `named_state_proximities` + `capacity_pressure`, hysteresis на
      `sync_regime`, smoothed `dominant_loop` inherited). Verdict
      pending live observation: if drift persists после smoothing →
      trigger #3 confirmed AND paradigm-fix justified; else projection-
      level → criterion #3 stays open, stay additive.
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
