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

## Active Candidates
- [ ] **Full goal/task system port от V1** (~5-8ч) — Igor: «классная
      система матчинга + UI». Substrate-aware match projections already
      ported (`4c948ff` — fatigue / strain / bucket). Remaining V1 bits:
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
- [ ] **V1-port #1 transfer/analogies + refine** — DECIDE keep/drop.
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
- [ ] **Wave-driven graph development** (~3-4ч) — substrate's current
      phase signature как query → `find_resonant` returns related graph
      node → autonomic pump elaborates. Замыкает curiosity loop:
      substrate not only «explores» (curiosity score), но «знает откуда».
      Composes existing primitives — new `process/wave_search.py` or
      extend `process/curiosity.py` wave-driven mode.
- [ ] **UI wave search surface** (~2ч) — click substrate-strip / chip /
      named_state → fires `find_resonant(current phases)` → list of
      resonant artifacts. Surfaces existing capability; «дай мне всё что
      я был в этом mood».
- [ ] **Multi-profile cognitive simulation** (~5-6ч) — N persistence
      bundles, profile switcher UI. «Аналитик» (chem baseline +
      posterior priors) vs «Творец» vs default. Comparative demo: same
      chat input → different responses per profile. Composes existing
      Runtime — add `BADDLE_PROFILE` env var к pick bundle, switcher в
      Settings modal.
- [ ] **Wave cluster visualization** (~3-4ч) — semantic clusters в
      phase memory. Probe text → `find_resonant` top-K → render как
      connected node graph (force-directed by phase similarity).
      «Деньги» probe surfaces all related phase configs. New section
      in Wave tab.
- [ ] **Associative search validation** (~2ч) — test harness: corpus
      feed → probe set → verify `find_resonant` returns sensible
      neighbors. Quality benchmark. Falls under human-double-tests
      direction.
- [ ] **Wave animation polish** — propagation visualization on chat
      events; phase oscillation visible on avatar; memory ghosts orbit
      at retrieval moments. Avatar already partial.
- [ ] **Day planning surface** — V1's day-block planning (composes с
      `capacity_pressure` + `dominant_loop` + `focus_residue`). Likely
      merge с «Full goal/task port от V1» above — V1 routes share
      `v1/src/io/routes/plans.py` + tasks.py.

## Foundational / long-term (paradigm work)
- [ ] **Char-level + co-occurrence SVD encoder** (~500 LOC) — replace
      sentence-transformer с pure-wave online encoding. Chars → phase
      deltas, running co-occurrence + SVD каждые N words. Cold-start
      poor (substrate learns via use). Approach: keep ST fallback +
      char-level parallel, A/B accuracy over time.
- [-] **Substrate as diffusion paradigm** (reframes prior «full
      subtractive inversion»). От «biological match» к «generative
      model» — substrate as diffusion process в phase space, surfaces
      emerge as low-suppression patterns. Cortical subtractive уже first
      step. Three workstreams (each gates the next):

      **a. Theory** — FEP в subtractive frame derivation.
        - Free energy = entropy of current substrate config; minimization
          = denoise toward attractor
        - Posteriors store **inhibition kernels**, не accumulated evidence
        - Generation = forward diffusion от prior seed (random phases →
          settled config через iterative suppression)
        - Map к existing FEP active-inference math; verify no loss of
          prediction semantic

      **b. FFT lens** — spectral decomposition tooling.
        - FFT over `body[3]` time-windows → spectral signature beyond
          scalar RMSSD / coherence
        - Spatial Fourier on N=64 cortical phases — which frequencies
          dominate в circular space
        - Cross-spectral coupling analysis (how body rhythms phase-
          couple с cortical). Clarifies «substrate denoise» targets
          spectrally.
        - Composes existing primitives — `numpy.fft` over windowed
          buffers. No code-paradigm change yet.

      **c. Code** (gated by а ∧ b) — chem default 1.0, posteriors
        store suppression weights, Langevin gradient flipped. Months
        work, but theory-first justified.

      **Re-trigger:** cortical POC validates 7+ days real use AND
      theory derivation green (a done). FFT lens (b) can start
      anytime — useful even в additive frame.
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
