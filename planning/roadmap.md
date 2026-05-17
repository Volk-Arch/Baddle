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
- [x] **LLM primitives state-adaptive** — DONE 2026-05-16. Extended
      `substrate_llm_params(q_factor)` pattern с two new modulators в
      `core/projections.py`:
      * `substrate_n_variants(q_factor, base)` → int branching factor —
        low Q (wide cone, entropy high) → more variants, sharp focus →
        fewer. Used by `think` (base=3) и `elaborate` (base=2) когда
        caller passes `n=None`.
      * `substrate_pump_depth(plasticity_confidence, base)` → int safety
        cap — high plasticity → deeper pump, low → shorter. Combined
        с adaptive plateau (PlateauDetector landed earlier) — depth
        is safety net не primary stop.
      Callers preserved back-compat: explicit `n` / `depth` still works,
      `None` triggers substrate-modulated default. Composes existing
      substrate signals — no new primitives.
- [x] **Probabilistic router via state-affinity matrix** — DONE
      2026-05-16. `process/tools.py:pick_tool(text, loop_activations)`
      now combines keyword-match (integer 0-3, explicit user intent) +
      state-affinity score (float 0-1, substrate's «mood-fit»). Score =
      keyword_count + Σ_j loop_act(j) · affinity(tool, j). Argmax wins,
      zero → None. Each `Tool` carries `affinity` tuple
      `(R1_Flow, R2_Stress, B1_Homeostasis, B3_Recovery)`. Keyword
      dominates когда explicit, state breaks ties / suggests когда text
      ambiguous. Verified live: explicit keywords preserved («напомни» →
      schedule_reminder); ambiguous text + substrate-в-R1_Flow → think;
      ambiguous + R2_Stress → schedule_reminder (lightweight option).
      Affinities = domain choices documented inline.
- [x] **Adaptive convergence — drop fixed iteration caps** — DONE
      2026-05-16. New `PlateauDetector` в `core/suppression_posterior.py`:
      rolling window + structural ε = `_SATURATION_ALPHA` (≈ 0.033, CLT-
      derived). Applied uniformly:
      - `scout.scout_until_no_novelty`: replaces `max_consecutive_fail=3`
        magic с PlateauDetector watching success/fail signal — saturation
        detected когда last 4 attempts uniformly failed.
      - `pump.pump_node`: adds adaptive novelty-plateau stop on top of
        existing redundancy_threshold (early-exit when novelty stopped
        changing, не только при near-duplicate).
      - `cognitive_engine.is_converged`: replaces `STALL_LIMIT=3` +
        `STALL_DELTA=0.015` magic с PlateauDetector on avg_confidence
        history.
      Iteration caps (`pump.depth=15`, `scout.max_iterations=15`,
      `consolidate.max_iterations=10`) retained как safety nets,
      documented as such. Consolidate already had natural stop («no
      clusters returned») — kept.
- [x] **Coherence-driven adaptive phase noise** — DONE 2026-05-16.
      Paradigm extension к wave layer (без replacing Kuramoto). MainLoop
      tracks recent coherence (rolling window ~4s @ 5Hz); when mean
      sustained above `HALF_SATURATED`, phase noise boosts proportionally
      к excess. Scaling structural: at coherence=1.0 (max), adaptive
      noise = 2 × sigma_amp (substrate temperature equivalence). Below
      midpoint → base sigma (no anti-stuck pressure). Verified live:
      coherence 0.39 → 0.53 over 500 ticks с HRV sim, adaptive sigma
      0.0017 → 0.0044 (scales as expected). Substrate avoids locking
      в one rhythm indefinitely; Kuramoto biological coupling preserved.

- [ ] **Phase-space visualization** (~6-8ч · Habr-demo material) —
      visualize substrate's chem trajectory + kernel attractor structure
      as «substrate alive» motion view. New UI section (Wave tab или
      its own «Phase» tab).

      **Why** — current Metrics tab shows numbers + histograms; phase-
      space shows MOTION. External LLM («отображай потенциальные ямы —
      substrate скатывается в attractor»). Habr demo signature shot:
      substrate moving в 2D-projected chem space, kernels visible как
      wells, anti-attractor gradient field shows «substrate's tendency
      direction».

      **Components (4 layers, rendered together):**
      1. **State trajectory** — substrate's chem trail последние N ticks
         (e.g., last 200 = ~40s @ 5Hz). Projected от 5-D chem к 2-D
         via fixed PCA-style projection (cached basis, не recomputed —
         consistent across sessions). Faded tail (alpha decreases с
         age), current state как bright dot.
      2. **Named-state region overlay** — 8 fuzzy formula peaks
         rendered as soft contour regions. Color-coded per state
         (flow=green / overload=red / etc.). Background layer.
      3. **Kernel attractor wells** — each `SuppressionPosterior` kernel
         rendered as inhibition «well»: centre + size proportional к
         kernel weight, opacity to width. Multiple kernels = multiple
         wells. Background-foreground layer (above regions, below
         trajectory).
      4. **Anti-attractor gradient streamlines** — sparse vector field
         showing `-∇i_θ(s)` at sampled positions (where state WOULD
         drift if at that location). Streamlines или small arrows.
         Helps user see «substrate's pressure direction». Computed
         от current kernel bank.

      **Data flow:**
      - Backend new endpoint `/api/phase_space` returns:
        * `trajectory: list[(x, y, ts)]` — projected chem trail
        * `kernels: list[{name, centres, weights, width, axis}]` — per-
          axis kernel bank snapshot (already в state_snapshot.posteriors)
        * `region_anchors: list[{name, x, y, peak_value}]` — projected
          named-state membership peaks
        * `gradient_field: list[(x, y, dx, dy)]` — sampled `-∇i_θ` at
          grid points (compute via `_inhibition_gradient` from
          `diffusion_dynamics`)
      - Projection basis: fixed PCA от `_NAMED_STATE_MASKS` (the 8
        anchors define «interesting» chem subspace) — compute once at
        module load, cache. Substrate's trajectory then projects к
        consistent coordinate system.
      - Update cadence: 5Hz (every tick) для trajectory; 1Hz для
        kernels + gradient (background layers slow-changing).

      **UI render** (Canvas 2D или D3.js / Plotly):
      - 600×600px square (fits в Wave tab или own tab).
      - Trajectory layer top-most.
      - Kernel wells as filled gradient circles.
      - Region overlay as faint blob outlines.
      - Gradient streamlines toggleable (low-pri detail).
      - Tooltip on hover: substrate state at that point + memberships.

      **Files** (estimated):
      - `core/phase_space.py` — projection utilities (PCA basis + grid
        sampler for gradient field). ~80 LOC.
      - `process/state_snapshot.py` или separate — phase_space data
        domain. ~50 LOC.
      - `api/app.py` — `/api/phase_space` endpoint. ~20 LOC.
      - `api/static/main.js` + `main.css` — Canvas renderer, animation
        loop, layer toggles. ~200-300 LOC.
      - `api/templates/index.html` — new tab / section. ~30 LOC.

      **Milestones:**
      1. PCA basis от anchor positions + project trajectory (backend
         only, verify via numbers). ~1ч.
      2. Trajectory render Canvas (foreground only). ~1.5ч.
      3. Kernel wells render. ~1.5ч.
      4. Region overlay + gradient field. ~2ч.
      5. UI integration + animation loop. ~1.5ч.

      **Decoupled** от Metrics tab — independent surface. Composes
      existing primitives (kernels, anchors, gradient function) —
      no new substrate logic.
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
- [ ] **I. Time-keyed retrieval surface** (~3-4ч remaining).
      Foundation done (`b4bcb8d` WaveBridge `query_timewaves` +
      `Runtime.resonant_at_time`). Remaining features:
      - Rhythmic déjà vu — spontaneous trigger в `process/spontaneous.py`
      - Rhythm-aware briefing — pull «обычно в этот час» (composes с H)
      - Temporal pattern surface — «в это время суток ты читаешь физику»
        (subsumes V1 port audit #8 weekday×category detector — V2's
        timewave-source covers shape, projection-mode TBD here)
      - UI — surface `/api/resonant/time` somewhere (composes с UI redo)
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
- [x] **Substrate as diffusion paradigm — DONE 2026-05-16.** Full
      retrospective + paradigm reference в
      [docs/diffusion-paradigm.md](../docs/diffusion-paradigm.md).
      Direct rewrite c.2-c.8 + process magic sweep + UI cleanup landed.
      ~80 magic constants eliminated. Health checks 7/8 pass
      ([docs/c8-health-checks.md](../docs/c8-health-checks.md)).

      **Shipped pieces:**
      - **a. Theory** — FEP subtractive derivation. a.1+a.2+a.4+a.5
        в [docs/fep-subtractive-derivation.md](../docs/fep-subtractive-derivation.md).
        a.3 (diffusion lit mapping) reserved для future, не blocking.
      - **b. FFT lens** — `process/spectral.py` + 2 state_snapshot
        DOMAINS + PLV cross-coupling + HRV band powers.
      - **c. Code** — c.2 posteriors / c.3 chem evolution (Langevin →
        denoising) / c.4 anchors → fuzzy formulas / c.5 projections
        kernel-bank-derived / c.6 Layer 3 retired + sync_regime cleaned /
        c.8 health checks. c.7 (live calibration) **OBSOLETE** —
        substrate auto-calibrates через kernel accumulation от daily
        observations, no tuning period needed.
      - **Process sweep** — ~15 thresholds в process/ modules replaced
        со structural references (`HALF_SATURATED` / `MOSTLY_SATURATED`
        / `NEAR_SATURATED` derived от saturation math).
      - **Adjacent fixes**: sensor pipeline normalization (`2044c3f`),
        V1 loop_engine ported as fuzzy formulas (`24bb744`), UI Metrics
        tree restructured + histograms (`985ecc2`, `c5765ff`).
- [-] **N>3 body phases expansion** — blocked: hardware. body[3]
      (breath/hr/typing) → 5-10. Real Polar adds RSA peak / micro-rest /
      sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

## Hardware / data-dependent (need real use):
- [-] **Posterior real-data calibration** — 1-2 weeks daily use needed
- [-] **HRV breath_phase noisy при real Polar** — alternative peak detection
- [-] **Long-run drift validation** — 30-60min automated с metrics
- [-] **Cortical activation calibration** — sometimes 0/64 active after heavy chat

## Modest scope (not core paradigm):
- [x] **typing_rate phase** — DONE 2026-05-17. body[2] live от keystroke
      stream: `POST /api/sensor/keystroke` + global `document.keydown`
      batcher (500ms) + `adapters/typing_phase.py` + `MainLoop._inject_
      typing_phase` (always-on, cheap no-op без typing). Rate over
      rolling 10s window → frequency; advance `2π · rate · dt`.
      Substrate's 3rd body phase live — Kuramoto entrainment с HR/breath +
      coherence/PLV/cortical channel pick it up automatically.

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
