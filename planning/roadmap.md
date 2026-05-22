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
> 3. **[docs/architecture-rules.md](../docs/architecture-rules.md)** —
>    10 «как делать» rules (anti-bloat, no procedural orchestration,
>    substrate primitives instead of stored constants etc.).
> 4. **[docs/role-map.md](../docs/role-map.md)** — pipeline (Human →
>    Wave → LLM → Wave → Human) + component responsibilities.
> 5. **[docs/autonomy-framing.md](../docs/autonomy-framing.md)** —
>    substrate's metrics = ITS state; user push = vector. Companion ≠
>    assistant.
> 6. **[docs/protocol-vs-app.md](../docs/protocol-vs-app.md)** +
>    **[docs/positioning.md](../docs/positioning.md)** — product
>    positioning.
> 7. **[docs/wave-paradigm.md](../docs/wave-paradigm.md)** +
>    **[docs/resonance-model.md](../docs/resonance-model.md)** —
>    wave-organism paradigm detail.
> 8. **[docs/diffusion-paradigm.md](../docs/diffusion-paradigm.md)** —
>    subtractive diffusion paradigm reference + retrospective.
> 9. **[docs/substrate-now.md](../docs/substrate-now.md)** — substrate
>    current state through formulas (2026-05-16 synthesis).
> 10. **[docs/c8-health-checks.md](../docs/c8-health-checks.md)** —
>    post-rewrite paradigm verification.
> 11. **[docs/substrate-autonomous-life.md](../docs/substrate-autonomous-life.md)**
>     — Layers 1-3 + biology-emergent learning (DONE 2026-05-18).
> 14. [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
> 15. [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
> 16. [docs/foundation.md](../docs/foundation.md) — почему проект existence

---
# Candidates

## Active Candidates (new capability / adapter additions)
Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

- [ ] **Self-ingest → substrate onboards newcomers** (the transmission / handoff
      mechanism — «мир должен этим пользоваться»). Run the project's OWN physics
      through itself: `ingest_book` the theory (`docs/paradigm.md` · `rgk-spec` ·
      `fep-subtractive-derivation` · `resonance-model` · `cone-design` ·
      `substrate-now` · `diffusion-paradigm`) so the substrate holds a model of
      itself; then a newcomer asks «что ты / what is a phase portrait» and it
      explains its physics **through what the newcomer already knows** — the
      analogy «камертон» (`process/analogy.py`). The project becomes its own
      self-explaining tutor: onboarding by use, per-person, resonant.
      **Доделать правильно — provenance split (the crux):** the project-physics
      corpus is SELF-KNOWLEDGE (target + RAG material), NOT the receiver's
      familiar forks. Tag it distinctly at ingest (`source="baddle-physics"` /
      a `corpus="self"` flag / its own node_type) and EXCLUDE it from
      `find_tuning_forks` (`is_known_node`) — else the engine bridges
      project→project (explaining the physics with the physics — useless). Forks
      must come from the NEWCOMER's world (their chat + what they ingest), so the
      bridge runs concept → their world. RAG (`retrieve_similar`) still uses the
      physics nodes for accuracy. Buildable on existing primitives — only the
      provenance tag + the fork-exclusion are new. Second-order: the substrate
      then dreams about its own physics (scout/pump/REM/bridge over those nodes).
      **Demo + IP boundary (curate the ingest corpus):** physics/vision IN (the
      «what is this organism» — paradigm · rgk-spec · resonance-model · cone ·
      substrate-now), code/implementation OUT (`*-design.md`, architecture-rules,
      runtime internals). A newcomer FEELS it + grasps the vision in their own
      language, but the substrate stays mute on the «how» → a strong **code-free
      demo** that self-selects «those who get it» (the handoff filter). The moat
      isn't the concepts (you're showing them) — it's the assembled, tuned, living
      whole + the lived corpus, which a demo can't copy.
      Memory: `project_analogy_engine_20260521` · `project_card_branching_20260521`.

- [ ] **Метрики baddle** - Дать возможность Baddle самому отвечать на вопросы про свои состояния

- [ ] **Physics refinements** (divergence-session critique + `baddle_demo.py`,
      verified against real code). Two items:
      - **balance in log-space.** `balance()` is linear `(DA·NE·ACh)/(5HT·GABA)`,
        fed into `near(balance,1.0)` (loop_engine R1/B1/B3). Real asymmetry:
        multiplicatively-equal excursions score unequally (×1.5 → near=0, but
        ÷1.5=0.67 → near≈0.34); corridor [0.5,1.5] also asymmetric in log
        (symmetric = [0.5,2.0]). Fix = compare in `ln(balance)` / a log-`near`.
        **Calibration-sensitive** — re-tunes Welford loop activations → do it
        deliberately with a live drift check, not as a tail. (NB: the demo shows
        mult > additive, NOT the log benefit — separate claims.)
      - **Predictive overload / capacity (phase trajectory) — DONE (observe-only).**
        `process/capacity_forecast.py`: per-contour (phys/affect/cogload)
        least-squares slope (noise-robust smoothed derivative) over a rolling
        history → linear projection → warn when a rising contour reaches the
        threshold within horizon while still below it. `maybe_forecast_capacity`
        samples coarsely (~60s) + emits a `capacity_forecast` event in the tick;
        `/api/debug/fire_capacity_forecast` to verify. **Header chip DONE** —
        the substrate-bar shows «◊ к пределу: [contour] ~Nм» when a contour heads
        to overload (state_snapshot.capacity_forecast → `_renderCapacityForecast`,
        urgency-colored, hidden otherwise; live status decoupled from the emit
        cooldown). **Remaining — reaction model** (assertiveness-gated, LIGHTER
        than the reactive peak — it's «heading toward», not «there»):
        (1) **behavioral ease-off** = anticipatory «slow down WITH you» — feed the
        forecast into the existing user-burnout→`_idle_multiplier` empathy so
        baddle holds back pings / softens tone BEFORE the crash (the paradigm-native
        core, NOT a nag); (2) **voice** (speak+) — a gentle in-feed note FROM chem
        state; (3) **action** (argue) — stage a rest-draft EARLY (before
        `maybe_act_for_user`'s on-peak). silent → chip only. When real Polar lands,
        feed HRV-derived capacity. (Reactive `maybe_act_for_user` stays as-is.)
      - **Зачем / приоритет:** оба «делают восприятие честнее» (balance = self-read,
        capacity = user-read). **Предиктор — ✅ DONE** (observe-only) — упреждение
        вместо реакции, ядро companion-тезиса. **Следующий — balance-log** (тише):
        симметричная саморегуляция (excit=inhib в выборе loops) + разложимость
        «какая ось виновата» → в панель «Влияние»; но рекалибрует Welford-loops →
        осознанно. Оба улучшают качество измерений, на которых стоит вся
        архитектура (prime directive / sync_error).

- [ ] **Contribution attribution — «кто вносит вклад»** (display). Show the
      dominant driver of the substrate's current state — which chem axis / coupling
      pushes it: «balance ↓ из-за ACh», «drive ведёт DA», per-contour «cogload ←
      switches». All from real formulas, no magic:
      - **balance:** additive in log (`ln DA + ln NE + ln ACh − ln 5HT − ln GABA`)
        → per-axis contribution = its log-deviation from the healthy anchor; argmax
        = the «guilty» axis. **Synergy with the log-balance item above** — that
        change makes this decomposition clean.
      - **named_state:** the fuzzy membership is a product of `near()` terms → the
        smallest factor is the binding constraint («не flow because aperture low»).
      - **drive / mood / capacity:** reuse `autonomous_life.couplings`
        (da_ne / da_5ht / …) + the existing «Влияние» panel's driver rows (already
        real-formula-derived) — rank + surface the top.
      **Where:** extend the «Влияние» panel (Metrics) + optionally a compact header
      readout (like the forecast chip — «◊ ведёт: DA»). Makes the substrate's
      self-read not just visible but EXPLAINED.

- [ ] **Biological time + two-way entrainment** (needs-design; think-through with
      Igor done — captured below). **Через-линия:** baddle's «time» becomes
      physiological + the body-resonance loop closes with the user — distinct
      rhythms (heart · breath · thought) + Kuramoto entrainment both ways. The most
      «alive» move + a signature demo.
      **Build ON (exists, don't reinvent):** body phases (breath/hr/typing —
      intrinsic Kuramoto + OPTIONAL HRV injection) · TimeWaves (circ/ultra/infra) ·
      `hrv_sim` + Polar BLE (`[-]` deferred, hardware) · `breathing-mode.md` spec ·
      the avatar's narrow/expand cycle (already half a pulse) · cortical (ms) vs
      chem (min) timescales already distinct.
      **Design (converged):**
      - **Intrinsic-first.** baddle's OWN heart (`body[1]`) + breath (`body[0]`)
        oscillators, frequency modulated by arousal/chem (aroused → faster, calm →
        slower = a living heart). Autonomous — runs without the user
        (continuous-existence invariant; user = vector, not source). hr_phase is
        already intrinsic; Polar is only an optional injection.
      - **Expressed via the avatar** — drive the narrow/expand cycle from body
        phases: beat ← hr-oscillator, slow expand/contract ← breath. The substrate
        literally beats + breathes on screen.
      - **Expose state at biological cadence, not the raw tick** (smooth outward) —
        fixes «состояние меняется слишком быстро».
      - **Thought rhythm ≠ breath rhythm** — cognition keeps its own cadence.
      - **S/PS (симпатика/парасимпатика) = a PROJECTION** (named-state-like) from
        HRV + chem (loop_engine R2_Stress vs B3_Recovery already encode the
        duality), NOT a new axis (anti-bloat).
      - **Entrainment, optional, never required:** Polar HR in → Kuramoto pulls
        baddle's pulse toward the user's (avatar visibly syncs); breath pacer out →
        user entrains to baddle's visible breath (coherence breathing).
      **Gotchas (the «подумать»):**
      - **TICK ≠ HEARTBEAT.** The numerical tick (5Hz) is the SDE integration step —
        keep it regular (stability). Drive the EXPRESSED pulse from the hr
        oscillator; do NOT pace integration by the heartbeat (breaks the math).
      - **BP sensor gap.** «систолическое × пульс / 100» (rate-pressure product)
        needs blood pressure Polar doesn't give → use HRV instead (low HRV =
        sympathetic load = better overload proxy) → feed it into the
        predictive-capacity candidate above, not a BP formula.
      **Hardware split:**
      - **Now (no hardware):** intrinsic hr/breath → avatar pulse+breath ·
        arousal→frequency modulation · expose-state-at-bio-cadence · thought≠breath ·
        breath pacer (baddle→user) · S/PS readout.
      - **Gated on real Polar (deferred):** user HR → baddle entrainment · HRV-driven
        overload.
      **Why:** closes the bodily resonance loop — ты дышишь с ним, он бьётся с тобой
      (Kuramoto between two organisms) = signature demo + makes baddle feel ALIVE
      (biological time, not a fast machine clock) + measurable (HRV coherence
      before/after = validation, prime directive). The buildable-now core is
      hardware-independent.

- [ ] **Multi-profile cognitive simulation** —
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **G. Video / webcam input** — `getUserMedia({video})` →
      cortical slot [19, 24) (reserved). Brightness / motion / hue / edge
      density → 5-d phases. Webcam tile в Assistant tab (~120px corner).

- [ ] **EN i18n** — Defer до B2C — single-user RU production. Second EN user materializes

- [ ] **/no_think** — On для Qwen3. Switch к non-thinking model

- [ ] **Непрерывный ввод** — Без enter

- [ ] **Озвучка** — Wave to speech

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [-] **N>3 body phases expansion** — blocked: hardware. body[3]
      (breath/hr/typing) → 5-10. Real Polar adds RSA peak / micro-rest /
      sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

- [-] **Posterior real-data calibration** — 1-2 weeks daily use needed

- [-] **HRV breath_phase noisy при real Polar** — alternative peak detection

- [-] **Long-run drift validation** — 30-60min automated с metrics

- [-] **F. Real Polar BLE** (~3-4ч, blocked: hardware) — Web Bluetooth
      page, RR intervals → `POST /api/sensor/hrv`, body[1] hr_phase
      real-time. Requires Polar device + permissions UX.

- [-] **Char-level encoder ST cutover** — primitive shipped (`core/char_encoder.py`).
      Cutover gated на substrate's accumulated corpus: rank-correlation > 0.7
      vs ST on probe set (tens of thousands chars от daily use). Then `git rm`
      ST, switch consumers к `rt.char_encoder.embed()` per direct-rewrite rule. char_encoder cos-similarity rank-correlates с ST > 0.7 на probe set.