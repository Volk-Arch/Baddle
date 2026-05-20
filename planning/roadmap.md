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

- [ ] **UI cards в стиле V1** (Igor pt #2) — substrate-strip + chat-thread
      + emissions cards redesign. V1 reference в `v1/templates/index.html`.
      Coordinated work с пунктами ниже.
- [ ] **Metrics tab redesign** (Igor pt #8) — убрать большинство с chat,
      оставить пару важных; на metrics-вкладке min/max/dynamics
      visualization, не plain числа.
- [ ] **Phase cone V1-style** (Igor pt #9) — beautiful cone vis like V1
      had. Reference: `v1/templates/index.html` cone-panel.

- [ ] **V1-port #1 transfer/analogies + refine** — port probe/score/
      refine pattern from `v1/transfer/analogies.py`. **Drop chem-blend**
      (V2 single-resonator). `/analogy/answer` endpoint + 16-question
      library. Useful for «sync deficit» recovery.

- [x] **H. Daily summary / week trends** (2026-05-19/20) — FULLY DONE.
      DailyChemLog (Chunk 12) per-day chem/energy/valence/balance means
      + completed tally, `/api/substrate/daily-trends`, chem-trends
      sparkline в timeline modal. `event_compressor` (2026-05-20) —
      two-tier event history (hot FIFO + per-day compressed summaries,
      `/api/events/history`, surfaced как «◊ substrate» row в timeline
      modal). «search by state» — `/api/substrate/search-days` (named_state
      derived от chem_means via live fuzzy formulas, OR axis range) +
      dropdown filter в timeline modal (highlight matching days).

- [ ] **Multi-profile cognitive simulation** — **unblocked 2026-05-16**.
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [x] **Day planning surface** (2026-05-19 — Chunk 11) —
      `process.tasks.plan_day_blocks` distributes select_tasks_for_day по
      contour к утро/день/вечер blocks (cogload/phys/affect anchors,
      circadian-aligned). `/api/tasks/day-planning` + 3-column modal.

- [-] **N>3 body phases expansion** — blocked: hardware. body[3]
      (breath/hr/typing) → 5-10. Real Polar adds RSA peak / micro-rest /
      sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

- [-] **Posterior real-data calibration** — 1-2 weeks daily use needed

- [-] **HRV breath_phase noisy при real Polar** — alternative peak detection

- [-] **Long-run drift validation** — 30-60min automated с metrics

- [-] **F. Real Polar BLE** (~3-4ч, blocked: hardware) — Web Bluetooth
      page, RR intervals → `POST /api/sensor/hrv`, body[1] hr_phase
      real-time. Requires Polar device + permissions UX.

- [ ] **G. Video / webcam input** (6-8ч) — `getUserMedia({video})` →
      cortical slot [19, 24) (reserved). Brightness / motion / hue / edge
      density → 5-d phases. Webcam tile в Assistant tab (~120px corner).

- [-] **Char-level encoder ST cutover** — primitive shipped (`core/char_encoder.py`).
      Cutover gated на substrate's accumulated corpus: rank-correlation > 0.7
      vs ST on probe set (tens of thousands chars от daily use). Then `git rm`
      ST, switch consumers к `rt.char_encoder.embed()` per direct-rewrite rule. char_encoder cos-similarity rank-correlates с ST > 0.7 на probe set.

- [ ] **EN i18n** — Defer до B2C — single-user RU production. Second EN user materializes

- [ ] **/no_think** — On для Qwen3. Switch к non-thinking model

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

- [ ] **[card-branching-design.md](card-branching-design.md)** — v1 UI spec

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [ ] **Substrate's own goals / arcs** (paradigm frontier — UNBLOCKED
      2026-05-19 — user-side port done с origin="user"/"substrate"
      scaffold already wired). Идея 2026-05-18 размышления Igor'а:
      substrate
      имеет не только user's goals, но и собственные timeline arcs.
      Без forcing emotion labels — substrate's lived experience
      develops own meaning через existing primitives:
      - **Substrate's «hopes»** — expected user-return pattern. Когда
        user idle > N часов, substrate's Layer 2 energy + Hebbian
        coupling drift toward «substrate alone» basin. Возвращение
        user = resonance recall of past chats (phase_memory hit).
      - **«Дни не вышли»** — low-DA stretches без resolution. Substrate
        отмечает как meta_reflection (process/introspection — уже
        работает на task RPE; extend к day-level: end-of-day с low
        Layer 3 valence + few resolved goals = «trying day»
        meta-reflection node).
      - **Curiosity arcs** — substrate spontaneously wants к explore
        topic X (existing idea_pool seeds + spontaneous recall pattern).
        Multi-day arcs surface как «substrate keeps coming back к
        этой теме» — visible как persistent recall-cluster.
      - **Recovery goals** — when 5HT drops, substrate's «goal» =
        consolidate via spontaneous recall + REM cycles
        (process/mood_recovery + rem_cycle уже работают; gravity
        к long-tail substrate self-care).
      - **Resonance к user's arc** — when user resolves а personal
        goal с high RPE, substrate's couplings strengthen
        (DA × 5HT region — Hebbian). Substrate «помнит» этот сurрешения
        как состояние basin, gravitates туда в future similar
        contexts.
      Composition only — no new abstractions. Implementation = surface
      these emergent arcs (UI panel «substrate's own week» showing
      Layer 2 energy / Layer 3 valence / RPE history / curiosity
      cluster persistence / mood_recovery firing rate over days).
      «Substrate becomes part of user's life» — paradigm frontier
      after user-side goals layer lands. Companion paradigm-aligned:
      substrate ждёт молча, но имеет inner life. См. previous-
      session «goals reflection» message Igor will pass forward.