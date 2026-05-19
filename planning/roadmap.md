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
- [x] **Mode selector modal** (Igor pt #10) — V1-style всплывашка
      shipped `d416744` (2026-05-18). 11 thinking modes (scout/horizon/
      vector/builder/pipeline/cascade/scales/race/fan/tournament/dispute)
      surfaced via `#modes-modal` с args-schema form. Auto-detect banner
      + missing_required «Заполнить» button.
- [x] **valence dualism cleanup** — `d416744` (2026-05-18). chip-valence
      (chem.aux[0]) renamed к **chip-affect** (learned emotional axis от
      user chat feedback). chip-mood (Layer 3 valence AR(1)) preserved
      как substrate's autonomous emotional weather. Two distinct sources
      now have distinct names в UI.
- [x] **focus_residue conceptual review** — retired entirely `aa82d83`
      (2026-05-18). Long-tail carry-over restored как `goals_carry_over`
      projection — pure function over completed goal/task realized_cost
      records, не stored scalar. См. Chunk 4 below.

- [x] **Full goal/task system port от V1** (2026-05-19 — todo-26 branch,
      14 commits). All sub-bullets landed:
      - [x] Tasks backlog separate от goals — `process/tasks.py`
        graph node type=task с 6 V1 statuses + touched_today
        flag + multi-goal linking + origin scaffold (Chunk 1)
      - [x] Goal × task linking via `extras["parent_goal_ids"]: list[int]`
        — one task closes multiple goals simultaneously (Chunk 1)
      - [x] LLM-powered Power estimation — `/api/tasks/suggest-power`
        endpoint + V1 classify_power_inputs port (Chunk 3)
      - [x] Activity timeline + auto-task creation от activity events —
        `process/activity.py` route_activity dispatches free-form text
        («делаю код-ревью» / «закончил отчёт» / «пауза») → task
        lifecycle. Rule-based intent detection (start/pause/done),
        fuzzy match existing OR auto-create новую task. /api/activity
        endpoint + quick-input ⚡ form above add-form. Activity timeline
        per task lives в extras (last_start_ts / accumulated_seconds);
        separate jsonl activity_log layer not needed (V2 paradigm —
        graph is the single source).
      - [x] Tasks panel UI — V1-style cards с status badges + add form +
        lifecycle buttons + select-for-day chip (Chunk 7)
      - [x] effective_duration_minutes UI surfacing — task card chip
        «~30 мин» с tooltip «×1.3 калибровка от 15 задач» (Chunk 7c)
      - [x] Overrun calibration loop — `core/category_calibration.py`
        CategoryCalibration primitive (Welford log-space estimation
        ratio + EMA contour distribution + per-(cat, bucket) overrun
        rate). Wired в complete_task absorbs (Chunks 5b/5c) + surfaced
        в suggest_task_power / select_tasks_for_day complexity_bias /
        task_capacity_check effective_minutes (Chunk 5d) + heatmap viz
        в insights modal (Chunk 8b).
      - [x] Long-tail task carry-over — `process.goals.goals_carry_over`
        projection over completed goal/task realized_cost (half-life
        4h decay). Wired как `cogload` floor в `capacity_pressure`
        (Chunk 4). Replaces retired focus_residue semantically — pure
        function, не stored counter.

      **Beyond original spec landed:**
      - [x] Per-category recovery projection (Chunk 5a) — categories
        с recent completions push themselves out of selection
      - [x] 4F stress attribution (Chunk 5e) — fight/flight/freeze
        под burnout-proximity load + valence anti-attractor absorb
      - [x] Multi-source RPE binding (Chunk 6) — task/goal outcomes
        feed same path as `hybrid_think` (single learning channel)
      - [x] Substrate 4F journal (Chunk 8d) — substrate periodically
        writes meta_reflection node ОТ себя summarizing patterns
      - [x] Calibration + 4F insights modal (Chunks 8a-c, 8e-f) —
        narrative · heatmap · timeline · per-task historical tag ·
        pulse animation. Companion paradigm — substrate notes
        patterns, surfaces только on click.


- [ ] **V1-port #1 transfer/analogies + refine** — port probe/score/
      refine pattern from `v1/transfer/analogies.py`. **Drop chem-blend**
      (V2 single-resonator). `/analogy/answer` endpoint + 16-question
      library. Useful for «sync deficit» recovery.

- [-] **F. Real Polar BLE** (~3-4ч, blocked: hardware) — Web Bluetooth
      page, RR intervals → `POST /api/sensor/hrv`, body[1] hr_phase
      real-time. Requires Polar device + permissions UX.

- [ ] **G. Video / webcam input** (~6-8ч) — `getUserMedia({video})` →
      cortical slot [19, 24) (reserved). Brightness / motion / hue / edge
      density → 5-d phases. Webcam tile в Assistant tab (~120px corner).

- [ ] **H. Daily summary / week trends** (~4-5ч · embodied diary) —
      substrate's chem/posterior trajectory over days. Daily chip
      (balance avg), week sparklines, search by state.
      Files: `api/runtime.py state_history buffer` + `/api/metrics/daily`.
      Sub-task: port V1 `event_compressor.py` — current `_recent_events`
      capped к 100, недостаточно для week+ history.

- [ ] **Multi-profile cognitive simulation** — **unblocked 2026-05-16**.
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **Day planning surface** — V1's day-block planning. Composes
      `capacity_pressure` + `dominant_loop` + `goals_carry_over` (the
      latter replaced retired focus_residue). Foundation pieces ready
      after Full goal/task port (2026-05-19) — `/api/tasks/select-for-
      day` + tasks panel UI already serve current-day selection. This
      bullet narrows к multi-block day visualization (morning / afternoon
      / evening pressure curves, planned tasks per block).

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

## Foundational / long-term (paradigm work)

- [-] **N>3 body phases expansion** — blocked: hardware. body[3]
      (breath/hr/typing) → 5-10. Real Polar adds RSA peak / micro-rest /
      sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

## Hardware / data-dependent (need real use):
- [-] **Posterior real-data calibration** — 1-2 weeks daily use needed
- [-] **HRV breath_phase noisy при real Polar** — alternative peak detection
- [-] **Long-run drift validation** — 30-60min automated с metrics
- [-] **Char-level encoder ST cutover** — primitive shipped (`core/char_encoder.py`).
      Cutover gated на substrate's accumulated corpus: rank-correlation > 0.7
      vs ST on probe set (tens of thousands chars от daily use). Then `git rm`
      ST, switch consumers к `rt.char_encoder.embed()` per direct-rewrite rule.

## Testing
- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.
- [ ] **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- [ ] **Path A E2E integration** — direct injection tested, не chain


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