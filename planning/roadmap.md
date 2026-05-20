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

- [x] **Metrics redistribution + UI consolidation** (Igor feedback #3 / pt #8
      + follow-ups) — DONE 2026-05-20. Detail: memory
      `project_metrics_redistribution_20260520.md` +
      `project_ui_consolidation_20260520.md`. Что landed:
      - **Metrics**: 12 секций → 3 темы (Время/Тело/Под капотом collapsed) +
        дерево RU/band/spark + группа «Самочувствие» + панель **«Влияние»**
        (driver-строки из формул + couplings). hero-строка отклонена Igor'ом
        → вместо неё **окно изменений** на strip.
      - **Header** = substrate-бар: avatar-glow (клик→Metrics) + named_state +
        смена-состояния инлайн + listening. Большой strip-блок растворён.
      - **Вкладки**: Assistant · Goals · Wave · **Зеркало** (Phase + personality
        radar + neurochem radar) · Metrics · **Журнал** (узнавания + события) ·
        **Settings** (V1-попапы: LLM / Аудио / Состояние).
      - **chat-app layout** (ввод прикреплён к низу, чат на всю высоту).
      - **Task runner V1** (play/pause/next/stop, старт из панели).
      - Wave-quality → Wave. detail-modal удалён. Settings очищен от метрик.
      - **Cones V1-style** (pt #9) — оба конуса (Resonator field + Resonator
        quality) градиент-заливка + glow apex (`_drawResonatorCone`).

- [ ] **UI cards в стиле V1** (Igor pt #2 — хвост) — emissions/chat как
      карточки-bubbles. Header/tabs/task-runner/goals-kinds уже done.
      Остаётся: cards-стиль emissions/chat. Spec: `card-branching-design.md`.
      V1 reference `v1/templates/index.html`.

- [ ] **V1-port #1 transfer/analogies + refine** — port probe/score/
      refine pattern from `v1/transfer/analogies.py`. **Drop chem-blend**
      (V2 single-resonator). `/analogy/answer` endpoint + 16-question
      library. Useful for «sync deficit» recovery.

- [ ] **Multi-profile cognitive simulation** — **unblocked 2026-05-16**.
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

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
      substrate ждёт молча, но имеет inner life.

      **Building blocks NOW available (2026-05-20 — после goal/task port):**
      - `extras["origin"] ∈ {user, substrate}` wired через add_task /
        list_tasks / select_tasks_for_day / task_stats — substrate-origin
        tasks уже НЕ bleed в user surfaces. Substrate's own task =
        `add_task(graph, text, origin="substrate")`, plug-and-play.
      - **goal kinds готовы** — substrate's «recovery goals» = recurring
        kind (process.goals record_instance); substrate's «hopes/arcs» =
        oneshot с origin=substrate. Constraint kind для substrate self-
        limits. Всё в process/goals.py.
      - **RPE machinery** — `_attribute_task_rpe` (multi-source) +
        `goal_mood_modulation` (valence drift от backlog) +
        `maybe_end_of_day_satisfaction` (EOD lift). Substrate's own goal
        outcomes можно прогнать через тот же path.
      - **journals** — `maybe_reflect_on_4f_patterns` +
        `maybe_reflect_on_habits` (process/introspection) — паттерн
        «substrate пишет meta_reflection периодически» готов; extend к
        day-level «дни не вышли» = новый maybe_reflect_on_day(low DA +
        few resolved → trying-day node).
      - **DailyChemLog + event_compressor** — substrate's own week
        trajectory (energy/valence/chem means + event history) уже
        persisted; UI «substrate's own week» panel композится из них.

      **First concrete slice (suggested):** substrate's «дни не вышли»
      day-journal — extend introspection с `maybe_reflect_on_day(rt)`:
      end-of-day gate, if Layer 3 valence low + few goals resolved →
      LLM «что за день» meta_reflection (via=day_journal). Surfaces в
      insights modal narrative section (уже есть для 4f_journal). Mirrors
      maybe_reflect_on_4f_patterns structure exactly. ~1 chunk.