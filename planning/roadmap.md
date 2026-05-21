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

- [ ] **UI cards в стиле V1** (Igor pt #2 — хвост) — emissions/chat как
      карточки-bubbles. Header/tabs/task-runner/goals-kinds уже done.
      Остаётся: cards-стиль emissions/chat. Spec: `card-branching-design.md`.
      V1 reference `v1/templates/index.html`.

- [ ] **V1-port #1 transfer/analogies + refine** — port probe/score/
      refine pattern from `v1/transfer/analogies.py`. **Drop chem-blend**
      (V2 single-resonator). `/analogy/answer` endpoint + 16-question
      library. Useful for «sync deficit» recovery.
      **v2 framing (Igor's insight):** an analogy = a structurally isomorphic
      pattern built from nodes the receiver ALREADY knows well (a tuning fork /
      sympathetic resonance — reproduce the target's phase pattern in a mind
      that lacks its oscillators). So the v2 success criterion is RESONANCE:
      exciting the analogy yields a *similar phase portrait*, not just graph
      similarity. See `project_divergence_convergence_cone.md` (memory).

- [ ] **Multi-profile cognitive simulation** — **unblocked 2026-05-16**.
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **G. Video / webcam input** (6-8ч) — `getUserMedia({video})` →
      cortical slot [19, 24) (reserved). Brightness / motion / hue / edge
      density → 5-d phases. Webcam tile в Assistant tab (~120px corner).

- [ ] **EN i18n** — Defer до B2C — single-user RU production. Second EN user materializes

- [ ] **/no_think** — On для Qwen3. Switch к non-thinking model

- [ ] **Непрерывный ввод** — Без enter

- [ ] **Озвучка** — Wave to speech

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

- [ ] **[card-branching-design.md](card-branching-design.md)** — v1 UI spec + если без reply смотреть что срезонировало, есть ли такие графы, предложить продолжить

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [ ] **Substrate's «own week» panel** — multi-day trajectory viz of baddle's
      energy / valence / self-goals / RPE / mood_recovery over days. Data already
      persisted (DailyChemLog + /api/substrate/daily-trends + change-log) — just a
      viz. (The rest of the «substrate's own goals / arcs» frontier SHIPPED as
      baddle-life slices 1-5: self-goals as drivers · journals · morning/evening
      recap · recovery + curiosity arcs · Hebbian on user-arc resonance.)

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