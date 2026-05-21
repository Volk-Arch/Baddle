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

- [ ] **UI cards в стиле V1 / Slack-треды** (Igor pt #2) — **branch + resonance
      + threads Phase A DONE**: «↳» ветвь (`branched_from` + тредированный ответ);
      «◊» резонансные ноды → продолжить; «🧵N» → модалка треда (lineage по
      branched_from, depth-отступы). `branch_from_card`/`card_resonance`/
      `card_thread`; `/api/card/{branch,resonance,thread}` + `/api/threads/edges`.
      text-dedup ✓. **Треды фазами A✅·B✅·C✅:** B = thread-scoped LLM-контекст
      (`thread_history` lineage → `rt.chat(history_override)` + автоколлапс через
      `_summarize_turns`); C = wave-focus spotlight (`focus_thread` → гасит
      глобальный RAG+волну для тред-ответа, опора только на тред; на уровне
      ретрива, состояние субстрата не трогается). Осталось только: mode-dropdown,
      визуальный polish. Дизайн — `card-branching-design.md` (концепт) + memory
      `project_card_branching_20260521`.

- [x] **transfer/analogies — DONE (v2 «камертон»)** — one tuning-fork engine
      (`process/analogy.py`): forks = the user's OWN well-known nodes whose
      phase portrait reproduces a target (resonance × familiarity, no chem-blend,
      no 16-question library). 3 surfaces: **Voice** (`/api/analogy` + modal +
      per-reply 🎚 chat rephrase, auto/manual anchor) · **Probe** (`maybe_probe`
      reaches out on a deficit family → 🎚 камертон in the feed) · **internal
      Bridge** (`maybe_bridge` on divergence-stuck → analogy_bridge graph node,
      never user-facing). Open tuning: phase resonance is coarse on 8-d — kept
      pure-phase (the v2 criterion); revisit only if ordering hurts.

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

- [ ] **[card-branching-design.md](card-branching-design.md)** — v1 UI spec + если без reply смотреть что срезонировало, есть ли такие графы, предложить продолжить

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