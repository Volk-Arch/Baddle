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

- [ ] **(III) Subvocal echo** — alternative / additional path: phonemise top-K
      RAG node texts, mix-in к cortical phonemic input as a fainter overlay.
      Substrate hears «echo of related concepts» as form, not as separate
      concept channel. Smaller chunk; risks saturating phonemic if not
      attenuated. Parked — (II) shipped the binding through dedicated slots
      first; (III) would be a complementary form-level resonance.

- [-] **Self-ingest** — Загрузить документацию

- [ ] **Multi-profile cognitive simulation** —
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

- [-] **N>3 body phases — deferred (hardware-gated).** Now `body[3]` = breath · hr · typing.
      **What it was in V1:** cross-time STDP coupling — asymmetric W with Dale's-law sign columns —
      that learned the TEMPORAL DIRECTION among rhythms («breath leads hr» vs the reverse). V2's
      symmetric K can't represent that (`cos` is even → coupling is symmetric), so the capability
      was lost in the rewrite. **Why expand:** N=5-10 (real Polar RSA-peak / micro-rest / sleep
      cycle + a GSR sensor) would give (a) a richer MEASURED body model and (b) re-unlock asymmetric
      K. **Blocked:** needs the extra biosensors (hardware), and the felt-behaviour payoff is
      unverified. Kept as a genuine architectural direction, not a priority.

- [ ] **Episodic memory polish.** After todo-29 fixed the wave_walk shape gate (was rejecting all
      64-d snapshots silently) and the split_sentences min_chars (was dropping short utterances),
      recall actually works end-to-end. Remaining UX-side: surface state-resonance в the UI
      spontaneously («это напоминает, когда ты…») · add timewave к `_state_phase_signature` (V1
      time-binding → «состояние В ЭТО время») · richer RU date NL в `_parse_time_filter` (now only
      утро/вечер/…/сегодня/вчера) · localize `named_state` for RU display (flow → поток).

---

> **Architecture / integrity items + paradigm seams** moved к
> [docs/architectural-directions.md](../docs/architectural-directions.md) —
> open long-arc directions (wave_walk → cortex resonance, 5HT-modulated
> threshold, chem-derived emission floor, scout→wave, V1 audit, etc.) plus
> known-cost deferred items (god-objects, gap C, gap D, gap E remaining) and
> the audit history (gap E closed × 4, primitive-integrity sweep done).
> Roadmap keeps tactical TODOs only.