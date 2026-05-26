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

> ### What shipped in todo-29 (2026-05-26)
> Phonemic switch: text and audio share ONE cochlear path к cortex.
> Substrate now SPEAKS through the same formant synth via `/api/voice/say`.
> Continuation + synthesis verified through phase_memory recall (6/6 + 3/5
> EXACT). See [docs/text-phoneme-channel.md](../docs/text-phoneme-channel.md)
> + [docs/wave-recall-flow.md](../docs/wave-recall-flow.md). Substrate
> amnesia bug fixed (split_sentences min_chars, wave_walk shape gate).
> Voice quality polished по 4 rounds of human-recording diffs.

- [ ] **Phonemic ↔ semantic association (substrate learns кот=кошка)** —
      The natural sequel к the phonemic switch. Phonemic path teaches FORMS
      (кот ≈ код at sim 1.0; кот vs кошка at ~0.16). Human binds these к
      one concept; substrate needs к learn the same association. Two paths:
      - **(II) RAG activations into cortical channel.** On each message,
        beside phonemic phases, also activate cortical units corresponding к
        top-K retrieved RAG nodes. CorticalResonator's STDP ties the phonemic
        pattern к the node activations; over time «кот» and «кошка» evoke
        the same activation cluster. Cleanest path — adds a slot, doesn't
        change semantics. Medium chunk.
      - **(III) Subvocal echo.** On each user-message, take top-K RAG node
        texts, phonemise each, mix-in к the cortical phonemic input as a
        fainter overlay. Substrate hears «echo of related concepts» rather
        than activates concept nodes directly. Smaller chunk; might saturate.
      Parking reason: substrate should learn through life like a person,
      not be preloaded. Active candidate for the next session.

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

## Next-session candidates — «what else like today» (2026-05-25 handoff)
Today's arc was a LENS, not a one-off: **measure the claim · name it honestly · port what V1 lost.**
It produced the magic-number audit (3 fixes), the measured seam verdicts (wave=cosine for text,
wave>cosine for body/time), and the restored V1 episodic memory. There are very likely more such
things. Highest-yield next:

- [ ] **V1 capability audit** (probably the biggest seam). Episodic-memory + asymmetric-K were V1
      capabilities LOST in the V2 rewrite — found only because we went looking. Systematically diff
      `v1/src/` (wave_engine · substrate · process · transfer · sensors) against V2: list what V1 could
      do that V2 can't / does worse, judge each (port · honestly-drop · already-better). Known-lost
      remaining: asymmetric-K / STDP cross-time (N>3, hardware-gated) · n_phases=24 input channels
      cleanly used (V2 now has 21 phonemic + 3 body + 3 time = 27, but the SHAPE — phonemic-as-text
      input — is a re-invention, not V1 parity). Voice — **restored в todo-29** (formant synth +
      `/api/voice/say`); strike from the lost list. Use the litmus: don't dismiss a V1 capability
      without verification (`feedback_v1_port_litmus` · `feedback_dont_dismiss_v1_capability`).

- [ ] **Continue the primitive-integrity sweep.** The 2026-05-25 audit fixed the 3 CLEAR magic-number
      triggers but was time-boxed. Re-sweep deeper: behaviour-gating hardcoded thresholds / cooldowns /
      windows used as DECISIONS (vs structural constants), more summed-delta mood/energy nudges, any
      `if metric>X: param+=Y` outside the audited files. Exemplar to copy: `core/appraisal.py`
      (response ∝ a measured primitive × structural gain).

- [ ] **Episodic memory polish.** After todo-29 fixed the wave_walk shape gate (was rejecting all
      64-d snapshots silently) and the split_sentences min_chars (was dropping short utterances),
      recall actually works end-to-end. Remaining UX-side: surface state-resonance в the UI
      spontaneously («это напоминает, когда ты…») · add timewave к `_state_phase_signature` (V1
      time-binding → «состояние В ЭТО время») · richer RU date NL в `_parse_time_filter` (now only
      утро/вечер/…/сегодня/вчера) · localize `named_state` for RU display (flow → поток).

- [ ] **Honest-naming open decisions**: seam #1 word-level self-grown encoder remains open — the
      todo-29 phonemic switch added a path for substrate к hear FORM natively (no embedder needed
      for cortical input), but MEANING still comes through the embedder (RAG + phase_memory's QR
      projection of Nomic). Pure self-grown semantic representation is still the unanswered piece.
      Seam #4 — a concrete generative-in-phase-space piece, or keep «generative» as framing.
      Both = «make it real or name it».

## Architecture / integrity

- [-] **gap B couple-candidate — `long_period_observer.variance_shrink`** → gentle perturb_K
      (re-open): baddle's OWN week-scale rigidity, the slow-timescale sibling of
      fragility→converge_K. Deferred (week-scale → not live-verifiable in a session).
- [ ] **#2 runtime.py god-object** (3435 LOC) — tick block extracted (#1); further
      extract find_resonant / drafts / sensors. Cosmetic, low priority.
- [ ] **#3 app.py → blueprints** (3179 LOC) — split routes by domain (chat / config /
      sensors / tasks / wave). Mechanical, low risk.
- [ ] **#4 snapshot bolt-ons → DOMAINS** — `runtime.state_snapshot` appends
      capacity_forecast / fragility / cortical_tone after the DOMAINS walk; move them
      into the registry so DOMAINS stays the single source.
- [ ] **gap C embedder health + fallback** — APIEmbedder returns zeros on failure
      (RAG/wave silently degrade). Add an «embedder offline» signal + auto-fallback to
      char when the API is unreachable.

- [ ] **gap E silent-ingest pattern** — todo-29 surfaced two cases где ingest/retrieval
      failed silently (try/except swallowing exceptions): `split_sentences(min_chars=10)`
      dropped short chat inputs; `wave_walk`'s `!= 8` shape gate rejected all 64-d
      snapshots after the dim bump. Both lived undetected for sessions. Audit
      `process/chat.py`, `process/llm_gateway.py`, `process/search_memory.py` для
      try/except blocks that hide actual failures — convert к explicit signals so
      future drift surfaces fast instead of degrading silently к «...тишина...».
- [ ] **gap D char-cost note** — char `absorb` grows an SVD basis whose only live
      consumer is the live-input cortical feed. Fine (cheap); if ever simplifying,
      live-input could use cold `phase_sequence` without the growth.