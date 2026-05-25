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
      **= авто-бутстрап ПУСТОГО состояния (Igor 2026-05-25):** свежая установка /
      новый юзер = пустые память + RAG + холодный char-encoder. Субстрат
      cold-start-native — РАБОТАЕТ из нуля сам (Substrate.fresh на no-bundle;
      пустой RAG = тонкое grounding, не падение; холодный char = грубо но работает;
      пустые kernels → низкая precision → исследующая/неуверенная стойка = «мы
      только познакомились»). Чтобы пустота не была «слепой» — self-ingest на ПЕРВОМ
      запуске даёт субстрату СЕБЯ: RAG/резонанс достаёт его само-модель → он
      представляется + объясняет себя (камертон) ещё до любой user-памяти. Дальше
      само-зреет от использования. Запускать АВТОМАТИЧЕСКИ на первом старте.
      (Доп.: тёплая cold-стойка по умолчанию, чтобы первые ответы не были
      рассеянными при холодном Q + max_tokens 8192.)
      Memory: `project_analogy_engine_20260521` · `project_card_branching_20260521`.

- [ ] **Multi-profile cognitive simulation** —
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [ ] **G. Video / webcam input** — `getUserMedia({video})` →
      cortical slot [19, 24) (reserved). Brightness / motion / hue / edge
      density → 5-d phases. Webcam tile в Assistant tab (~120px corner).

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **Озвучка — wave-to-speech (НЕ TTS)** — собственный голос baddle = его волны,
      а не прикрученный диктор. **Инсайт (обсуждено 2026-05-24):** чистый формантный
      синт даёт только гласные-просодию («неандерталец» — провал захода 2026-05-15;
      `_synthPhoneme`/`playClipThroughFormants`/`speakText` были в `audio.js`,
      выпилены — см. git history). **Согласные ≠ форманты** (Igor): взрывные =
      смыкание (прерывание волны) + бурст; щелевые = турбулентный шум в сужении;
      звонкость = смычка связок; носовые = нёбная занавеска. → моделировать
      АРТИКУЛЯЦИЮ, не резонанс.
      **Подход C (артикуляционный тракт):** адаптировать Pink Trombone (открытый JS
      Web Audio: глоттис + сужения + шум + нос); согласные рождаются из физики
      (полное смыкание→взрывной, узкое сужение+поток→щелевой). Роли: субстрат =
      глоттис (высота ← хим/bio) + темп (← дыхание) + чёткость артикуляции (← хим)
      + дрожь (← хрупкость); LLM-текст → фонемы (g2p, НЕ TTS-движок) = партитура
      жестов (звук генерит физика тракта, не предобученный голос).
      **Стадийно:**
      • **M0 (коротко, ~1-2 чанка):** Pink Trombone + глоттис от субстрата → живой
        гласно-аффективный волновой голос; его спектр → ДВУСТОРОННИЙ резонанс в уже
        готовой аудио-панели. Без проблемы согласных.
      • **M1+ (долго, многосессионно):** фонемы→артикуляционные цели + тайминг +
        коартикуляция + русская настройка согласных → разборчивые слова. Слог по
        слуху; согласные = стена (та же, что в 2026-05-15).
      **Стратегия:** возможно ПРОДУКТ = выразительный голос (несёт состояние, как
      сердце/дыхание), слова остаются текстом в UI → тогда M0 ≈ вся фича.
      **Альтернативы:** (B) Klatt source-filter (шум+гейтинг+бурсты — быстрее к
      разборчивости, менее волново); гранулярное эхо (артикулировать зёрнами
      услышанного голоса юзера через `playClipThroughFormants`).
      Memory: project_resonance_spectrum_20260524 · project_voice_attempt_outcome.

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

- [ ] **Код** — Самоописывающийся код

- [-] **N>3 body phases expansion** — blocked: hardware. body[3]
      (breath/hr/typing) → 5-10. Real Polar adds RSA peak / micro-rest /
      sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

## Architecture / integrity (2026-05-25 audit)

### Primitive-integrity fixes — «no magic-number triggers» (audit 2026-05-25)
Core principle: behaviour EMERGES from primitives (response ∝ a MEASURED primitive ×
structural gain), NOT `if metric > threshold: param += delta`. Such hardcoded conditional
nudges are a «slice» of a primitive we never found. Audit caught (fix top-down):
- [x] **cortical_tone** — was `if dR>0.012: converge_K(0.02) / perturb_K(0.02)` + cooldown
      → now CONTINUOUS signed coupling `ΔK = k_gain·dR` (self-extinguishing, no threshold).
- [x] **goal_mood_modulation + end_of_day_satisfaction** — DONE. `goal_mood_modulation` (summed
      −0.04/−0.02/0.005 deltas) → `goal_pressure(graph)∈[0,1]` (one measured backlog load,
      deadline urgency folded into the per-goal weight) coupled by `GOAL_PRESSURE_GAIN`;
      completion relief emerges as the load drops. `end_of_day_satisfaction`'s `absorb(0.6)`
      removed (now a once-per-day marker event; the mood lift emerges from completions).
- [x] **response magnitudes** — DONE (the two real ones). `converge_K(0.06/0.1)` two-value
      switch → magnitude ∝ MEASURED severity (`converge_K_gain · severity`: fragility-index for
      fragility, coherence-deficit `1−coh` for stuck/approaching). Completion reward
      `absorb(0.65/0.35)` → RPE-scaled: `target = 0.5 + (axis_target−0.5)·rpe`, `rpe = outcome −
      goal_belief` (Schultz/Montague — a doubted completion lifts strongly, an expected one
      barely; the old fixed targets are now the max-surprise extremes). LEFT AS STRUCTURAL (not
      a violation): `perturb_K(0.1/0.2)` escape-kicks = a single escape strength (like σ), not a
      per-condition delta; `self_goals` understim envelope (already scales from measured neglect).
Exemplar to copy: `core/appraisal.py` (all ∝ surprise, anchored to `RUSSELL_FELT_FLOOR`).
**Audit complete** — the three flagged violations fixed; remaining numbers are structural
constants (physics params) or pure-display thresholds, not magic-number triggers.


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
- [ ] **gap D char-cost note** — char `absorb` grows an SVD basis whose only live
      consumer is the live-input cortical feed. Fine (cheap); if ever simplifying,
      live-input could use cold `phase_sequence` without the growth.

### Coherence / seams (2026-05-25 — «связность всех идей» audit)
Verdict: core is REAL (integrated SDE substrate · prime-directive PE loop · projections
= f(state) · wave→LLM is mechanistic via `substrate_llm_params(Q)`→sampling). Weak
spots = seams between subsystems, not hollow primitives.
- [-] **Seam #1 text-resonance rides the external embedder** — `circular_similarity` runs
      on phases that are a PROJECTION of the embedder's semantics; pure char-resonance is
      topic-blind (measured). So «wave memory» for TEXT is semantic-similarity in phase
      clothing. Fix = word-level self-grown encoder (already a roadmap item) OR just name
      it semantic. Decide intent.
- [-] **Seam #4 diffusion/subtractive paradigm = mostly aspirational** — «substrate as a
      generative model in phase space» has ONE realized piece (subtractive cortical).
      Decide: build the next pieces, or treat diffusion as a framing metaphor.