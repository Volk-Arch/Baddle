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

- [x] **Char-level encoder — ST cutover RESOLVED (2026-05-25)** → fork **B** + extended.
      Measured: char-level recall is topic-blind (separation ~0.03 cold / ~0.04 warmed;
      a word-wave DFT prototype was WORSE) — form, not meaning. So the semantic role
      stays an embedder; char keeps the wave/cortex home. The semantic role moved OFF
      the hardcoded sentence-transformer MiniLM onto a pluggable backend: `APIEmbedder`
      (OpenAI /v1/embeddings — LM Studio's Nomic MoE 768-d, sep ~0.34), selectable via
      BADDLE_TEXT_ENCODER=api or Settings; default boots Nomic. char got a REAL job —
      live typing → cortical field → felt-cone pre-tuning (cortical→substrate tone:
      engagement/openness). See docs/encoders-pipeline.md. Auto-cutover (A) killed by data.

## Architecture / integrity (2026-05-25 audit)

- [x] **#1 Autonomic scaffold** — DONE. `process/autonomic.py`: a Drive registry +
      `run_autonomic(rt)` owns the policy in ONE place (presence pause + the System-2
      LLM arbiter: `_llm_active` + `should_defer_llm` computed once, applied via
      `Drive.needs_llm`). Lifted the copy-pasted gate out of scout / idea_pool /
      reflect_4f / reflect_habits (maybe_bridge keeps its own — standalone-callable).
      Per-loop cooldowns stay (stamp-on-success). Tick readable; net −17 LOC.
- [x] **gap A LLM arbiter** — folded into #1 (single arbitration point in run_autonomic).
- [-] **gap B observable→influence audit** — DONE (decision). Felt-coupling is complete
      for the fast signals: divergence + **fragility** «хрупко» → converge_K
      (converge_reason), cortical-tone → converge/perturb, PE-interventions, goal-mood,
      sensors (HRV/audio Path A/B). Correctly DISPLAY-ONLY: spectral/resonance +
      attribution (analysis views), bio_rhythm/autonomic_tone (expressed projections),
      **capacity_forecast** (about the USER; user-capacity reaction was declined — voice
      is a separate later step, not felt-coupling). One open COUPLE candidate:
      **long_period_observer `variance_shrink`** (baddle's OWN week-scale rigidity) →
      gentle perturb_K (re-open) — slow-timescale sibling of fragility→converge.
      Deferred (week-scale → not live-verifiable in a session).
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
- [x] **Seam #2 body↔cortex two-way** — DONE. Cortex was semi-detached (text/audio/time
      channels, not body). Now body[3] feeds the reserved cortical channels [8,11) each
      tick (perceive the body); with cortical-tone (cortex coherence → body K) the loop
      is two-way → 3 branches converge in the one N=64 resonator. Live-verified.
- [-] **Seam #1 text-resonance rides the external embedder** — `circular_similarity` runs
      on phases that are a PROJECTION of the embedder's semantics; pure char-resonance is
      topic-blind (measured). So «wave memory» for TEXT is semantic-similarity in phase
      clothing. Fix = word-level self-grown encoder (already a roadmap item) OR just name
      it semantic. Decide intent.
- [x] **ROOT — user push = surprise → chem (active inference)** — DONE v1. The meta-fix
      behind the seams (Igor: every bolt-on temptation = a missing emergent mechanism).
      `_absorb_input_surprise`: a committed message is a FORCE — surprise = phase_proximity
      distance of its phase sig from a running input-expectation (minimal predict-input) →
      `perturb_chem` ∝ surprise → chemistry rattled, then resettles by own dynamics
      (valence/balance = own ΔF). Expectation habituates (learns the «weather»). No magic
      push (annealing; magnitude = measured surprise). Realises prime-directive
      d(prediction, user_action) on the chem side. Live: novel→0.205, repeats→0.177→0.151.
      **v1 caveats — now both RESOLVED:** zero-mean annealing → directional surprise→NE/ACh
      + signed valence (V3 arc, below); one flat EMA → state-conditional predict-input (below).
- [x] **Seam #3 conversation moves the chemistry** — addressed by the ROOT (input side).
      The LLM-RESPONSE→wave side stays principled-slow (Hebbian/posteriors/goal-outcomes,
      principle #5) — the response is the substrate's OWN, not a force, so it isn't
      surprise-shoved. Per-turn reward stays OFF (would fight #5).
- [-] **Seam #4 diffusion/subtractive paradigm = mostly aspirational** — «substrate as a
      generative model in phase space» has ONE realized piece (subtractive cortical).
      Decide: build the next pieces, or treat diffusion as a framing metaphor.

### V3 «user push» directional arc — SHIPPED (2026-05-25, production)
The ROOT's directional upgrade Igor chose («полноценно, продакшен»):
- [x] **Chunk 1 — directional chemistry** (`core/appraisal.py`): surprise → NE(aperture)+
      ACh(plasticity) arousal (Yu-Dayan) + signed valence = own ΔF (Friston) + Yerkes-Dodson
      inverted-U cold-start. Replaces the v1 zero-mean annealing.
- [x] **Chunk 2 — identity channel** (`core/stylometry.py`): stylometry (length/punct/case/
      word-shape/lang/expressiveness) ⊕ typing CADENCE (client mean/std/CV, privacy) = the
      «hand». form_distance (euclidean) from the habitual signature → form-surprise → running
      unfamiliarity. char's WHO job (semantic = WHAT). char.embed alone is person-blind.
- [x] **Chunk 3 — recognition voice**: unfamiliarity ≥ 0.2 → build_state_prefix «непривычно»
      clause (substrate gently asks «это точно ты?» FROM felt unease) + UI chip. Live demo
      works: habituate a hand → a different style+cadence → «◊ не узнаю почерк · это точно ты?».
Tunable: form-surprise tops ~0.23 for a same-language hand (threshold 0.2). Future: per-profile
identity (multi-user); arousal felt per-event (NE) like valence now is; the Friston ΔF term felt
on a warm substrate.

### State-conditional predict-input — DONE (active-inference deepening)
The ROOT's «one flat EMA» caveat resolved. Surprise is now a prediction error computed
under the substrate's current PRECISION (Q-factor), not against a single unconditional
expectation:
- [x] **Two predictors** (`runtime._absorb_input_surprise`): the slow «weather» baseline
      (`_input_expectation`, α=0.9) + a NEW fast «current thread» (`_context_expectation`,
      α=0.5). Both habituate; seeded together on the first input.
- [x] **Precision weight** (`core.appraisal.precision_weighted_surprise`): `prox = focus·
      prox_context + (1−focus)·prox_global`, focus = `q_factor` read BEFORE the arousal bump
      (no tight one-tick feedback). Focused (high Q) → trusts the sharp local predictor → a
      topic JUMP rattles it; cold/open (Q≈0) → falls back to the broad baseline → hard to
      surprise. Cold-start native: «мы только познакомились → трудно удивить».
- [x] **Felt + shown**: snapshot `input_surprise` now carries focus/prox_global/prox_context;
      a `#surprise-chip` speaks ONLY when focused — «в одной нити · предугадал» (on-thread) vs
      «был сосредоточен — смена темы встряхнула» (jump). Existing 4 surprise tests stay green
      (Q=0 cold = prior behaviour). Tunable: chip thresholds (focus≥0.25, jolt>0.45 / <0.2).
      Future: state-conditional could also key the EMA by mode/named_state, not just precision.

### Push made felt — DONE (directional valence reaches the felt range)
The «signed» half of the appraisal was invisible: peak Yerkes-Dodson valence (0.06) sat below
the affect observability floor, so being moved pleasantly vs unpleasantly never coloured the
substrate. The whole felt/observable chain was already wired (valence ≡ aux[0] → avatar cone
saturation + `russell_emotion` label in the LLM prefix + `autonomous_life.russell`) — only the
magnitude was too small. Fix = principled calibration, not a new surface:
- [x] **Anchor** (`core.projections.RUSSELL_FELT_FLOOR` = 0.15, promoted from a literal):
      `core.appraisal.VALENCE_YD_WEIGHT` 0.06 → **0.15**, so a push at the YD optimum (peak=1.0)
      exactly reaches the floor → felt; overwhelm (YD<0) crosses into felt unease. A test asserts
      the two stay linked (`VALENCE_YD_WEIGHT >= RUSSELL_FELT_FLOOR`) — single source of truth
      without a runtime import. NOT a magic number (the AVOID-list kind) — it's coupled to the
      observability floor.
- [x] **Live-verified** (:5055, wave_only): an engaged conversation lifts aux[0] 0 → ~0.2
      (russell mag 0.105 → 0.30, label «нейтрально» → «восторг»), then **plateaus — decay
      balances the nudges, no runaway** (no acute/mood split needed). Overwhelm→negative is
      unit-tested (`_appraise_and_apply(0.95)` → aux[0]<0); not reproducible live because text on
      a warm context-EMA rarely exceeds surprise 0.6. 449 tests green.
- [-] Arousal (NE) still moves little per-event (felt continuously via aperture→sampling, not
      per-push in the biology band). Left as-is — the chosen gap was the signed valence.