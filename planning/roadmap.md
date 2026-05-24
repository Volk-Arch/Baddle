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

- [ ] **Multi-profile cognitive simulation** —
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **G. Video / webcam input** — `getUserMedia({video})` →
      cortical slot [19, 24) (reserved). Brightness / motion / hue / edge
      density → 5-d phases. Webcam tile в Assistant tab (~120px corner).

- [ ] **EN i18n** — Defer до B2C — single-user RU production. Second EN user materializes

- [ ] **/no_think** — on by default (`LLMConfig.no_think=True` → `/no_think`
      директива) + stray `<think>…</think>` теперь чистятся на пути чата
      (2026-05-24, `_strip_think`). Осталось опционально: рантайм-тумблер /
      переключение самой модели.

- [ ] **Непрерывный ввод** — Без enter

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

- [ ] **Вычистить промпты** — Упростить. Сделано 2026-05-24: self_frame чата
      теперь позитив-онли — убраны само-подрывные негативы («не играй помощника /
      не называй себя Baddle / не упоминай служебные термины / без названий осей»),
      которые сами и ВВОДИЛИ эти концепты (Igor). LLM отвечает от себя, состояние
      управляет КАК, команды — остальным. Осталось: те же «не упоминай служебный
      контекст» в `modes.py` _FINALIZE_PROMPTS (другая категория — защита от утечки
      механизма, трогать аккуратно) + общая ревизия.

- [ ] **Режимы** — Не протаскивать состояние (усталость итп) в режимные запросы. Подумать.

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

- [ ] **Код** — Самоописывающийся код

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [-] **N>3 body phases expansion** — blocked: hardware. body[3]
      (breath/hr/typing) → 5-10. Real Polar adds RSA peak / micro-rest /
      sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

- [-] **Хрупкость** — Этапы 1-4 сделаны 2026-05-24: индекс = critical slowing down
      (AC + дисперсия + время восстановления, согласованно по осям, observe);
      голос ОТ baddle в state-prefix; робастный acceleration-aware предиктор в
      capacity_forecast; и **действие** — при band «хрупко» собственный `converge_K`
      субстрата срабатывает раньше и мягче (само-восстановление, НЕ тише голос —
      feedback_self_recovery_anticipatory). Консервативно: только сильная band,
      gentler magnitude. memory: project_fragility_index_20260524 (из resist.txt).
      Остаётся только калибровка порогов на реальном использовании.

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