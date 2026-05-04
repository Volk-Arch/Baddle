# Wave overlay — additive resonator vision

> Spec document. **Не implementation сейчас.** Forward-looking план как Baddle
> может развиваться в сторону true wave-based personal resonator. Origin:
> Igor's conversation 2025-09-XX (`Downloads/resonance.txt`) — original
> conceptual seed что зашит в РГК + PersonalState + sensor stream architecture.
>
> **Ключевой принцип migration:** additive overlay поверх current Baddle, **не**
> rewrite. Phase 1-2 — read-only / non-breaking. Phase 3+ может gradually
> replace дискретные mode-based path'ы wave-derived equivalents после
> validation.

---

## Концепция (recap из beседы)

Память = не storage, а способность резонировать. Резонатор настраивает
свою structure под повторяющийся pattern (Hebbian-канавки), и при подаче
zashum'ленного / partial signal entered в knowledge state без поиска по
БД — через physics свёртки внутренних весов с входной волной.

**Personal layer (40 МБ) vs World knowledge (16 ГБ):**
- World knowledge остаётся в LLM (факты, язык, логика)
- Personal layer = твой резонатор (привычки, ритм, биоритмы)
- Resonator ≠ хранит данные — его структура и есть данные
- Portable через single soul file

Уже implemented в Baddle:
- РГК = пара резонаторов (user + system mirror)
- PersonalState = posterior как Hebbian-канавки (Bayesian update ≡
  «волны интерферирующие конструктивно усиливают друг друга»)
- Sensor stream = unified wave input (HRV / manual / future EEG)
- median_person.json = world prior, personal[] = unique signature
- serialize_user() = почти готовый soul file

**Что не implemented:**
- Wave layer между LLM и user (LLM сейчас primary, resonator side-channel)
- Multi-modal sensors кроме HRV (no EEG/video/audio prosody)
- Queryable resonator state (нет «задать вопрос по юзеру через wave probe»)
- Generic dissonance pattern (14 detectors hand-tuned, не auto-derived от PE)

---

## Архитектурный shift

**Текущая (sidecar resonator):**

```
User msg ─→ LLM ─→ Response
              ↑
   sidechannel: state, capacity, hrv
              ↑
            РГК (резонатор) ← sensors
```

LLM — primary path, резонатор питается метриками + влияет через alerts +
modes. State не condition'ит main prompt directly.

**Целевая (wave-mediated):**

```
User msg + sensors ─→ Encoder ─→ State vector ──┬─→ Update РГК (Hebbian)
                                                 │
                                                 ├─→ Conditioned prompt prefix
                                                 │       │
                                                 │       ↓
                                                 │     LLM (heavy fact tool)
                                                 │       │
                                                 │       ↓
                                                 └─→ Resonance filter ─→ Response
```

State vector — primary signal. LLM — tool вызываемый через wave gating.
Response post-filtered через cone mask.

---

## Идеи

### Группа A — Wave-mediated interaction

**A1. Wave layer между LLM и user.** State vector → prompt prefix template +
sampling params + post-process filter. Prompt structure derived от cone state
+ named_state proximities (continuous blend, не one-of-14 modes). Response
filtered: длина = `f(precision)`, complexity = `f(aperture)`, темп =
`f(frequency_regime)`. ~5-8ч прототип, нужна A/B validation.

**A2. State-conditioned prompt template blending.** Сейчас 14 mode presets,
discrete switch. Wave: вычислить named_state proximities (8-region softmax),
blend prompt prefixes proportionally. Если 70% «creative_calm» + 20%
«overloaded» + 10% «rest» — взвешенный template, не binary mode pick.
~3-4ч если modes уже have parametrized prompts.

**A3. Resonance response filter.** Post-LLM текст разбит на segments,
каждый scored через cone match (длина / complexity / темп). Drop segments
ниже threshold. Эффект: LLM может generate verbose, filter компактирует
по resonance. ~3-4ч.

### Группа B — Multi-modal sensors (Slice 0g extension)

**B1. EEG integration.** Самый прямой match resonator metaphor — EEG
**literally** measures brain waves. Frequency bands: alpha (relaxed),
beta (focused), theta (dreamy), gamma (bound). Mapping в
median_person.json:
```json
"eeg_alpha_power":  {"damping": 0.7, "hyst": 0.4},
"eeg_beta_power":   {"aperture": 0.8, "gain": 0.4},
"eeg_theta_power":  {"plasticity": 0.6},
"eeg_gamma_power":  {"aperture": 0.5, "plasticity": 0.5},
```
Adapter (Muse / OpenBCI BLE) ~5-8ч + железо $200-500.

**B2. Video — facial / gaze / pupil.** Webcam через MediaPipe → micro-
expressions (valence proxy), eye gaze (focus direction), pupil dilation
(arousal/NE), blink rate (cognitive load). Sensor mappings:
```json
"facial_valence":         {"valence": 0.7},
"gaze_focus_score":       {"aperture": 0.5},
"pupil_dilation":         {"aperture": 0.6},
"blink_rate_volatility":  {"plasticity": 0.4, "aperture": 0.3},
```
~5-10ч pipeline. Privacy: local-only, не leaves device.

**B3. Audio — voice prosody.** Microphone → librosa real-time → speech
rate, pitch variance, voice energy, pause density:
```json
"speech_rate":          {"aperture": 0.5},
"pitch_volatility":     {"valence": 0.5},
"voice_energy":         {"gain": 0.4},
"pause_density":        {"plasticity": 0.4},
```
~5-8ч. Less invasive чем video.

**Architectural simplicity:** все три — **zero new code paths**. Sensor
stream + median_person.json + update_personal pipeline уже universal.
Adding modality = adapter + JSON entries. Slice 0g pattern designed for
this; extending matches existing investment.

### Группа C — Queryable wave хранилище (новая для Baddle)

**Это самая концептуально сильная часть.** Сейчас Baddle хранит graph
nodes (text + embedding), и query через graph traversal / similarity
search. Wave хранилище означает: **подать probe wave, прочитать
resonance pattern**.

**C1. Resonance-based associative recall.** Вместо graph traversal по
edges — retrieve memory через resonance similarity. Probe = current
state vector. Return = past nodes что resonate strongly (cosine /
inner product над state vectors сохранённых action nodes). Уже
частично есть в `state_walk`, но не explicit как resonance retrieval
API.
- Endpoint: `POST /resonator/recall` body: `{state_vector_or_text}`,
  returns: list of past moments что resonate (sorted by similarity)
- ~3-4ч.

**C2. Predictive query — «как я отреагирую на X?».** Подать
hypothetical input (text / sensor combo), система проигрывает через
current resonator + получает predicted state shift. Уже есть
`/assist/simulate-day`, расширить к single-event prediction.
- Endpoint: `POST /resonator/predict` body: `{stimulus_description}`,
  returns: `{predicted_state_delta, confidence, similar_past_moments}`
- ~4-6ч (нужен small forward-model).

**C3. Inverse problem — «как достичь target state?».** Гadana: «как
войти в flow сейчас?». System inverts current resonator — какой
stimulus pattern войдёт в резонанс с target state? Practical
intervention recommendation derived от physics модели, не hand-coded
advice.
- Endpoint: `POST /resonator/path-to` body: `{target_state}`, returns:
  `{recommended_actions, similar_past_transitions}`.
- ~5-7ч (нужен gradient search в state space).

**C4. Drown-out reset через counter-wave.** Like meditation /
protective freeze. Generate counter-wave что nullifies current state
pattern → reset moment. Programmatic intervention для моментов когда
юзер stuck в pattern (e.g. anxiety spiral). Использовать existing
breathing-mode-design.md как substrate.
- ~3-4ч.

**C5. Question answering over user history через wave query.**
Запрос: «когда я обычно concentrirуюсь лучше всего?». LLM формирует
state-vector probe из question, system runs C1 recall, summarizes
patterns. Это **«wave хранилище которому задаются вопросы»** в твоей
formulation. Combination C1 + LLM-как-translator.
- ~6-8ч.

### Группа D — Simplification

**D1. Generic dissonance detector — collapse 14 → 3-4.**
Friston: **PE drives attention**. Сейчас 14 specialized detectors
(overload / coherence_crit / plan_reminder / probes / etc.) — каждый
pre-computed с thresholds. Many overlap (TD #28 уже reduced 4 → 1).

Generic alternative: monitor PE channels, surface anomalies. Когда
`mean_pe_X` spikes — emit `Signal(type="dissonance", axis=X)`. Domain
semantics derived от which axis spiked, не hand-coded.

```python
def detect_dissonance(ctx) -> Iterable[Signal]:
    pes = ctx.rgk.pe_summary()  # 4 channels: hrv/chat/plan/capacity
    spikes = [(ch, v) for ch, v in pes.items() if v > threshold]
    for channel, pe in sorted(spikes, key=lambda x: -x[1])[:2]:
        yield Signal(type="dissonance", urgency=clamp01(pe),
                     content={"channel": channel, ...})
```

Replaces overloaded_state + coherence_crit + observation_suggestions +
state_walk + (часть probes). Trade-off: less explicit, more emergent.
~4-6ч если осторожно. Risk: lose specific advice text quality.

**D2. Embedding-only old nodes — drop text storage.**
Conversation argues: память должна быть протокол восстановления, не
копия. Embedding близок к ключу настройки, text — копия объекта.

Drop text storage from older nodes (>30 days). Text reconstructed
on-demand from embedding via LLM при retrieval. Phase shift при
reconstruction = some words drift, main meaning preserved.

Trade-off: read-time LLM cost ↑, storage ↓. ~3-5ч (drop text after
age, add reconstruct path).

**D3. Modes blend через named_state proximity (см. A2).**
14 modes discrete → continuous mixture. Удаляет mode switching
ceremony (frontend mode picker → derived из current state).

**D4. Detectors → unified Signal pool с PE-derived urgency.**
Вместо each detector hand-tunes `urgency` formula — derive uniformly
от PE magnitude. Single source urgency policy.

### Группа E — Portability / Interop

**E1. Personality export endpoint — soul file.**
`GET /personality/export` → JSON: personal posteriors + cone params +
named_state distribution + recent action patterns. ~100-500КБ.
`POST /personality/import` → load. Optional encrypt с user passphrase.

Use case: backup, transfer device, future federated learning, baseline
profiles marketplace. ~2-3ч.

**E2. Wave state vector standardization — interop spec.**
Document 64-float format так чтобы third-party tools могли resonate
без understanding Baddle internals.
- dims 0-4: chem axes
- dim 5-7: balance / aperture / capacity
- dims 8-15: named_state proximities
- dims 16-31: sync_error_wave (axes + phase)
- dims 32-63: semantic context embedding (trimmed)

`GET /state/wave-vector` → 256 bytes. Spec doc. ~2-3ч.

**E3. Multi-user resonance similarity — federated learning seed.**
Vision: 2+ users share state vectors, resonance similarity detects
co-experience moments. **Privacy:** только state vector передаётся (не
content). Aggregate patterns federally без leaking individual data.
~roadmap-level, не near-term.

### Группа F — Time-domain

**F1. Circadian / ultradian posteriors per TOD.**
Уже есть `expectation_by_tod` + `hrv_baseline_by_tod` — TOD-specific
EMAs. Extend pattern: posteriors per (TOD × axis) — утренний posterior
для valence ≠ вечерний. Wave interference между daily / weekly rhythms
≈ конversation's «волны на разных частотах смешиваются».

Captures: «утренний я» vs «вечерний я» как distinct резонаторные
profiles. Detect anomalies relative to TOD-specific baseline (вечером
high arousal — для меня unusual; утром same — нормально). ~3-5ч.

**F2. Dream replay framing for night_cycle.**
Night cycle уже implemented. Reframe explicitly как resonance replay:
ночью «играть» daily pattern на slowed tempo, deepen канавки. Это
**existing functionality более sharp framing** — не new code, обновить
docstrings + understanding.

---

## Что упрощается

Если group of ideas implemented gradually:

1. **Mental model unified.** Всё через posterior + resonance, no
   parallel layers. Ключевая концепция «состояние через волны»
   becomes lived в codebase.

2. **Detectors collapse.** 14 → 3-4 generic dissonance + few specific
   (D1). Harder to debug, easier to extend (new state combination
   handled automatically).

3. **Modes continuous, не discrete.** 14 mode picker UI → derived
   from current state. Frontend mode dropdown maybe stays as override
   но не primary path.

4. **Memory storage smaller.** Old nodes embedding-only, text
   reconstructed (D2). Storage growth slowed.

5. **New sensors zero new code paths.** Multi-modal extension is JSON
   + adapter only. Architecture investment в Slice 0g pays off.

6. **Sidecar → primary.** Resonator becomes architectural центр,
   LLM downgraded к specialized tool. Conversation's vision realized.

7. **Personal-vs-world distinction explicit.** soul file makes
   portable layer tangible. Users могут own свой digital self.

---

## Что НЕ упрощается / new complexity

**Wave-mediated path adds:**
- Validation burden (A/B compare wave-mediated quality vs current)
- Latency (state vector compute → prompt prefix → LLM → filter)
- Explainability (resonance-derived decisions harder to debug чем
  hand-coded thresholds)

**Generic dissonance adds:**
- Template system для readable explanations from PE channel labels
- Threshold tuning per axis (но это already exists — just consolidates)

**Multi-modal adds:**
- Hardware (EEG)
- Privacy considerations (video / audio more sensitive)
- Synchronization issues (time-aligning streams)

---

## Migration path — additive, без break

**Phase 0: текущее (готово).**
- РГК + PersonalState + sensor stream + 14 detectors + modes
- Тех долг убран (Phase D + W10 closed после todo-20)
- Active TDs: 8 (Phase F backlog)

**Phase 1: read-only wave layer (foundation).**
- E2 wave state vector endpoint (`GET /state/wave-vector`)
- E1 personality export endpoint
- C1 resonance recall API (read-only over existing graph)
- F2 night_cycle reframing (docs only)
- ~10-15ч total. **Не ломает ничего.** Даёт API surface для experimentation.

**Phase 2: queryable wave хранилище (concept proof).**
- C2 predictive query
- C3 inverse problem
- C5 question answering over user history
- ~15-20ч. **Sidecar к existing.** Validates wave-as-query principle.

**Phase 3: multi-modal extension (Slice 0g+).**
- B3 audio prosody (least invasive starting point)
- B2 video pipeline
- B1 EEG (after hardware)
- ~20-30ч staged. **Pure additive** — sensor stream / posteriors absorb.

**Phase 4: wave-mediated interaction (validation).**
- A1 wave layer prototype (parallel к existing LLM call path, behind feature flag)
- A2 mode blending
- A3 response filter
- ~10-15ч. **A/B compare** против current path. Proceed only if wins.

**Phase 5: simplification (если Phase 4 validates).**
- D1 generic dissonance detector (replaces ~half specific detectors)
- D2 old nodes embedding-only
- D3 modes UI as override-only
- ~15-20ч. **Replace existing** — first irreversible step.

**Phase 6: federation (long-term, после 2-го user).**
- E3 multi-user resonance
- Marketplace concepts

---

## Open questions

1. **Wave-mediated quality validation.** A/B comparison subjective,
   нужны metrics. Sync_error already tracks user-system match —
   гипотеза что wave-mediated pathway снижает sync_error быстрее.
   Eval: 2-week parallel run, compare slow EMAs.

2. **Hardware accessibility.** EEG headband ~$200-500 — single user
   currently. Hardware-optional spec нужна если опубликовать.

3. **Discoverability / trust.** Wave-derived decisions less inspectable
   чем threshold-based. Нужен «why this answer» explanation layer that
   surfaces dominant resonance pattern за решением.

4. **Multi-user vision timing.** E3 unblock условиe = 2nd user actively
   using Baddle. Until then, federation premature.

5. **Performance — query latency.** Wave-mediated pathway adds steps.
   Budget: 200-500ms acceptable для chat responses. Profile early.

---

## Связь с current тех долгом

**Эти TDs unblock wave overlay:**
- **TD #7** rgk.u_hrv → sensor stream migration: pre-req для multi-modal
  (Group B). Все sensors should flow через unified stream, не direct
  rgk method calls.
- **TD #5** Adaptive RMSSD baseline (deferred): pre-req для proper
  TOD-specific posteriors (Group F).

**Эти TDs не блокируют wave overlay:**
- TD #2, #3, #8, #10, #17, #24, #49 — UX / refactor work, orthogonal.

**Recommendation:** довести Phase F тех долга (especially #7), потом
Phase 1 wave overlay foundation в next chunk. Phase 1 read-only — нет
risk, foundation для будущих phases.

---

## Не делать сейчас (commitments)

- **Тех долг сначала.** Phase F backlog (8 TDs).
- **TD #7** sensor stream migration — единственный pre-req для wave overlay.
- **Validation feature work** (User cone visualization etc.) до того как
  wave overlay стартует.

Этот документ — **vision artifact**. Implementation only after тех долг
+ explicit decision что Phase 1 starts.

---

## Происхождение

Conversation `Downloads/resonance.txt` (Igor + Qwen, 4500 lines) от
2025-09-XX заложил concepts:
- Резонатор-как-память (Hebbian-канавки)
- Personal layer ~40МБ vs World knowledge LLM
- Soul file portability
- ISO-Wave-State standardization
- Wave-mediated interaction между AI и user
- Dissonance detection через prediction error

Baddle imploemented значительную часть этих ideas implicitly через
Slice 0a-0g (PersonalState + posteriors), Slice 5 (loop engine),
W14.5c (Signal dispatcher), W16.2 (analogy probes). Этот документ
делает explicit gap между current state и full conceptual vision —
roadmap для closing gap по plan additive overlay.
