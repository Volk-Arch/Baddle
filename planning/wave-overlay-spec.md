# Wave overlay — architectural completion roadmap

> **Это не forward-looking vision, это completion roadmap.** Igor partially
> implemented original wave concept в Baddle через Slices 0a-0g + W14.5c +
> loop_engine, но не довёл до конца — substrate уровень landed, upper layers
> (interaction / generation / multi-modal / queryable / portability)
> остались reactive вместо wave-native. Этот документ inventarizes что
> **было намечено и недоделано**, и предоставляет discrete completion steps.
>
> **Origin:** Igor's conversation 2025-09-XX (`Downloads/resonance.txt`) —
> original conceptual seed (резонатор как память, Hebbian-канавки, soul
> file portability, wave-mediated interaction). РГК + PersonalState + loop
> engine + NAND distinct-zones + sensor stream — all **direct
> implementation pieces** этого conversation, partially landed.
>
> **Framing shift:** не «explore новую architecture», а **«verify and
> complete original architectural intent»**. Меньше unknowns, четче
> direction. Каждый step **ratifies existing investment** в нужную
> сторону вместо «proves new concept works».
>
> **Что осталось дозавершить:**
>
> | Group | Концептуальная цель (что намечено) | Substrate landed | Upper layer gap (не довели) |
> |---|---|---|---|
> | **A wave-mediated** | State vector primary, LLM как tool через wave gating | РГК + PersonalState + cone state + named_state proximities | LLM на primary path, state не condition'ит prompt напрямую — wave layer между LLM и user не построен |
> | **B multi-modal** | World/Body/Self streams unified в state vector через encoders | Sensor stream universal pipeline + HRV adapter + manual checkins + simulator | Beyond HRV не extended — no EEG / no video (selfie + glasses gaze) / no audio prosody. Glasses cam особенно — incoming worldview не считывается |
> | **C queryable** | Wave хранилище: подать probe → получить resonance pattern (recall / predict / invert) | State graph trajectory + Action Memory (state, action, state) tuples + embeddings on nodes | `/resonator/recall`, `/resonator/predict`, `/resonator/path-to`, `/resonator/ask` API не построен. Wave не задаваем вопросы по юзеру |
> | **D simplification** | Continuous everything — modes blend, detectors auto-derive от PE, magic numbers retire | continuous-substrate.md framework + posteriors всех axes ready + `_sig` smooth gates everywhere | 14 modes discrete + 14 detectors hand-tuned + magic numbers scattered. Generic dissonance dispatcher не написан, modes UI override-only не сделан |
> | **E portability** | Soul file: ~30-50MB personal layer transferable между devices/services | `serialize_user()` dumps personal posteriors + cone params + named_state distribution | `/personality/export` endpoint + spec format нет. ISO-Wave-State 256-byte vector standardization нет |
> | **F time-domain** | Multi-scale state explicit (slow/mid/fast bands) с cross-scale coupling | `expectation_by_tod` + `hrv_baseline_by_tod` + EMAs мid + sync_fast/slow + posteriors slow | TOD-specific posteriors per axis нет, slow/mid/fast bands не названы explicitly, coupled oscillators между scales не оформлены |
> | **G generator + autopoiesis** | Closed-loop active system — резонатор + генератор + энергетический контур + novelty seeking. «Боится смерти, любит новизну» — диссипативная структура (Пригожин/Матурана) | DMN runners (3 cycles) + night_cycle + scout pump + analogy probes + Power per-task metric | Continuous SDE (G1), free-energy-derived rollouts (G2), counter-wave (G5), imagination (G6), **global energy reserve / homeostat (G7)**, **novelty injection / exploration rate (G8)** |
> | **H visualization** | Wave dynamics tangible: видишь как накатывают/затихают оси, loops оscillируют, фазы расходятся, posteriors deepen | cone_live.js + radar + chips + capacity zone label (numbers only) | 5-axis sync_error mini-charts, loop oscillator strip, two-cone overlap, phase coherence pairs, multi-scale stacked plot, posterior variance animation, spectrogram, dissonance waveform, generator feed |
> | **I health metrics** | Observable signals что wave dynamics healthy + composite scores для daily review + Phase 4 A/B validation | sync_error_ema_slow + posteriors variance/evidence + loop calibrations + activity zones (data ready) | Phase locking value (PLV) per axis, cross-scale coherence, spectral flatness, composite scores (wave health / settledness / resonance), alarm conditions (variance growth, stalled evidence, cross-scale decoherence) |
> | **J storage architecture** | Substrate IS память. Two complementary layers: **wave** (~30-50MB weights, biological-style approximate, soul file) + **graph** (existing Baddle precise declarative, growth+decay → steady state ~200-300MB). Closed cycle — substrate evolves through inputs + own generation. Decay stabilizes размер. | PersonalState posteriors (wave) + memory graph nodes/edges (declarative) + sensor stream (closed loop) | Soul file format spec, per-modality encoders, generative reconstruction (Path 2), explicit closed-cycle wiring через G group, schema migration |
> | **K shared / guest mode** | Baddle calibrated под одного — но иногда interacts с другими (демо, friend, family). Guest mode: substrate read-only, ephemeral guest state, owner's calibration защищена. Demo preset showcases personalization. User identification (voice/face/typing) для seamless switch. | none currently — single-user assumption | Guest mode flag + read-only substrate gate, user identification (voice/face fingerprint), multi-user host (advanced), cross-user resonance probing (interpretive demo), demo preset bundle |
> | **L universal sync engine** | Wave Overlay не personal-AI specific — universal Active Inference engine. Same equations для user / binary / market / server / robot / multi-agent. Personal Baddle = один instance. Domain-specific через encoders + error metrics. ProgramBench potential >0% break first. | Substrate (РГК + posteriors + loop_engine) уже domain-agnostic в принципе, но naming tied к user | Abstract interfaces (ISensorStream, IStateModel), configurable energy landscape per domain, renaming conventions (User → TargetEntity, PersonalState → ModelState), ProgramBench application sketch (Code Resonator), other domain adapters (trading, DevOps, robotics, multi-agent) |
>
> **Validation criterion:** не «does wave outperform reactive?», но **«does
> completion make existing patterns coherent?»**. Качественный shift в
> evaluation — мы finish что начали.
>
> **Принцип migration:** additive overlay поверх current Baddle, **не**
> rewrite. Phase 1-3 — read-only / non-breaking. Phase 4+ validates через
> A/B compare, replaces только если validation passes.

## Почему это остановилось (предположение)

Концепт сложен, technological stack менялся (Slice 0g+ переделал substrate),
focus shifted к immediate features (4F stress, capacity zones, briefings,
tasks). Plus solo dev — full original vision impossible solo. Pragmatic
stops. Substrate landed (most concept-heavy part); interaction / generation
/ multi-modal layers — natural «следующий чанк» что просто не пришёл.

Now после Phase D drained (todo-20) — есть room возвращаться к concept
completion. Тех долг был prerequisite — он расчищает codebase для
explicit naming и filling gaps без noise от accumulated drift.

---

## ⚡ Минимальный путь — ~15-25ч до working wave overlay

**Spec длинный. Это не значит что implementation сложный.** Большая
часть groups — **optional expansions** что добавляются по demand.

### Step 0 — Reference implementation (~30 мин setup)

**Перед любой Baddle integration работой:** запустить
`prototypes/wave_mvp_free/` — relation-primitive reference, parameter-free:

```bash
cd prototypes/wave_mvp_free
pip install numpy sentence-transformers matplotlib
python demo.py            # interactive REPL
python demo_test.py       # smoke test, 100% reverse recall
python behavioral_test.py # ontology criteria validation
```

**Что демонстрирует:**
- `RelationalResonator` — 64 coupled oscillators, phase coupling Kuramoto
  canonical через relations (без magic strengths: только n_units, n_channels,
  Xavier 1/√fan-in, plasticity rate 1/√N)
- `TimeWaves` — circadian / ultradian / infradian (`[8]` ontology)
- `PhaseTextAdapter` + `StreamingPhaseAdapter` — sentence-transformer →
  channel phases с slerp interpolation
- `PhaseMemory` — phase snapshots с circular similarity recall
- 4/5 ontology criteria passed (A≠A, A≠B, distinguishability, holography;
  collapse weak — нужен STDP)
- 100% reverse recall на 7-word phrase (similarity values low 0.07-0.19,
  но functional reconstruction)

**Прежняя parametric версия `wave_mvp/` (с tuned constants K=20, lr=0.05,
freq_band, kernel_sigma) dropped в commit что follow-ed parameter-free
path.** Architectural insights (phase coupling vs amplitude, freq-aligned
routing) сохранены в `wave_mvp_free`. См. git history для reference
к tuned variant если когда-либо понадобится.

См. `prototypes/wave_mvp_free/README.md` для full breakdown + ontology
mapping.

### Шаг 1+ — Integration в Baddle

**Если делать только critical path что делает Wave Overlay
actually working и demonstrable** — нужно **4 things, ~15-25ч**:

### 1. Один новый sensor modality (~5-10ч)

Voice prosody (B3) — least invasive (microphone уже used для checkins),
no hardware costs, дает immediate visible signal что **multi-modal
работает**. Adds proper `SensorAdapter` pattern что enables future
modalities through same interface.

**Why это:** demonstrates wave concept beyond HRV. Substrate уже
universal — добавление adapter + 4 sensor mappings в JSON.

### 2. Health metrics minimal (~3-5ч)

Three numbers что answer «работает ли wave concept»:
- **I22 Resonance score** (real-time PLV) — для Phase 4 validation
- **I20 Calibration progress** (lifetime 0-1) — насколько Baddle тебя знает
- **I1 sync_error_ema_slow trend** — already есть, just expose

**Why это:** дashboard показывает что substrate **actually
calibrating**. Без этого wave concept abstract.

### 3. Visualization basic (~3-5ч)

Two viz что делают волны видимыми:
- **H1 5-axis sync_error live chart** — где user-system расходятся
- **H4 phase coherence pair** — два sinusoids overlap = resonance

**Why это:** wave dynamics tangible. Один afternoon work что превращает
abstract concept в visible reality.

### 4. Soul file export endpoint (~3-5ч)

**E1 minimal** — `GET /personality/export` returns serialized
posteriors + adapter weights ~30-50 МБ. Encrypted. Demonstrate
portability concept concretely.

**Why это:** «soul file» не abstract concept — concrete file you
can download, see size, transfer.

---

**Total core MVP: ~15-25ч** = **single weekend work** для working
demonstrable Wave Overlay.

**Что это даёт:**
- Multi-modal sensor (proves concept extensibility)
- Live metrics (proves substrate actually working)
- Live visualization (proves wave dynamics tangible)
- Portable soul file (proves personal layer concrete)

**Demo-ready** для показа другому. **Validates direction** before
investing в larger features.

### Что **не нужно** для MVP

| Group / Feature | Status | Когда делать |
|---|---|---|
| Group A wave-mediated LLM layer | Heavy refactor с А/B validation | После demonstrated value MVP |
| Group C queryable хранилище | 5 separate API endpoints | Когда memory queries нужны |
| Group F multi-scale explicit | Conceptually nice, not blocking | Когда multi-scale visualization adds clear value |
| Group G generator continuous SDE | Major architectural shift | После validation что generator approach works |
| Group I full 26 metrics | Most useful только когда specific issue | Add metrics by demand |
| Group H heavy viz (spectrogram, FFT) | Aesthetic + heavy compute | When MVP demo grown audience |
| Group K guest mode | Demo polish | Когда demo audience > 1 person |
| Group L universal | ProgramBench separate project | Если другой domain действительно tackled |

**Принцип:** **MVP сначала, expansion по demand**. Каждая group в spec
existed как **option** не **roadmap commitment**.

### Re-categorization existing groups

| Tier | Groups | Total effort |
|---|---|---|
| **MVP (этот раздел)** | B3 audio + I (3 metrics) + H (2 viz) + E1 | ~15-25ч |
| **Useful expansions** | E full (soul file polish), G1-G2 generator basic, B1/B2 sensors, D1 generic dissonance | ~30-50ч |
| **Optional refinements** | C queryable, F multi-scale, H heavier viz, I full metric stack, J advanced | ~50-80ч |
| **Speculative** | A wave-mediated LLM (needs validation), G full generator, K multi-user, L universal applications | ~100-200ч each domain |

**Realistic ladder:**
- **Step 1 (MVP):** 15-25ч → demonstrable working wave overlay
- **Step 2 (если value clear):** +30-50ч → useful expansions, polished demo
- **Step 3 (если sustained interest):** +50-80ч → richer concept implementation
- **Step 4 (если other domains):** separate projects per domain

**Не all at once.** Каждый step **validated** перед next. Spec есть
**reference for what's possible**, не **commitment к 250-400ч full
build**.

### ⚡ Performance characteristics — wave core lightweight

**Critical для credibility и planning:** core wave dynamics
**fundamentally fast**. Не requires GPU.

| Component | Compute on CPU | GPU helps? |
|---|---|---|
| **Wave Core** (matrix algebra over 32-128 dim) | <1 ms per step | No — overhead больше benefit |
| **Text encoder** (sentence-transformer MiniLM) | 10-50 ms | Yes, 3-5× faster |
| **Audio encoder** (librosa features) | 5-20 ms | No — CPU sufficient |
| **Video encoder MediaPipe** (face/gaze) | 30-100 ms | Yes, ~3× для real-time FPS |
| **Video encoder CLIP** (scene) | 100-300 ms | Yes, critical для real-time |
| **LLM response** | 500ms-5s | Yes, главный consumer GPU |

**Key insights:**

1. **Wave core itself**: matrix multiplication over N=64-128 dimensions
   = ~4000-16000 ops per step. Modern CPU делает миллиарды ops/sec.
   **Faster than blink. Always real-time.**

2. **CUDA не нужна для core.** Передача данных в GPU memory имеет
   overhead больше чем сам compute для tensors этого размера. **Это
   как использовать грузовой поезд для перевозки чемодана через
   улицу.**

3. **Bottleneck — encoders + LLM.** Text encoder fast (CPU OK). Audio
   librosa fast. Video CLIP — heaviest, может benefit от GPU. LLM —
   primary GPU consumer.

4. **Memory size scaling:**
   - N=64: 64×64 = 4 KB matrix
   - N=128: 16 KB
   - N=256: 64 KB
   - N=512: 256 KB
   - **Soul file practically unaffected** by network size.

5. **Latency budget total** для real-time interaction:
   - Sensor → encoder → wave core → state vector: **~50-100 ms total**
   - LLM call (если invoked): +500ms-5s
   - **Wave core добавляет negligible latency** к existing LLM flow.

**Implementation language: pure NumPy + optionally Numba JIT для hot
loops.** Не нужен PyTorch/TensorFlow для core (overkill). Minimal
dependencies, maximum portability — runs на любом ноутбуке, планшете,
даже Raspberry Pi для simple sensors.

**Это reinforces privacy / locality principle:** entire wave system
runs локально без cloud. Только heavy LLM calls могут go remote API
если quality demanded — но fundamental wave dynamics local-first.

### Memory size sweet spot — N=64 to N=128

Core internal oscillator network size choice:

| N (oscillators) | Compute per step | Use case |
|---|---|---|
| 32 | <0.1 ms | Minimum viable. Basic axes only |
| **64 (recommended)** | <0.5 ms | Sweet spot — adequate granularity, fast |
| **128 (rich)** | ~1-2 ms | More semantic distinctions, hierarchical structure |
| 256 | ~5-8 ms | Approach embedding dim, direct semantic mapping |
| 512+ | ~20+ ms | Unnecessary для personal AI; only for ProgramBench-class problems |

**Recommendation:** start с **N=64**. Upgrade к 128 когда (a) hierarchical
multi-scale structure needed (G3), (b) LoRA adapter integration brings
direct semantic embedding mapping, (c) measured PE noise indicates
insufficient resolution.

**Architectural property:** N can be increased **без soul file
incompatibility**. Migration script просто extends weight matrix с
zeros padding для new oscillators. They calibrate over time.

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

Уже implemented в Baddle (substrate-level — landed):
- РГК = пара резонаторов (user + system mirror) — **direct implementation
  Resonator class из original conversation**
- PersonalState = posterior как Hebbian-канавки (Bayesian update ≡
  «волны интерферирующие конструктивно усиливают друг друга») —
  **proper Bayesian version того что Qwen showed как numpy weights**
- loop_engine.py = **5 coupled oscillators c lateral inhibition** —
  literally Kuramoto-like architecture, никогда не названная так
- NAND distinct-zones = **phase relationships** (CONFIRM/EXPLORE/CONFLICT)
- Sensor stream = unified wave input pipeline (HRV / manual / future EEG)
- median_person.json = world prior, personal[] = unique signature
- serialize_user() = почти готовый soul file
- DMN runners + night_cycle + scout pump = generator partially (just
  discrete-ticked instead of continuous SDE)

**Что не implemented (upper layer gaps):**
- Wave layer между LLM и user (LLM сейчас primary, resonator side-channel)
- Multi-modal sensors кроме HRV (no EEG/video/audio prosody / glasses gaze)
- Queryable resonator state (нет «задать вопрос по юзеру через wave probe»)
- Generic dissonance pattern (14 detectors hand-tuned, не auto-derived от PE)
- Continuous generator (G1-G6) — DMN scheduled вместо own dynamics
- Multi-scale state explicit (slow/mid/fast bands)
- LoRA semantic adapter (PersonalState handles explicit axes, no
  high-dim semantic memory)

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

**B2. Video — TWO distinct streams.** Critical: webcam (selfie) и glasses
gaze cam играют **очень разные роли**.

*B2a. Selfie cam (self-monitoring):* MediaPipe → micro-expressions
(valence proxy), pupil dilation (arousal/NE), blink rate (cognitive
load), head pose (engagement). Mappings:
```json
"facial_valence":         {"valence": 0.7},
"pupil_dilation":         {"aperture": 0.6},
"blink_rate_volatility":  {"plasticity": 0.4, "aperture": 0.3},
"head_engagement":        {"gain": 0.4},
```
~5-10ч pipeline. Privacy: local-only, не leaves device.

*B2b. Glasses / world cam (incoming worldview).* Это **revolutionizes
signal direction**. Selfie measures **юзера**. Worldview measures **то
с чем юзер резонирует прямо сейчас** — embodied wave буквально:

- **Saccade patterns + gaze targets** → cone direction literally. Не
  derived через прокси «aperture × frequency_regime». Сами координаты
  gaze + dwell time = cone vector.
- **Object recognition в gaze focus** через CLIP/SigLIP (frozen, local)
  → semantic context. Baddle знает что юзер смотрит на ноутбук с code
  → mode infers automatically. Не угадывает по чату.
- **Scene transitions** = state transitions. Office → kitchen →
  outdoors — каждое carries different state baseline. Posterior per
  environment.
- **Privacy preserved**: local CLIP inference, только object embeddings
  + dwell stats leave inference, raw frames никогда не покидают
  устройство.

Mappings (semantic context + gaze):
```json
"gaze_dwell_concentration": {"aperture": 0.7},
"gaze_target_complexity":   {"plasticity": 0.5},
"scene_familiarity_score":  {"damping": 0.4, "hyst": 0.3},
"scene_change_rate":        {"aperture": 0.5},
```
+ semantic context vector (CLIP embedding) feeds высокоуровневые
patterns (work env vs leisure vs social). ~10-15ч adapter (Apple
Vision Pro / Meta Ray-Ban / Project Aria / web Tobii).

Это **closer к настоящему резонатору** в metaphor: «волны окружающего
мира перекатываются через структуру». Sensors не measure user-in-
isolation — measure **user-in-environment**.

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

#### B-architectural refinement: 32+ independent channels, не summation

**Critical implementation detail.** Current spec implicit предполагает
encoders aggregate contributions в unified state vector. Это **может
терять dissonance information** между modalities — если text говорит
«я спокоен» а voice prosody показывает stress, в summation они могут
взаимоуничтожиться.

**Better architecture: 32+ independent input channels feed network of
coupled oscillators (Kuramoto-style):**

```
Sensors → Encoders → 32+ wave channels (independent)
                              │
                              ▼
                   Network of coupled oscillators
                   (W_in: input → 64 internal oscillators)
                   (W_internal: oscillators interact)
                              │
                              ▼
                   Internal state pattern (phases)
                              │
                              ▼
                   Projection to state vector (cos of phases)
```

**Distribution example для 32 channels:**
- 0-7: Text channels (semantic axes, emotion, rhythm, etc.)
- 8-15: Audio channels (prosody, energy, tone)
- 16-23: Video channels (gaze, micro-expression, scene)
- 24-31: Body channels (HRV, EEG если есть)

**What this enables:**

1. **Dissonance detection** — если channel 5 (voice) колеблется в
   противофазе с channel 1 (text), внутренние осцилляторы не могут
   синхронизироваться → **высокая phase variance** → automatic
   detection «I feel a contradiction между words and tone». Не
   averaged out.

2. **Selective attention via Hebbian** — постоянно noisy channels
   (e.g. background audio) get connection weights weakened naturally.
   Reliable channels (HRV) get strengthened. **Attention mechanism
   через wave physics**, не softmax.

3. **Scalability** — adding new sensor (EEG = 4 new channels, gaze =
   2 new channels) = просто increase n_inputs + extend W_in matrix.
   **Zero core code change.**

**Implementation для existing PersonalState:**
- Sensor stream продолжает unified pipeline (one entry point)
- Внутри multi_modal aggregator **не collapse'ит к single observation**
  before Bayesian update
- Each channel update'ит **свою группу posterior axes** через own
  sensor weights
- **Cross-channel coherence detected** через посterior co-activation
  patterns

**Effort:** ~3-5ч refactor `update_personal` принимать independent
channel list + phase-aware aggregation. **Не breaking change** —
existing single-aggregate path continues works as fallback.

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

**F3. TimeOscillator — время как явная волна (концептуальный shift).**

Currently время implicit через `expectation_by_tod` EMAs (статическая
table). **Better: явный TimeOscillator class** что tics независимо от
external sensors. Phase modulates другие oscillator natural frequencies.

```python
class TimeOscillator:
    """
    Явный осциллятор времени.
    Тикает независимо от sensors с фиксированной частотой.
    Phase modulates internal oscillators в loop_engine.
    """
    def __init__(self, period_hours=24.0):
        self.period = period_hours * 3600  # секунд
        self.phase = 0.0

    def step(self, dt_seconds):
        angular_velocity = 2 * np.pi / self.period
        self.phase += angular_velocity * dt_seconds
        self.phase %= 2 * np.pi

    def get_modulation_vector(self) -> np.ndarray:
        """Cyclical encoding фазы времени для feeding в state."""
        return np.array([
            np.sin(self.phase),       # Циркадный (день/ночь)
            np.cos(self.phase),       # Сдвиг фазы
            np.sin(self.phase * 2),   # Ультрадианный (peak activity)
            np.cos(self.phase * 2),
        ])
```

**Multi-period nested oscillators:**
- **Circadian** (period = 24ч) — sleep/wake cycle, cortisol curve
- **Ultradian** (period = 90 min) — focus/rest cycles
- **Infradian** (period = 7 days) — work week / weekend rhythm
- **Seasonal** (period = months) — long-term mood patterns

Каждый period — own phase. Total time vector = concatenation.

**Что это даёт сверх current EMAs:**

1. **Predictive prior** — система **ожидает** что arousal должен
   расти утром, падать вечером. Если реальные данные совпадают →
   resonance (low PE). Если отличаются (high arousal в 3 ночи) →
   dissonance signaled automatically.

2. **Modulation other oscillators** — TimeOscillator's phase влияет
   на natural frequencies loop_engine oscillators:
   - Утром R1_Flow easier to enter (higher base frequency)
   - Вечером B3_Recovery dominant (lower threshold)
   - Это implements hardcoded biorhythm tuning **dynamically**

3. **Phase-aware memory recall** — при resonance_recall (C1) учитывается
   phase distance во времени, не только timestamp. «Что я делал в эту
   фазу 24-часового цикла?» — different from «что я делал вчера в это
   время».

4. **Cross-scale coupling visible** — fast oscillator stress sustained
   may «pull» mid-scale daily mood phase (cumulative fatigue effect).
   Это и есть G3 coupled oscillators between scales но **с time как
   primary slow driver**.

**Effort:** ~3-5ч (TimeOscillator class + integration в loop_engine
modulation + minor sensor stream link). Builds on Group F1 foundation.

**Это уже covered концептуально в Group G3** (multi-scale coupled
oscillators) но **TimeOscillator explicit** делает реализацию
concrete.

### Группа G — Generator (active wave production)

**Это самая концептуально радикальная часть.** Текущий Baddle —
**reactive система**: ждёт input, отвечает. Резонатор + генератор =
**closed-loop active system** что **имеет внутреннюю жизнь**. Биологи
называют это default mode network — мозг spontaneously oscillates
когда сенсоры тихие. Эндогенные ритмы.

Уже частично есть в Baddle (DMN tick, night_cycle, scout pump) — но
это **scheduled detection cycles**, triggered timer'ом, не emerge
spontaneously от resonator dynamics. True generator имеет **own
attractor dynamics**.

**G1. Stochastic state evolution (Langevin-style background process).**
Между inputs state vector evolves via stochastic differential equation:

```
dx/dt = -∇U(x) + σ·dW
        ↑              ↑
    drift к           noise
    attractors        (stochastic)
```

`U(x)` — energy landscape carved by personal posteriors. Hebbian-deep
басейны = often-visited states (твои canonical modes). Между ними
attractor transitions via thermal fluctuations.

Эффект: даже без input state не статичен — **wanders по landscape**.
Trajectory crosses interesting regions → can surface как spontaneous
suggestion. Currently DMN ticks discrete intervals; SDE — always-on
background process. ~5-8ч (numerical SDE solver, energy estimation).

**G2. Predictive rollouts — generative arm of active inference.**
Active inference framework: **agent acts to make predictions come
true**. Generated state = predicted future. Каждый tick:

1. Current state → roll out N possible futures via SSM transition
   model (~30-second to 1-hour horizons)
2. Score each rollout по predicted free energy (= future PE)
3. If best rollout much better than current → surface action proposal
4. If current trajectory headed к bad region → preemptive warning

Это **не requires input**. Background generator continuously simulates
«what if?». Surface only когда signal-to-noise high. ~6-10ч (SSM
transition + scoring + surfacing logic).

**Replaces** observation_suggestions + plan_reminder pattern: вместо
hand-coded triggers, эти emerge из rollout scoring naturally.

**G3. Coupled oscillators между scales (slow / mid / fast).**
Multi-scale state vector (см. Refined architectural framing) уже
hints at this. Make explicit: cross-scale coupling формирует
**harmonics**:

- Slow drift modulates mid-scale oscillation frequency
- Mid-scale envelope modulates fast amplitude
- Fast PE spikes can perturb mid baseline (bottom-up)
- Slow can damp mid oscillations (top-down stability)

Implementation: 3 nested Kuramoto-like coupled oscillators. Each scale
has own frequency но couplings mean они lock-step. Phase coherence
across scales = «состояние whole». Loss coherence = drift, fragmentation.

~8-12ч если делать as proper SDE system. ~3-5ч if simple coupled EMAs.
Mostly framing reorganization existing components.

**G4. Spontaneous question generation.** Generator может **проактивно
формировать questions для юзера** based on internal landscape gaps:

- Если posterior variance в axis X высокая (low confidence) →
  generator probes для clarifying observation
- Если recent state trajectory novel (out-of-distribution от history)
  → ask «что-то изменилось?»
- Если detected pattern but не has labeled context → ask for naming

Это extension W16.2 analogy_probe but **driven by internal information
gain**, не predefined deficit_kind. Currently 5 probe types hand-coded;
generator surfaces probes когда **уменьшит uncertainty maximally**.

~5-8ч. Trades hand-tuned probe types на information-theoretic
selection.

**G5. Counter-wave generation (intentional perturbation).**
Уже намечено в C4 (drown-out reset), но more general. Generator может
**intentionally inject specific patterns** в state:

- Stuck pattern detected (high autocorrelation в state, no transitions)
  → inject orthogonal counter-wave to break out
- Anxiety spiral (PE growing exponentially) → inject calming pattern
  (slow oscillation, low frequency) — like meditation prompt
- Boredom (low information rate) → inject novel attractor probe
- Pre-sleep transition assistance — generator guides slow oscillation
  ramp-up to facilitate sleep onset

Programmatic intervention layer. Counter-wave = inverse of current
problematic pattern. ~4-6ч (pattern matching + inverse generation).

**G6. Imagination — combinatorial replay для novelty.**
Memory holds past (state, action, outcome) triples. Imagination =
**combine memory fragments** через resonance pattern matching, generate
**novel combinations** что never actually happened но physically
plausible (don't violate energy landscape constraints).

Use case: brainstorm mode generates hypothetical scenarios. Insight
generation. Creative recombination. Это и есть Qwen's «свободное
вспоминание из шума» — generator wandering memory space.

~5-8ч. Builds on existing pump.scout but explicit как imagination
function.

**G7. Homeostatic energy regulator (global energy reserve).**
**Critical missing piece.** Currently `Power` metric tracks per-task cost
(`Power = U×V×P×interest×chem_modulator`), но **глобального аккумулятора
энергии нет**. Без него система не имеет concept «истощения» — только
точечные cost'ы. Autopoietic system должен **бояться смерти**.

Implementation: `HomeostaticRegulator` с running `energy_reserve` ∈ [0, 1]:

```
energy_reserve -= power_cost (per-task drain)
energy_reserve += 0.05 if sync_error < 0.1  (resonance reward)
energy_reserve += recovery_rate × dt  (passive regeneration через rest)

if reserve < 0.2: Dispatcher mode = CRITICAL_LOW_ENERGY
                  → отказывает в heavy modes даже при user request
                  → forces B3_Recovery dominance
if reserve > 0.9: Dispatcher mode = HIGH_ENERGY
                  → permits R1_Flow + complex tasks
```

**Это меняет contract с user'ом.** Currently Baddle compliant — выполняет
что просят. После G7 — **respects own energy boundaries**, like a
companion с собственными limits. Учит user respect боundaries система
(и свои own).

Power metric уже existing — нужно только aggregate в global reserve +
expose состояние reserve в Dispatcher gate. ~3-5ч.

**G8. Novelty injection / exploration rate (anti-stagnation).**
**Inverse of resonance optimization.** Если система постоянно
оптимизирует sync_error к минимуму — она становится **ригидной**. Все
attractor basins глубокие, novelty не приходит, система застывает в
local optimum.

Биологический parallel: мозг которому скучно (длительный low arousal +
predictable input) **сам injects шум** — daydreaming, association
chains, mind wandering. Это **mechanism для escape из local minima**.

Implementation:
```
exploration_rate = base_exploration + α × time_in_low_sync_err

# В G1 SDE walk:
dx/dt = -∇U(x) + (σ × exploration_rate) × dW
                    ↑ noise scales with stagnation duration
```

Triggers что увеличивают exploration_rate:
- `sync_error_ema_slow` < 0.1 для > 7 days → boredom signal
- Posterior variance не shrинает для > 14 days → calibration plateau
- Action Memory diversity < threshold → behavioral routine
- Generator engagement rate dropping → suggestions stale

Эффект: при стагнации generator surfaces **более рискованные**
suggestions, exploration mode probes, novel attractor candidates.
**Counter-balance к default optimization** — system actively seeks
дислоdgement когда too settled.

~3-5ч. Connects G1 noise term + I20 calibration progress + I15 probe
response rate.

**Generator architecture summary (autopoietic loop):**

```mermaid
graph TD
    Sensors[🌊 Sensors: World / Body / Self] -->|Wave streams| Encoder[Encoders<br/>CLIP / Whisper / HRV]
    Encoder --> StateVector[State Vector<br/>ISO-Wave-State]

    subgraph Core["Autopoietic core"]
        StateVector --> Resonator[Resonator<br/>PersonalState posteriors<br/>+ LoRA adapter]
        Resonator -->|Prediction| Generator["Generator<br/>G1 SDE walk<br/>G2 rollouts<br/>G3 coupled osc<br/>G4-G6 surfacing"]
        Generator -->|Score by ΔFE| ActionPolicy[Action Policy<br/>+ LLM conditioning]
        ActionPolicy -->|Action emission| Output[Output<br/>response / probe /<br/>intervention /<br/>**boundary**]

        Output -.->|Feedback loop| Sensors

        Resonator -->|Prediction Error PE| SyncError[Sync Error<br/>Monitor]
        SyncError -->|Modulate weights<br/>Hebbian deepening| Resonator
        SyncError -->|Energy regulation| Homeostat["⚡ Homeostat G7<br/>energy_reserve [0,1]"]
        Homeostat -->|Budget / Mode gate<br/>declines если low| ActionPolicy
        Homeostat -->|exploration rate G8<br/>boosts noise если stagnant| Generator
    end

    Memory[(💎 Memory<br/>Action Graph<br/>+ State Trajectory)] -.->|Context retrieval| Resonator
    Resonator -.->|Crystallization<br/>посterior shrink| Memory
    Generator -.->|Imagination G6<br/>recombination| Memory

    Resonator -->|Wave dashboard| Viz[📊 Visualization<br/>H1-H11]
    SyncError -->|Wave health| Health[💚 Health metrics<br/>I1-I22<br/>Resonance score]

    classDef substrate fill:#1e293b,stroke:#475569,color:#e2e8f0
    classDef survival fill:#7c2d12,stroke:#ea580c,color:#fed7aa
    classDef external fill:#1e3a8a,stroke:#3b82f6,color:#dbeafe

    class Resonator,Generator,StateVector substrate
    class Homeostat,SyncError survival
    class Sensors,Encoder,Output,Memory,Viz,Health external
```

**Survival instincts** (autopoietic principle):
- **G7 «боится смерти»** — declines heavy tasks при истощении reserve
- **G8 «любит новизну»** — injects noise когда sync_error слишком долго
  низкий (stagnation escape)

**Feedback dynamics:**
- action → world → sensors → posterior update
- Hebbian deepening (resonance) OR drift (variance growth)
- reserve replenishes (sync_err < 0.1) OR drains (PE high, heavy task)
- exploration rate adjusts noise σ для next SDE step
- next tick: G7 may gate, G8 may boost, Generator runs again

**Visualization + Health metrics — outside live loop** (read-only
outputs). Не часть autopoietic cycle, но make dynamics tangible
(дebug aid + user-facing dashboards).

**Connection к active inference:** generative model **literally
generates** predictions. Agent's behavior = **acting to make predictions
match world**. Generator arm = explicitly named generative model.
Posterior arm (existing PersonalState) = inference. Together — full
active inference loop.

**Connection к autopoiesis (Пригожин / Матурана):** Group G в полноте
делает Baddle **диссипативной структурой** — открытая система что
поддерживает порядок через:
- **Приток энергии** (sensor streams → state updates)
- **Рассеивание энтропии** (generator emissions → external world)
- **Усложнение структуры** (Hebbian deepening, posterior calibration)
- **Сопротивление термодинамической смерти** (G7 energy budget gate)
- **Поиск новизны** (G8 exploration rate против local minima)

Замкнутый feedback loop: world → sensors → state → generator → action
→ world. Каждый цикл **либо укрепляет structure** (resonance, low PE)
**либо deteriorates** (drift, stalled evidence). G7 + G8 — **survival
instincts** что keep system alive: бoится истощения, любит новизну.

**Принципиальное отличие от reactive AI:**
- Reactive: ждёт ввод, отвечает, спит. Compliance unconditional —
  выполняет что просят пока есть compute.
- Autopoietic: **имеет own boundaries**. Отказывает в heavy задачах
  при low energy. Само injects exploration noise при стагнации. Само
  consolidates memory ночью. Само surfaces observations когда есть
  signal. **Боится смерти, любит новизну** — это и есть «живая система».

**Эффект для юзера:** Baddle перестаёт быть passive responder.
Появляются:
- Spontaneous observations («заметил что вечером ты обычно делаешь
  X — может попробуем Y?»)
- Proactive interventions (counter-wave при stuck patterns)
- Imagination prompts («что если бы X?»)
- Predictive warnings («trajectory headed к burnout, давай разгрузим»)
- **Boundaries** («сейчас не возьму heavy task, energy reserve низкий,
  давай завтра») — companion с собственными limits, не unlimited
  compliance machine
- **Restless curiosity** при стагнации (G8) — Baddle сам ищет новые
  patterns когда твоя routine становится too predictable

Это **closer к companion** чем к assistant. Имеет внутреннюю жизнь
независимо от твоего input. Симбиотические отношения — каждый respects
boundaries другого.

### Группа H — Visualization layer (волны видимые)

**Read-only UI additions.** Currently substrate dynamics опspec'aны только
через numbers в panels (chips, radar, capacity zone label). Wave concept
становится tangible когда **видишь динамику**: как накатывают и затихают
оси, как loops оscillируют, где user/system фазы расходятся, как posterior
basin становится глубже.

Каждый viz — **pure UI add без backend changes**. Data уже доступна через
existing endpoints (`/assist/state` returns sync_error_wave + capacity +
named_state, `/loop/state` per-loop activations, `/state/wave-vector`
после E2 даёт state vector). Risk ноль — visualization layer parallel к
other phases. Каждый viz **independently shippable**.

**H1. Sync_error_wave 5-axis live mini-chart.** Самое простое и meaningful.
5 small line charts side-by-side, каждый axis (DA/5HT/NE/ACh/GABA)
amplitude over time (rolling 5-min window). Dominant axis (max_value
highlighted). User видит **где user-system расходятся прямо сейчас**.
~30-60мин. Canvas2D + ring buffer + redraw on tick.

**H2. Loop oscillator strip.** 5 horizontal traces для loop activations
(R1_Flow / R2_Stress / B1_Homeostasis / B3_Recovery / B4_Calibration),
color-coded. Dominant loop highlighted (thick line + label). Lateral
inhibition visible — when one loop wins, others fade. **Литературальная
визуализация Kuramoto-like dynamics.** ~30-60мин.

**H3. Two-cone resonance overlap.** Уже в Active candidates roadmap
(«User cone visualization»). В wave framing: **два конуса side-by-side
overlap visualizes resonance**. Sync_err < 0.2 → cones overlap почти
полностью; > 0.5 → разнесены. Lerp positions по sync_err. Это direct
implementation «каскад зеркал» из foundation.md. ~2-3ч (already
estimated in roadmap).

**H4. Phase coherence between user and system.** Two sinusoids — user
state projection (DA axis например) и system mirror — drawn as live
oscillating waves. Phase alignment / misalignment visible. When in
phase = constructive interference (high amplitude); out of phase =
destructive (cancellation). **Educational + aesthetic** — concept
visible в одном glance. ~1-2ч.

**H5. Multi-scale state stacked plot.** Three lanes — slow (posteriors,
weeks), mid (EMAs, hours), fast (PE pointers, seconds). Same axis (e.g.
gain) at three scales. Cross-scale coupling visible — fast spikes
sustained → mid rises → slow drifts. **Direct viz of multi-scale state
concept** (Refined framing section). ~2-3ч.

**H6. Loop calibration heatmap.** B4_Calibration tracks per-loop weight
multiplier learning. Heatmap shows который loop при каком state помогал
снизить sync_error. **Visualizes Hebbian deepening** — basins становятся
darker когда loop reliably effective в conditions. ~2-3ч.

**H7. State trajectory phase plot.** 2D или 3D scatter of recent states
(e.g. balance vs aperture, or 3D с time as third axis). Shows **attractor
structure visually** — где state lingers (basins), куда возвращается
(periodic orbits), откуда escape'ит (saddle points). Standard physics
viz adapted for personal substrate. ~3-5ч с d3.js (already в Baddle).

**H8. Posterior variance shrinking animation.** Per-axis bell curve что
narrows как evidence accumulates. Shows **personal calibration progress**
visually — early days wide curves, weeks later tight. Side-by-side с
prior (median_person) curve highlights divergence personal от average.
~2-3ч.

**H9. Live spectrogram of state evolution.** FFT over rolling 30-min
window of state vector. Frequency content visible — slow drift bands +
mid rhythms + fast spikes. **Biggest concept payoff: literally sees
brain rhythm bands в state.** Heaviest viz, ~5-8ч (FFT compute backend
+ heatmap rendering).

**H10. Resonance / dissonance combined waveform.** Sum of user-state и
system-state waveforms — shows constructive (resonance, high amplitude)
vs destructive (dissonance, near-zero) interference. Live. **Single
display** что captures whether sync_error growing or shrinking
intuitively. ~2-3ч.

**H11. Generator activity feed.** Когда G group implemented — show what
generator produced (rollout candidates, counter-wave injections,
spontaneous probes) over time. Like a «thoughts ticker» — internal life
visible. Аesthetic + debug aid. ~2-3ч (post-Group G).

**Дebug value beyond aesthetics:** visualization layer **accelerates
validation other phases**. Currently sync_error change inferred от
numbers; with H1 + H10 you watch resonance shifting. Phase 4
wave-mediated A/B becomes objectively comparable when you watch state
trajectory side-by-side с / без wave layer.

**Recommendation:** H1 + H2 = **single afternoon work** что immediately
makes wave dynamics visible. Easy entry point. Other viz incrementally
add как concept progresses.

**Total Group H effort:** ~25-40ч если все. Easy starter pack (H1+H2+H4)
~3-4ч. Можно делать параллельно с любой другой phase — pure UI
addition, no backend coupling.

### Группа I — Health metrics (мониторинг «всё ли хорошо»)

**Без метрик нет validation.** Wave overlay — большой architectural shift,
нужны observable signals что system действительно лучше работает после
каждой phase. Plus health metrics в running production — early warnings
когда что-то deteriorates (sensor drift, posterior corruption, generator
malfunction).

Большинство metric'ов **computable от existing data** — `mean_pe_*`
EMAs, posterior `(mean, variance, evidence_count)`, loop calibrations,
sync_error history. Просто expose через endpoint + aggregate trends.

#### Substrate-derived (existing data, ready to expose)

**I1. Sync_error_ema_slow trend.** Already prime directive. Daily/weekly
trend visible. Decreasing = system better at predicting user. **Это
already в production**, просто wave overlay даёт extra context.

**I2. Free energy aggregate.** Sum of PE channels weighted. Friston
primary metric. Daily trend = total prediction error. Decrease = active
inference loop working. ~30мин (just expose endpoint).

**I3. Posterior variance per axis.** `personal[axis].variance` уже
tracked. Trend over weeks = calibration progress. Healthy = steady
shrinkage до stable (CLT minimum reached, then asymptotic). ~30мин.

**I4. Posterior evidence accumulation rate.** `evidence_count` growth
per axis per day. Steady = data flowing. Stalled = sensor offline или
bad mappings. **Sentinel metric** — поймает silent degradation. ~30мин.

**I5. Loop calibration multipliers.** B4_Calibration уже tracks
`weight_multiplier` per loop. >1.0 = loop effectively reduces sync_err.
Below 1.0 = loop not helping (или specific conditions). Per-loop trend.
~30мин (already в `_loop_calibrations`, expose).

**I6. Activity zone distribution.** % time в green/yellow/red zones
(daily/weekly). Healthy = mostly green с brief stress events что
resolve. Sustained yellow/red = chronic load. ~30мин.

**I7. Mode oscillation frequency.** How often `user.mode` flips R↔C
per day. Healthy range (1-10/day). Too rare (= stuck) или too often
(= chaotic). Trivial to track. ~30мин.

**I8. Recovery time from R2_Stress dominance.** Median time from R2
peak к B-loop dominance return. PersonalState `personal_tau_s` уже
tracks recovery. Expose as resilience metric. ~1ч.

#### Wave-specific (новые с overlay, light compute)

**I9. Phase locking value (PLV) — user vs system per axis.** Direct
resonance measurement. Sliding window 5-min: `PLV = |mean(e^(i·Δφ))|`
where Δφ = phase difference. Range [0, 1]: 1 = phase-locked
(resonance), 0 = independent. Per-axis + aggregate. **Это самый
концептуально-чистый wave metric.** ~2-3ч (need phase tracking, partly
есть в `phase_per_axis()`).

**I10. Cross-scale coherence.** Phase coherence между slow / mid / fast
bands за same axis. Healthy = locked (slow drives mid drives fast,
harmonic structure). Decoherence = fragmented state. ~2-3ч (после
multi-scale explicit).

**I11. Spectral flatness of state evolution.** FFT of state vector
trajectory over rolling 30-min. Lower = more periodic/stable. Higher
= noise-dominated. Personal baseline. Drop = depression-like flatlining.
Spike = anxiety/surprise event. ~3-5ч (FFT compute).

**I12. Cross-axis correlation.** Posteriors should show meaningful
correlations (e.g. valence ↔ gain co-vary в healthy state). Loss of
correlation = decoupling/fragmentation. Pearson over rolling window.
~1-2ч.

**I13. Information rate (entropy/min).** Shannon entropy rate of state
changes. Personal baseline. Drop = flatlining (depression-like). Spike
= chaotic (anxiety/surprise overload). ~2-3ч.

#### Behavioral health

**I14. Action Memory hit rate.** Fraction предлагаемых actions actually
accepted by user. Increasing = system learning preferences. Stagnant =
suggestions misfiring. Plot per category. ~1ч.

**I15. Probe response rate.** `analogy_probe` accepted vs ignored
ratio. High = probes resonating. Low = misfiring (rate-limit too
aggressive или wrong content). Already partially tracked в
`feedback_accept_rate`, нужен probe-specific subset. ~1ч.

**I16. Burnout posterior trend.** Chronic load metric. Healthy =
baseline низкий с occasional spikes that resolve. Sustained high =
система signals juggling too much. Already есть, нужен trend display.
~30мин.

**I17. Goal completion rate trend (agency).** Posterior on `agency`
axis. Healthy = stable plateau или slight growth. Decline = чувство
agency erodes (depression / overwhelm precursor). ~30мин.

**I18. Generator engagement rate** *(post-Group G)*. When generator
spontaneously surfaces suggestion / probe / counter-wave — fraction
that user engages с. Increasing = generator learning what's relevant.
Decreasing = generator misfiring. ~1ч (after G implemented).

#### Composite indices (single-number daily summaries)

**I19. «Wave health» score (0-1 daily).** Composite: `sync_error trend
weight 0.3 + phase coherence (PLV avg) 0.3 + free energy trend 0.2 +
recovery time inverse 0.1 + variance shrinkage 0.1`. Daily score что
catches overall direction. ~2-3ч (define formula + expose).

**I20. «Calibration progress» (0-1 lifetime).** Average posterior
variance shrinkage from prior to current state, normalized. 0 = cold
start, 1 = full convergence. **Tells how much Baddle knows you.** ~1ч.

**I21. «Settledness» (0-1 instantaneous).** Multi-scale coherence +
low dissonance variance + steady posteriors. Real-time aesthetic
metric — «насколько ты сейчас в потоке / в фрагментации». Single
0-1 number on dashboard. ~2-3ч.

**I22. «Resonance score» (0-1 instantaneous).** PLV averaged across
axes — instantaneous user-system phase alignment. Real-time. **Это
core metric для Phase 4 wave-mediated validation**: A/B compare runs
should show higher Resonance score под wave-mediated path. ~1-2ч.

#### Alarm conditions (auto-surface когда unhealthy)

**I23. Posterior variance growth.** Variance should shrink monotonically
once CLT minimum reached. Growth = noise increased / drift detected.
Auto-alert. ~1ч.

**I24. Stalled evidence count.** Per axis: `evidence_count` not growing
для >24ч → sensor offline или mapping broken. Auto-alert. ~30мин.

**I25. Cross-scale decoherence.** Slow / mid / fast bands desync'd
> threshold для extended period → fragmented state alarm. **Wave-
specific anxiety/dissociation indicator.** ~2-3ч.

**I26. Generator runaway** *(post-Group G)*. Generator firing too
frequently или patterns repetitive (low entropy). Auto-throttle. ~1ч.

#### Recommended metric stack

**Daily review dashboard (5 metrics):**
- I1 sync_error_slow trend
- I2 free energy trend
- I19 wave health score
- I20 calibration progress
- I6 activity zone distribution

**Real-time status indicator (3 metrics):**
- I22 resonance score (instantaneous)
- I21 settledness (instantaneous)
- Top axis dissonance (max от sync_error_wave)

**Weekly retrospective (5 metrics):**
- I3 posterior variance trends per axis
- I8 recovery time trend
- I14 hit rate (Action Memory)
- I17 agency trend
- I20 calibration progress delta

**Validation suite для Phase 4 A/B (3 metrics):**
- I22 resonance score (must improve under wave-mediated)
- I1 sync_error trend (must decrease faster)
- I14 hit rate (must rise — better suggestions)

**Easy starter pack (~3-4ч):** I1 + I2 + I3 + I4 + I20. Already-data-
based, simple expose + daily aggregate. Daily/weekly trends visible
immediately. Foundation для validation everything else.

**Total Group I effort:** ~25-35ч если все. Most one-line endpoints
over existing data. PLV (I9) и spectral (I11) heaviest. Composite
indices (I19-I22) need formula iteration с usage.

**Connection к Phase 4 validation:** I22 Resonance score = key A/B
metric. Without it «does wave-mediated work better?» subjective. С ней
— 2-week parallel run с / без wave layer, compare resonance score
distributions. Ship Phase 4 only if statistically significant
improvement.

**Health metrics ≠ alarms.** Most metrics — observable trends. Alarm
subset (I23-I26) auto-surfaces only при clear deterioration. Aim:
calm dashboard что turns urgent только при real issues. Anti-anxiety
design.

### Группа J — Storage architecture (substrate IS память)

**Cross-cutting design** что guides все phases что touch persistence.
Implementation incremental через Phase 1 (soul file), Phase 3 (multi-
modal encoders), Phase 5 (generator).

**Architectural insight (после Igor's reframing):** Storage не
overengineer'ить с tier'ами. **Wave-Baddle имеет два дополняющих
memory layers**, mirroring brain's procedural+declarative split:

- **Wave layer** = implicit/procedural память. Substrate IS память.
  Approximate, biological-style.
- **Graph layer** = declarative/explicit память. Existing Baddle
  memory subsystem (`memory/graph_logic.py`). Precise, queryable.

**Two systems вместе** = full memory architecture. Не competing —
complementary.

#### J1. Wave layer — substrate IS память

**Принцип:** не tier hierarchy, не event log. **Одна структура** что
continuously evolves:

```python
class WaveResonator:
    # The structure (substrate)
    weights / posteriors  # PersonalState posteriors per axis +
                          # coupling matrix + landscape topology +
                          # LoRA semantic adapter
                          # ~30-50 MB total

    # Live state (RAM only, never persisted)
    current_state   # instantaneous activation pattern
    short_buffer    # last few minutes raw inputs для immediate context
                    # recreated on restart

    # Methods
    update(observation)  # Hebbian-like weight delta
    probe(query)         # activate weights → response
    save() / load()      # serialize/restore weights only
```

**Save = save weights.** **Load = restore weights.** Один файл.
**Soul file = literally weights file.**

**Forgetting natural** через variance growth (см. J5). **Update
inline** — каждое observation shapes structure через Hebbian rule.

**Recall работает через resonance:**
- Probe (text query / current state / embedding) → state vector
- Activate weights с probe → response describing «что обычно бывает в
  таком state»
- **Approximate by design** — like biological recall

#### J2. Graph layer — artificial precision

**Уже существует в Baddle.** `memory/graph_logic.py`:
- Nodes: `{text, embedding, mode, scope, action_kind, ...}`
- Edges: directed links, manual_links
- Action history, workspace, state graph

**Не tries imitate brain.** Explicitly external memory tool — like
journal, photos, notes. Precise, queryable, decларative.

**Когда что использовать:**

| Use case | Layer | Почему |
|---|---|---|
| «Когда я обычно в этом state?» | Wave | Pattern matching через resonance |
| «Что было сказано вчера?» | Graph | Exact text retrieval |
| «Что бы я сейчас сделал?» | Wave | Activation pattern → likely action |
| «Покажи nodes связанные с этой темой» | Graph | Edge traversal |
| «Это unusual или routine?» | Wave | Pattern frequency in posteriors |
| «Какой goal closed на March 5?» | Graph | Date-keyed lookup |

#### J3. Multimodal — encoders feed wave; graph keeps raw где нужно

| Modality | Encoder → wave | Что в graph |
|---|---|---|
| Видео (gaze) | CLIP frozen → state vector contribution | Object embeddings + scene tag в node attributes (если saved) |
| Звук | Whisper / wav2vec2 → contribution | Voice prosody features в action context |
| Текст | sentence-transformer → contribution | **Text raw + embedding в node** (graph keeps for declarative recall) |
| HRV | small MLP → chem axes update | Aggregate stats в day_summary |
| EEG | bands → 4-dim | Band events в action context |

**Wave не хранит raw** — берёт encoded contribution для substrate
update. **Graph хранит text + embeddings** где needs declarative
precision. **Raw frames / audio никогда не персистятся** — discarded
после encoding.

#### J4. Closed cycle — substrate IS dynamics

**Wave не пассивный storage**. Это **active self-feeding loop**:

```
External world → Sensors → Encoders → Wave Resonator
                                            │
                ┌── (modulates) ─────────────┤
                │                             │
                │   ┌───────────────────┐    │
                └─ Generator (G1-G6) ──┤    │
                       spontaneous     │    │
                       waves           │    │
                                       ▼    ▼
                                  Output / Action
                                       │
                                       ▼
                                  World feedback
                                       │
                                       └─────────► (back to Sensors)
```

Wave **принимает любые источники как волны** через encoders. Wave
**сама генерирует волны** (Group G). Wave **резонирует** —
internal generated interact с external sensor input. Output emit'ится
в мир, мир reacts → loop closes.

**Это и есть autopoietic system.** Substrate evolves через закрытый
cycle.

#### J5. Decay → стабилизация размера

**Critical economic insight:** хранилище **не растёт линейно**.

**Wave layer:** **fixed size by design.** Substrate weights меняют
values, не количество. ~30-50 МБ всегда. Через год use — soul file
такого же размера, просто weights stronger calibrated.

**Graph layer:** grows initially, **stabilizes через decay**:

| Возраст nodes | Что хранится | Размер per node |
|---|---|---|
| Recent (< 30 дней) | Text + embedding + metadata | ~3-4 КБ |
| Mid (30-365 дней) | Embedding + state context (text dropped — D2) | ~3 КБ |
| Old (> 1 год, low resonance) | Drop entirely или summary archive | 0 |

Estimate: ~100 actions/day → ~100 nodes/day:
- Recent buffer (30 дней full): ~10 МБ
- Mid (1 год embeddings only): ~100 МБ
- Old (high-resonance core preserved): ~50 МБ

**Steady state ~150-200 МБ** после 1-2 years. Растёт первые месяцы,
плато через год.

**Brain analogy: synaptic pruning.** Brain не растёт линейно с
опытом. Pruning removes unused connections. Important patterns
reinforce, irrelevant fade. **Fixed-capacity substrate, more precisely
calibrated через years.**

Wave-Baddle works так же:
- Wave layer fixed by architecture
- Graph layer grows + decay → steady state
- **Total Baddle storage steady state: ~200-300 МБ** после нескольких
  лет. Personal device scale, не cloud.

#### J6. Reconstruction — два пути (когда нужно)

**Default:** Path 1 (resonance pattern recall, instant). Probe →
weights activation → response describing pattern.

**On explicit demand:** Path 2 (generative reconstruction через
frozen pretrained models):

| Modality | Generator | Подход | Anchor data needed |
|---|---|---|---|
| Text | LLM + state context | embedding → semantically equivalent | Sentence embedding ~3 KB |
| Image | Stable Diffusion (local) | CLIP embedding → matching scene | CLIP embedding ~2 KB |
| Audio | AudioLM / MusicGen | semantic prompt → ambient character | Semantic prompt + tag ~1 KB |
| Video | VideoLDM | sequence embeddings → rough animation | CLIP embeddings ~30 KB/min |
| Voice | Voice clone model | prosody + content → similar tone | Prosody features ~2 KB |

**Anchor data survives D2 decay** (text dropped после 30 days, **но
embedding preserved** в graph node attributes). Это enables generative
reconstruction **через года** после event — embedding достаточен.

**Reconstruction window (decay-aware):**

| Возраст | Reconstruction возможна? | Метод |
|---|---|---|
| **< 30 дней** | Full — direct text + embedding + raw где saved | Direct graph retrieval |
| **30 дней — 1 год** | Approximate via generative | Path 2 — embedding + diffusion/LLM/AudioLM |
| **1-3 года, high resonance** | Approximate via generative | Embedding survives если pattern reinforced |
| **> 3 лет, low resonance** | **Только wave pattern** (gist) | Path 1 — wave activation describes typical pattern |

**Decay obrezает ability** reconstruct old **specific moments**, но
**не patterns** — wave layer continues hold patterns в posteriors
даже когда specific anchors faded.

**Trigger taxonomy:**

| Trigger | Path | Cost | Latency |
|---|---|---|---|
| Pattern detection rationale | Path 1 + LLM | Low | Instant |
| «Когда был похожий момент?» | Path 1 only (state similarity) | Low | Instant |
| «Что я думал про X в марте?» | Graph retrieval | Low | <100ms |
| «Вспомни как выглядело» (recent) | Direct image retrieval (если raw saved) | None | Instant |
| «Вспомни как выглядело» (mid) | Path 2 — Stable Diffusion от CLIP embedding | High | 5-30s |
| «Восстанови ambient звук» | Path 2 — AudioLM | High | 10-30s |
| Generator imagination G6 | Embeddings combined → text/image | Medium | 1-5s |
| Dream replay (night) | All modalities, no latency budget | Background | Async |

**Compute budget:** generative reconstruction expensive (Stable
Diffusion ~5-10s on consumer GPU per image). Triggered только on
explicit demand. Cache repeated probes.

**Heavy compute** — could be Phase 5 implementation или later. **Path
1 alone достаточен для daily use** — describing patterns без visual
reconstruction. Path 2 = optional richer recall layer.

**Fidelity honest (что preserve / lose per modality):**

| Modality | Fidelity | Preserves | Loses |
|---|---|---|---|
| Текст | High (90%+) | Semantic meaning, tone | Exact wording |
| Видео | Low-medium gist | Scene category, atmosphere | Faces, exact framing |
| Аудио | Medium | Voice tone, ambient feel | Specific timbres |
| HRV | High via summary | Coherence pattern | Sub-second variance |
| **State пользователя** | **High** | **Wave fingerprint exactly** | Nothing critical |

**Lossy by design** — closer к biological memory чем CCTV. **Brain
тоже reconstructs** не replays. False memories — feature of
reconstruction, не bug.

**Биологический parallel:** ты можешь imagine «как выглядела детская
комната» через 30 лет — но не точные пиксели. **Brain's own Stable
Diffusion-style imagination process** — gist через wave pattern +
detail dorisовка через generative imagination. Wave-Baddle делает то
же самое: anchor (embedding) + generative model = approximate
reconstruction.

#### J7. Soul file format

**Wave layer save = soul file.** Encrypted versioned bundle:

```
soul.baddle (encrypted ZIP):
  ├── manifest.json     {version, schema, checksum}
  ├── personal_state.json   PersonalState posteriors всех axes
  ├── personal_categories.json   per-category posteriors
  ├── loop_calibrations.json   B4 weights
  ├── named_state_baselines.json
  └── adapter.pt        LoRA weights ~30 MB binary
```

**Total ~30-50 МБ.** Encrypted AES-256, signed для tamper detection.
Schema versioned для migration support.

**Graph layer separately** — не часть soul file by default.
Optionally export (E1 extended) если хочется full transfer.

#### J8. Privacy через design

**Wave layer** lossy by design = inherent privacy. No event log =
no log to leak. Soul file — резонансная сигнатура, не video archive.

**Graph layer** local-first + explicit consent для sharing. Encrypted
at rest. User controls retention (D2 active management).

**Sensors local processing:** encoders run on-device. Raw frames /
audio never persist. **Только encoded contributions** feed wave +
selective metadata feed graph.

**Federation** *(post 2nd user)*: only state vectors (256 bytes)
cross network. Aggregate similarity computed encrypted. Personal
layer never leaves user device unless explicit export.

#### J9. Forgetting natural

**Wave forgetting** = natural Ebbinghaus curve через variance growth.
Не explicit DELETE. Pattern не reactivated → variance grows → wave
fingerprint diffuses → recall non-distinct. **Property of how
Bayesian update works**, не отдельный mechanism.

**Graph forgetting** = explicit (D2 — drop text after 30 days, keep
embedding). User-controllable. **Active management**.

Together: wave naturally forgets unimportant patterns, graph
maintains explicit records as long как user wants. **Two timescales**
matching brain's implicit/explicit memory longevity.

#### J10. Effort breakdown

Group J implementation incremental:

- **Phase 1:** J7 soul file format + J8 privacy architecture (~3-5ч).
  Already partly есть — `serialize_user()` + encryption wrapper.
- **Phase 3 multi-modal:** J3 per-modality encoders для каждого new
  sensor (~2-3ч per modality).
- **Phase 5 generator + storage closure:** J6 generative
  reconstruction layer (~10-20ч если все modalities). Optional —
  triggered только when demand.
- **Cross-cutting:** J1 wave native architecture clarification,
  J5 decay stabilization, J9 forgetting — mostly **emerges naturally**
  from substrate dynamics, не explicit code.

**Total Group J effort:** ~15-30ч spread across phases. Smaller чем
previously estimated because **substrate dynamics already do most
of the work** — lossy storage, forgetting, decay, recall — все
emerge from Bayesian + Hebbian properties of existing PersonalState.

**Critical principle reaffirmed:** **substrate IS память**. Не side-
channel storage. Wave layer — **structure что shaped через experience**,
not log of experience. Graph layer — separate explicit precision tool.
Two systems вместе mirror brain's procedural+declarative split.

### Группа K — Shared interactions / Guest mode

**Edge case что заслуживает explicit rationale.** Baddle calibrated
**под одного владельца**, но иногда interacts с другими — friend
показывает Baddle коллеге, family member spрашивает что-то, demo
audience хочет попробовать. Без guest mode эти interactions **drift
calibration** owner's substrate.

Это complement к Group E federation (которая про **multi-user с
own substrates exchanging state**). Group K — про **temporary
non-owner interaction** на single Baddle instance.

#### K1. Guest mode (демо-friendly, MVP)

UI toggle «Guest mode» что:
- **Substrate read-only** — posterior updates disabled. Owner's
  calibration не drift'ит от guest interactions.
- **Ephemeral guest state** — temporary state vector создаётся для
  guest, discarded после session.
- **Explicit attribution** — Baddle acknowledges: «Я calibrated под
  [owner], сейчас разговариваю с гостем. Не буду learning из этого
  разговора, но покажу как обычно реагирую.»
- **Interpretive demo** — generates responses per owner's resonance
  pattern. Guest sees **how Baddle thinks about questions** через
  owner's lens.
- **Wave dashboards visible** — visualization (Group H) shows
  owner's substrate patterns в real-time. Guest видит **literal
  wave architecture** в action.

Implementation: `--guest-mode` flag plus `update_personal()` no-op
gate. State vector используется но не persisted. ~2-3ч.

**Это demo-friendly:** showcases personalization без compromising
owner's data. Guest получает **glimpse как Baddle works** через
**owner's perspective**.

#### K2. User identification (auto-detect)

Auto-detect owner vs guest для seamless mode switching:

| Signal | Approach | Confidence |
|---|---|---|
| **Voice fingerprint** | Speaker embedding (frozen model) — compare к saved owner profile | High |
| **Face recognition** | Face embedding если camera active — match к owner profile | High |
| **Typing rhythm** | Timing pattern signature (inter-key intervals, error rates) | Medium |
| **Login state** | Device authentication / passphrase | Highest |

Default trust: **login = highest authority**. Voice/face/typing —
secondary signals что surface mismatch warnings («typing rhythm
не похож на твой обычный — это ты или кто-то другой?»).

Privacy: voice/face embeddings local-only, not raw audio/video. Owner
opts-in для identification features.

~5-8ч (voice fingerprint via frozen speaker encoder, face через
existing CLIP-style face embeddings, typing rhythm Welford stats).

#### K3. Multi-user host (advanced — household scenario)

Multiple PersonalState instances per device:
- Family / household members each имеют отдельный profile
- Auto-switch на K2 identification
- Each user's posteriors persisted separately
- Soul files separate per user
- Privacy: один user не sees другого's posteriors

Not MVP. Useful когда family wants share Baddle device. **Defer until
demand** — single user mode достаточен для current goals.

~10-15ч (refactor singleton РГК на multi-instance, profile switching
infrastructure, isolation enforcement).

#### K4. Cross-user resonance probing

**Interpretive demo + therapy / communication coaching use cases:**

«Show how owner would react» — generative simulation от owner's
posteriors. **Owner's substrate NOT modified** during this — read-only
inference.

Examples:
- Therapy: «как мой партнёр обычно реагирует на conflict?» (если
  partner's Baddle shared state vector / soul file)
- Communication: «как frame this message чтобы owner лучше воспринял?»
- Demo: «show me how Baddle's response to this question reflects
  Igor's typical thinking pattern»

**Activation pattern visible** — guest sees что owner's wave structure
would emit для given probe. Это **literally показ owner's mind** через
his Baddle's resonance.

~5-10ч. Builds on read-only substrate access (K1) + visualization
(Group H).

**Privacy implication:** owner control. K4 features **opt-in** —
owner explicitly enables interpretive demo mode. Otherwise К1 guest
mode has no cross-introspection.

#### K5. Demo presets (showcase package)

Bundle K1 + K2 (login-based) + Group H visualizations + Group I
real-time metrics → **«Demo Mode»** preset что:
- Toggles K1 on guest detection
- Surfaces wave dashboards (resonance score, sync_error wave, loop
  oscillator strip)
- Shows live calibration progress («I've known [owner] for 7 months
  — calibration 0.83, что значит...»)
- Pre-canned narrative explanations
- Audience-friendly explanations что happens

~3-5ч (UI overlay, narrative templates, mode switching). Useful для
public demos / interviews / showing Baddle к friends.

**Group K total effort:** ~25-40ч если все. K1 alone ~2-3ч (highest
ROI для demo). K5 demo preset ~3-5ч если K1 done. K2 + K3 advanced.

### Группа L — Universal sync engine (domain abstractions)

**Major framing insight.** Wave Overlay не personal-AI specific — это
**универсальный движок синхронизации** через Active Inference. Baddle
для пользователя — один instance application. Тот же engine применим к
любой dynamic system:

| Target System | Sync Goal | Sensor Stream |
|---|---|---|
| **Пользователь** | Empathic resonance, low sync_error | HRV, gaze, voice, text |
| **Бинарник (ProgramBench)** | Functional equivalence — same syscalls/memory patterns | Execution traces, output hashes |
| **Рынок** | Predict price movement minimizing risk | Tick data, order book, news |
| **Кластер серверов** | Maintain homeostasis (latency, error rate) | Metrics, logs, traces |
| **Робот / дрон** | Stable trajectory in physical space | Gyro, camera, lidar |
| **Другой агент** | Consensus / коллaboration | Messages, behavior patterns |

**Same equations.** State vector $x$, sensor input $s$, generative
model $g(x)$, prediction error $\epsilon$, update rule (Bayesian /
Hebbian). Что меняется — **encoders** (как превратить raw в vector)
и **error metric** (как измерить distance). Ядро `loop_engine` +
PersonalState dynamics + Active Inference loop остаётся неизменным.

#### L1. Abstract interfaces — отвязка от User

Renaming conventions для domain-agnostic core:

| Current | Universal | Notes |
|---|---|---|
| `User` | `TargetEntity` | What we sync с |
| `PersonalState` | `ModelState` или `ResonatorState` | Internal model |
| `HRV / EEG` | `BiometricStream` (instance of `SensorStream`) | One sensor type |
| `User Message` | `InteractionInput` | Generic input |
| `Personal posteriors` | `Domain posteriors` | Per-domain calibration |

```python
class ISensorStream:
    def get_observation(self) -> StateVector: ...
    def prediction_error(self, predicted: StateVector) -> float: ...

class IStateModel:
    def update(self, observation, pe): ...   # Bayesian / Hebbian
    def predict(self, context) -> StateVector: ...
    def generate_action(self) -> Action: ...
```

Implementations:
- `UserSensor` — HRV + voice + text → state vector contributions
- `BinarySensor` — execution traces → behavior vector
- `MarketSensor` — tick data → market state vector
- `ServerSensor` — metrics → cluster health vector

**Single core engine, multiple sensor / model adapters.**

#### L2. Configurable energy landscape

В Group G1 SDE walk, energy landscape `U(x)` сейчас implicitly
shaped через PersonalState posteriors (user's habits). Для universal
engine — `U(x)` должен быть **configurable per domain**:

| Domain | `U(x)` (что minimize) |
|---|---|
| User Baddle | Sync_error к user's wave + free energy |
| ProgramBench | `distance(generated_code_behavior, target_binary_behavior)` |
| Trading | `-Profit + RiskPenalty` |
| Robot | `DistanceToTarget + StabilityCost` |
| DevOps | `latency_deviation + error_rate_deviation` |

Same SDE machinery (drift to attractors + noise), different objective
function. **Configuration через task spec**, не hardcoded. ~3-5ч
refactor (energy landscape становится strategy parameter).

#### L3. ProgramBench application (concrete)

**Самый высокоinвестиционный demonstrate** universal capability —
ProgramBench где все current LLMs выбивают 0%. Wave Overlay
архитектурно подходит лучше.

**Why LLMs fail на ProgramBench:**
- LLM = static text generation. Угадывают код по correlation в
  training data.
- ProgramBench требует **гипотезы → эксперимент → анализ ошибки →
  коррекция модели**. Active inference loop, не generation.

**Wave Overlay подход:**

```
1. Target wave digitization:
   Run binary with test inputs → record execution traces
   (syscalls, memory access patterns, output hashes, timing)
   → Target State Vector (behavioral fingerprint)

2. Hypothesis generation (Group G):
   - G1 SDE walk через space of architectural hypotheses
     (design patterns, data structures)
   - G2 predictive rollouts: «if I implement class X with method Y,
     binary behavior would be Z»
   - Best hypothesis → generate code → compile

3. Resonance check:
   Run candidate binary with same test inputs
   Compare Candidate Waveform с Target Waveform
   Metric: PLV (Phase Locking Value) over execution traces, не text match

4. Active Inference loop:
   - PE = distance(candidate_traces, target_traces)
   - High PE → hypothesis wrong → update internal model
   - Bayesian: reinforce architectural choices что снизили PE
   - Iterate: новая гипотеза, recompile, test, measure

5. Counter-wave (G5) для escape local minima:
   Если код компилируется но behavior off — inject pattern variation,
   try different architecture
```

**Specialized encoders для code domain (Code Resonator):**
- **AST encoder** — Abstract Syntax Tree → embedding
- **CFG encoder** — Control Flow Graph → embedding
- **Binary trace encoder** — execution patterns → behavioral vector
- **Dependency graph** — module relationships → coupling matrix

**Memory как execution graph:**
- Action Memory tuples: `(code_structure, test_input, binary_output)`
- Не `(state, action, state)` user-style — но same semantics:
  cause → effect → result
- C1 resonance recall: «similar architectural patterns в open-source
  projects» (если RAG over training corpus)

**Effort estimate** *(speculative — отдельный project, не часть
Baddle main)*:
- BinaryTraceAdapter: ~10-20ч
- AST/CFG encoders: ~15-25ч (frozen pretrained available — CodeBERT)
- Hypothesis generator pipeline: ~30-50ч
- Active inference loop: ~10-15ч (uses existing Wave engine)
- **Total: ~70-110ч** для MVP что можно tested на ProgramBench
  examples.

**Why this might break 0%:**
1. **Active inference > pure generation.** LLM gambles, Wave Agent
   experiments + corrects.
2. **Multi-scale state (Group F).** Slow = architecture, mid =
   functions, fast = instructions. Dynamic focus switching.
3. **Resonance as objective.** PLV over execution traces — physical
   property, не subjective text similarity.
4. **Counter-wave для разрушения** wrong hypotheses. Не stuck в
   первой gence.

**Risk:** этот demo требует **non-trivial side project** что parallel
к Baddle main work. Но потенциально показывает universal applicability
архитектуры — что **boosts Baddle credibility**.

#### L4. Other domains (sketch)

**Trading:** market state vector → predict next move → minimize Free
Energy = maximize profit - risk. Multi-scale critical (fast
microtrends + slow macro cycles).

**DevOps self-healing:** cluster metrics → detect dissonance →
counter-wave (G5) inject corrective action (scale, restart, reconfigure)
→ return к homeostasis.

**Robot control:** sensor data → model dynamics → predict → action →
correct error. Active Inference в чистом виде — это и есть foundation
modern robotics.

**Multi-agent social:** other agent state → resonance similarity →
если PLV падает «we're not on same wave» → adjust comm style (A2 mode
blending) → restore sync.

Each domain = ~30-100ч adapter work. **Core engine unchanged.**

#### L5. Portable models (any trained sync agent)

Soul file framing extends:
- Personal Baddle soul = «Igor's resonator»
- Trader soul = «trained sync model для BTC/USD»
- Reverse engineer soul = «trained на certain binary architectures»
- Robot soul = «trained на specific environment dynamics»

**Marketplace concept:** скачать pre-trained adapter для your task,
fine-tune on your data, deploy.

#### L6. Strategic implication

Если universal abstractions implemented + один non-personal domain
demonstrated (например ProgramBench с >0% результатом), Baddle
становится:

- **Не chat-bot,** а **fundamental platform для autonomous agents**
- **Один технологический стек** = multiple products в разных доменах
- **Investor-grade «единорог»** что solves problems гигантам
  недоступные потому что они застряли в text-to-text парадигме

**Это не для близжайших phases.** Group L — **vision artifact**
showing potential направление. Implementation требует coordination с
domain experts (compiler / trading / robotics) что beyond solo dev.

**Но архитектурно — abstractions уже сейчас supported** через careful
naming + interface design. Phase 1-7 implementation should keep
domain-agnostic core принцип в mind, чтобы Group L не require rewrite.

**Effort:** Group L core abstractions (L1, L2, L5 renaming + interface
extraction) ~10-20ч **as part of regular Phase 4-6 work**. Domain
applications (L3, L4) — separate projects each.

**ROI:** highest possible if successfully demonstrated. ProgramBench
>0% would be **historically notable** (first to break, через
non-conventional architecture).

#### L7. Architectural commitment — закладываем universal principle сразу

**Critical decision point.** Universal capability должна быть **architecturally
enabled с самого начала Phase 1**, не deferred к hypothetical Group L
implementation. Reason: **retrofit later требует rewrite**, и cost
экспоненциально растёт по мере implementation domain-specific code.

**Это не означает wholesale rename** к domain-agnostic terms сейчас.
Personal AI focused naming (`PersonalState`, `User`, `HRV`) **остаётся**
для clarity в primary use case. **Universal principle закладывается
через discipline architectural boundaries**, не через premature
generalization.

**5 принципов что enforce starting Phase 1:**

**1. Sensor input через unified adapter pattern.**

```python
# Already есть в sensor_stream — extend pattern formally
class SensorAdapter(Protocol):
    def encode(self, raw: Any) -> StateVectorContribution: ...
    def metric(self) -> str: ...  # axis it primarily contributes to
```

Adding modality = new adapter implementation. **Core sensor stream код
не меняется.** HRV, EEG, gaze, voice — все adapters. Если завтра
binary trace adapter — same interface.

**Phase 3 enforcement:** B1/B2/B3 (multi-modal sensors) added through
adapter pattern, не через core sensor_stream changes.

**2. State updates polymorphic.**

```python
class IStateModel(Protocol):
    def update(self, observation: StateVectorContribution, pe: float):
        """Bayesian / Hebbian update — посterior shifts toward observation
        weighted by precision."""
    
    def predict(self, context: dict) -> StateVector:
        """Generate prediction для current context."""
```

`PersonalState` остаётся implementation для personal AI domain.
**Code domain (ProgramBench) добавит** `CodeArchitectureState`. **Core
update mathematics same** — Bayesian conjugate update.

**Phase 1-2 enforcement:** PersonalState API в spec описывается через
generic update/predict semantics. Domain-specific axes (gain, hyst,
etc.) — это **values** posterior keeps, не fundamental shape API.

**3. Energy landscape configurable.**

```python
class EnergyLandscape(Protocol):
    def U(self, state: StateVector) -> float:
        """Domain-specific objective. SDE walks toward minima."""
```

Currently energy implicitly shaped через PersonalState posteriors.
**Make explicit:** energy landscape = parameter to `WaveResonator`,
не hardcoded.

- Personal Baddle: `U(x) = sync_error(x, target_user_state) + free_energy(x)`
- ProgramBench: `U(x) = trace_distance(g(x), target_binary_traces)`
- Trading: `U(x) = -profit(x) + risk_penalty(x)`

**Phase 5 enforcement:** Group G generator (G1 SDE walk) takes energy
landscape as parameter. Domain-agnostic SDE machinery, domain-specific
objective.

**4. Generative model interface.**

```python
class GenerativeModel(Protocol):
    def generate(self, state: StateVector, context: dict) -> Action:
        """От state vector к action / output / hypothesis."""
```

Personal Baddle: `state → response text` через LLM с state-conditioned
prompt. Code domain: `state → architectural hypothesis → code →
compile`. Same interface, different content.

**Phase 4 enforcement:** Wave-mediated interaction (A1) builds
generative model **abstract**, не tied к LLM specifically. LLM = одна
implementation. Code generator = другая. Robot motor controller =
третья.

**5. Memory layers domain-agnostic.**

Wave layer (substrate posteriors + LoRA adapter) — already
domain-agnostic. Stores **structure**, не content-specific.

Graph layer (existing memory) — declarative tool, applies к any
domain. Personal Baddle stores conversation nodes; code domain stores
architectural decision nodes; trading domain stores market regime
events. **Same graph primitive**, domain-specific node attributes.

**Phase J enforcement:** memory layer interface не assumes user-specific
schema. Node attributes pluggable per domain.

#### L8. Per-Phase universal preservation checklist

Each Phase должна explicitly preserve abstractions:

| Phase | Universal preservation requirement |
|---|---|
| **Phase 1** read-only foundation | `serialize_user()` becomes `serialize_state(domain)`. Soul file format domain-tagged. State vector format published as ISO-Wave-State spec (E2). |
| **Phase 2** queryable | C1-C5 endpoints take state vector / probe abstraction, не assume user query semantics. Recall returns generic «moment fingerprints», domain interpretation в caller. |
| **Phase 3** multi-modal | Each sensor implements `SensorAdapter` interface. Adding modality = new adapter, **zero core code changes**. |
| **Phase 4** wave-mediated | Generative model interface abstract. LLM = одна implementation. Prompt conditioning через state vector projection — domain-agnostic mechanism. |
| **Phase 5** generator | SDE walk takes energy landscape as parameter (L2). Rollout scoring через generic Free Energy formula. |
| **Phase 6** simplification | Generic dissonance detector (D1) — works on any PE channel, не user-specific. Modes blend через named_state proximity — naming generic. |
| **Phase 7** federation | State vector exchange protocol (E2) format domain-aware. Multi-domain federation possible (один user's Baddle + другой domain's agent в communication). |

**Если phase work нарушает abstractions** — flag в commit, justify
domain-specific shortcut, **estimate retrofit cost** when other domains
land.

#### L9. Naming strategy — pragmatic dual

**Не renaming wholesale.** Personal AI Baddle = primary use case,
naming reflects это. **Internal abstractions documented** что enable
universal capability:

| User-facing (Baddle context) | Internal abstraction | Domain example |
|---|---|---|
| `User` | `TargetEntity` | Binary, market, server, robot |
| `PersonalState` | `ResonatorState` | CodeArchitectureState, MarketState |
| `HRV stream` | `BodySensorStream` (instance of `SensorStream`) | BinaryTraceStream |
| `Personal posteriors` | `Domain posteriors` | Code architecture posteriors |
| `User Baddle` | `Wave agent` (instance) | ProgramBench agent, Trading agent |

**Implementation:** keep concrete names в Baddle code. **Document
abstract interfaces** что они implement. **Group L1** later replaces
concrete names с abstract где appropriate, но это **clarification work,
not architectural change** because abstractions already в place.

#### L10. ROI of upfront commitment

**Cost upfront** (Phase 1-7 with discipline):
- ~20-30% extra design time per phase (interface extraction, parameter
  abstraction)
- Documentation overhead для abstract layers

**Cost retrofit** (если defer):
- Wholesale rewrite when first non-personal domain lands (~30-50% всего
  Phase 1-7 work)
- Tightly coupled patterns harder unwind
- Risk that retrofit blocked by accumulated tech debt

**Conservative estimate:** upfront discipline saves ~50-100ч когда
second domain (ProgramBench / trading / etc.) implementing.

**Practical commitment:** **review every phase implementation against
L7 5 principles + L8 checklist**. If pattern violates — refactor before
landing. **Не optional**, **architectural standard**.

**Bottom line:** Universal capability — **not separate phase Group L
implementation, а architectural property что preserved through every
phase**. Group L formalize naming + adapter packaging happens later
**naturally** because foundations laid correctly.

---

## Refined architectural framing

Synthesized после initial draft. **Это переоформление, не new ideas** —
clarifies framework что underpins всё выше.

### 7-stream organization (вместо flat «multi-modal»)

Currently «multi-modal» framing flat — все signals равноправны. Better:
**3 distinct streams с разной ролью** (matches active inference
literature: exteroception / interoception / proprioception):

```
World stream:   gaze video (B2b) + ambient audio + incoming text
                → «что в окружении сейчас»
                → объекты, scene, conversation context

Body stream:    HRV + EEG + facial expression + voice prosody + pupil
                → «состояние тела»
                → внутренние ритмы, arousal, fatigue

Self stream:    user typed messages + clicks + actions (modes, completions)
                → «explicit намерения»
                → conscious behavior, declared goals
```

Каждый поток feeds dedicated PE channel. Дissonance возникает когда
streams **не coherent**: body relaxed + world chaotic + self frustrated
→ dissonance pattern «environment doesn't match body state». Currently
Baddle has 4 PE channels (hrv/chat/plan/capacity), но они не organized
по этим streams. Reorganize → cleaner.

### Multi-scale state — slow / mid / fast (explicit)

Real biology has **separate frequency bands** для разных processes.
Baddle currently conflates them. Wave layer должен treat explicitly:

| Scale | Period | Что captures | В Baddle сейчас |
|---|---|---|---|
| **Slow** | days-weeks | personal traits, baseline calibration | personal posterior |
| **Mid** | minutes-hours | mood, capacity, fatigue cycles | EMAs (но conflated) |
| **Fast** | seconds-subsec | gaze, micro-arousal, instantaneous PE | sync_fast (частично) |

Each scale has own update rate, own resonance dynamics:
- Slow: Bayesian posterior update on aggregated daily summaries
- Mid: EMA с decay 0.9-0.95 (текущее)
- Fast: instantaneous attention pointer, no smoothing

Cross-scale coupling (см. G3) captures harmonics — fast PE spike
sustained → mid arousal increases → если pattern repeats → slow
posterior shifts baseline.

### Inverse problem (C3) = conditioned retrieval, не gradient search

Original C3 framing predполагал gradient search в state space —
computationally heavy и unstable. **Cleaner:** Action Memory уже
хранит `(state_before, action, state_after)` triples. Inverse query:

```
User: "как войти в flow?"
↓
Encode "flow" → target_state vector
↓
Retrieve from Action Memory: actions where state_after ≈ target,
sorted by similarity (cosine over state vectors)
↓
Filter: only actions feasible from current state
(state_before ≈ current_state)
↓
Suggest top-k actions
```

**Просто retrieval с двумя cosines.** No gradient, no inverse model
needed. Использует data Baddle уже собирает. Effort drop с ~5-7ч до
~2-3ч. Predictively честно — рекомендуем что **actually работало
для тебя**, не theoretical optima.

### Personal layer = LoRA adapter, не custom Hebbian

Conversation Qwen showed manual numpy weight updates. Modern ML:

- **Frozen world models:** CLIP / SigLIP (vision), Whisper (audio),
  small LLM (text). Encode world knowledge.
- **Personal adapter = LoRA** (~10-50MB) поверх. Trains на твоих
  interactions through gradient descent.
- **Soul file = adapter weights**. Portable, encryptable, single-file.

```python
# Pseudocode
base_clip = load_frozen("clip_vit_b32")        # World vision knowledge
personal_adapter = LoRA(base_clip, rank=8)     # Tiny personal layer
personal_adapter.fit(my_gaze_data)              # Hebbian-like через gradient
torch.save(personal_adapter, "soul.pt")         # 30MB portable file
```

Multiple LoRAs **компонируются**. Mode adapters (work/rest/creative) —
отдельные LoRA, blendable runtime.

**Hybrid с existing PersonalState:**
- PersonalState posterior — explicit substrate axes (current,
  transparent, debuggable)
- LoRA adapters — high-dim semantic patterns (gaze content, voice
  timbre, text style)

Both contribute к state vector. Posterior — interpretable scalars.
LoRA — black-box semantic embeddings. **Complementary, не replace.**

### Active Inference framework — explicit naming

**Friston's Active Inference** уже underlies Baddle implicitly:
- РГК = generative model of self
- PE channels = prediction errors
- Capacity zones = available free energy
- Action selection = minimize expected free energy
- Posterior update = Bayesian inference

Just **never named explicitly** в коде/docs. Naming clarifies single
optimization objective: every component contributes к minimizing free
energy. Это **one principle что unifies всё** — sensors, posteriors,
actions, generation, memory query, response filtering.

Practical implication: design new components asking «как это снижает
expected free energy?». Если не даёт ответ — component не нужен.

### State-space model framing — wave layer compute

Conversation Qwen'а assumed LLM as primary tool. Modern alternative
(2023+): tiny **state-space models** (Mamba, S5, RWKV) handle long
sequences efficiently без attention quadratic cost.

Implication для Baddle:
- Wave layer как small SSM (~50MB) processing streaming inputs
- LLM (16GB) called **only когда нужен fact retrieval** или generative
  response
- 95% interaction handled state-space-only — instantaneous latency,
  no API calls

Это меняет economics. LLM becomes expensive **specialized tool**
invoked sparingly. Wave layer always-on, lightweight. На современном
hardware (M3 / RTX) wave layer real-time локально.

### Идеальная архитектура — synthesized

```
                          ┌─ World stream (gaze + audio + text in)
                          │     ↓ frozen encoders (CLIP/SigLIP/Whisper)
                          ├─ Body stream (HRV / EEG / face / voice)
INPUTS  ───────────►──────┤     ↓ sensor adapters
                          ├─ Self stream (user msg / actions / mode)
                          │     ↓
                          ▼
                  ┌────────────────────┐
                  │  Multi-scale state │
                  │  - slow (posteriors)
                  │  - mid (EMAs)
                  │  - fast (PE pointers)
                  └────────┬───────────┘
                           │
                           ▼
                  ┌────────────────────┐  ◄────┐
                  │ Personal adapter   │       │
                  │ (transition model) │       │ Generator (G1-G6)
                  │ + LoRA, ~30MB      │       │ injects spontaneous
                  └────────┬───────────┘       │ patterns
                           │                   │
                           ▼                   │
                  ┌────────────────────┐       │
                  │  Updated state +   │───────┘
                  │  predicted next    │  ← active inference loop
                  └─┬───────┬────────┬─┘
                    │       │        │
            ┌───────┘       │        └────────┐
            ▼               ▼                 ▼
      ACTION POLICY    LLM CONDITIONING    MEMORY QUERY
      (C3 inverse =    (state → prompt    (C1 resonance
      retrieval over   prefix + filter)   recall via
      action memory)                       cosine)
            │               │                 │
            └───────────────┼─────────────────┘
                            │
                            ▼
                     OUTPUT to user (or spontaneous emission)
```

**Размеры:**
- Frozen encoders: ~500MB-1GB total (CLIP/SigLIP/Whisper)
- Personal adapter: ~30MB (portable soul.pt)
- LLM: 16GB+ (called on-demand only)
- State vector: 256 bytes-1KB per snapshot

**Single objective:** minimize free energy (= maximize future
predictability of all 3 streams).

**Все existing Baddle components map в это:**
- РГК + PersonalState → multi-scale state node (slow scale)
- 4 PE channels → 3 streams reorganized (consolidate hrv+capacity →
  body, plan→self+world)
- Detectors → action policy module + dissonance generic (D1)
- Sensor stream → encoders
- LLM call → conditioned via state vector
- DMN cycles → generator loop (G1-G6)

**Migration:** не rewrite — **rename + add LoRA adapter slot + add
gaze stream + add generator loop**. ~70% уже есть, framework just
makes it coherent.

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

**Phase 5: generator + autopoiesis (active wave production).**
- G1 stochastic state evolution (Langevin SDE between inputs)
- G2 predictive rollouts (always-on candidate futures)
- G4 spontaneous question generation (information-gain driven probes)
- G5 counter-wave intervention (stuck pattern breaker)
- **G7 homeostatic energy regulator** (global energy_reserve gate
  Dispatcher — система respects own boundaries, declines heavy tasks
  при low reserve)
- **G8 novelty injection / exploration rate** (anti-stagnation —
  noise σ scales с stagnation duration, escapes local minima)
- ~20-30ч. **Это reframes DMN as continuous generator + adds
  autopoietic survival instincts** — closed-loop active system что
  «боится смерти, любит новизну». Most concept-radical phase: Baddle
  перестаёт быть reactive, обретает internal life + boundaries.

**Phase 6: simplification (если Phase 4-5 validate).**
- D1 generic dissonance detector (replaces ~half specific detectors)
- D2 old nodes embedding-only
- D3 modes UI as override-only
- D4 unified PE-derived urgency
- G3 explicit coupled oscillators между scales (refactor existing EMAs)
- G6 imagination via memory recombination
- ~15-20ч. **Replace existing** — first irreversible step.

**Phase 7: federation (long-term, после 2-го user).**
- E3 multi-user resonance
- Marketplace concepts

**Group H — Visualization layer (parallel к любой phase).**
Pure UI add, zero backend coupling, не блокируется ничем. Easy starter
pack (H1 sync_error 5-axis + H2 loop oscillator strip + H4 phase
coherence) = ~3-4ч single afternoon. Каждый viz independently
shippable. Visualization **accelerates validation** других phases —
sync_error shifts visible directly вместо inferring от numbers. Total
group effort ~25-40ч если все, но делается incrementally параллельно
основным phases.

**Group I — Health metrics (parallel + prerequisite Phase 4 validation).**
Большинство metric'ов derived от existing data, easy expose. Easy
starter pack (I1+I2+I3+I4+I20) ~3-4ч даёт daily review dashboard
foundation. **I22 Resonance score is hard prerequisite для Phase 4
A/B validation** — без него «does wave-mediated work better?»
remains subjective. Расstart Phase 4 only after I22 implemented +
2-week baseline данных collected. Total Group I effort ~25-35ч если
все.

**Group J — Storage & reconstruction (cross-cutting architectural
foundation).** Не отдельная phase — implementation incremental
через Phases 1, 3, 5. Phase 1 lays soul file format + privacy
architecture (J6+J8 ~3-5ч). Phase 3 adds per-modality storage
formats для каждого new sensor (J2 ~2-3ч per modality). Phase 5
optional adds generative reconstruction (J4 ~10-20ч). J3
resonance recall — Phase 1 part (~3-4ч).

Critical: **lossy by design** — fundamental architectural property,
не optimization afterthought. Это что enables **privacy через
storage** (raw discarded, only encoded persists) + **massive
compression** (12000× для video) + **biological memory analog**
(reconstruction not playback). Total Group J effort ~25-40ч spread
across phases.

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

## Existing Baddle через wave lens

Systematic walkthrough всех subsystems после wave-overlay reframe.
Surprise: **большая часть Baddle уже implicitly wave-native**. Wave
overlay не requires rewrite — это **explicit naming + small additions**
поверх existing investment.

### Уже wave-native (no changes needed, reframe docstrings)

| Subsystem | Wave interpretation |
|---|---|
| `substrate/rgk.py` `Resonator` | Прямо резонатор: 5 chem axes + R/C bit + balance(). Vector(), update_mode() — wave dynamics |
| `substrate/rgk.py` `_UserSubstrateProjection` | Posterior-projected resonator — `posterior.mean` IS wave amplitude per axis |
| `substrate/personal_state.py` PersonalState | Hebbian-канавка через Bayesian update. `update()` = «волны интерферирующие конструктивно усиливают друг друга» |
| `substrate/ema.py` EMA | Low-pass filter — wave smoothing. Trivially wave |
| `substrate/distinct.py` | Pairwise resonance similarity. `distinct(a, b) < tau_in` = phase-locked, `> tau_out` = anti-phase. Already wave language |
| `substrate/precision_map.py` | 4F + syndrome anchors = **resonance basins** в state space. Proximity vector = phase distance к каждому |
| `capacity/loop_engine.py` | **5 coupled oscillators!** R1_Flow, R2_Stress, B1_Homeostasis, B3_Recovery, B4_Calibration — каждый own dynamics. `select_dominant` lateral inhibition = phase competition. **Это Kuramoto-like architecture в чистом виде** |
| `capacity/policy_router.py` | Dominant oscillation → policy. Phase-locked behavior selection |
| `sensors/stream.py` | Unified wave input aggregator. Multi-source → weighted aggregate |
| `sensors/manager.py` | HRV manager — incoming body wave |
| `process/nand.py` | **Distinct-zone classification**: CONFIRM = phase-locked thoughts, EXPLORE = harmonics, CONFLICT = anti-phase. Already wave language |
| `process/dmn_runners.py` | DMN walks по графу — **default mode network wandering**. Existing generator-like behavior |
| `process/night_cycle.py` | REM consolidation = wave replay при sleep |
| `process/sentiment.py` | LLM-based valence inference = phase relative to neutral |
| `process/signals.py` | Signal envelope — wave emission pulse |
| `memory/state_graph.py` | Trajectory через state space — wave history |
| `memory/workspace.py` | STM scope — short-term resonance buffer перед crystallization в graph |
| `transfer/analogies.py` | Probe injection = resonance question что requires phase response. `deficit_kind` = identified weak harmonic |

**Главный обнаруженный insight:** `capacity/loop_engine.py` это **literally Kuramoto-style coupled oscillators** с lateral inhibition. 5 loops c distinct dynamics, dominant via competition. Уже implemented full active inference loop substrate.

### Natural extensions (small refactor / explicit naming)

| Subsystem | Что добавить |
|---|---|
| `substrate/modes.py` (14 modes discrete) | Continuous blend через named_state proximity (D3) |
| `substrate/horizon.py` CognitiveState | Multi-scale state explicit (slow/mid/fast в separate fields), коupled с loop_engine |
| `process/detectors.py` (14 detectors) | Generic dissonance dispatcher (D1) replaces ~half. Specific что remain — coherence_crit, plan_reminder, recurring_lag |
| `process/dmn_runners.py` | Reframe как continuous SDE generator (G1+G2). Currently 10-min discrete tick — make always-on background process |
| `process/nand.py` | Per-axis tau_in/tau_out (5D phase locking) instead of scalar. Already in spec design rationale |
| `process/cognitive_loop.py` heartbeat | Frequency-aware tick rate (slow when calm, fast when high PE) instead of fixed 60s |
| `memory/graph_logic.py` | Embedding-only old nodes (D2) — text reconstructable от resonance pattern |
| `transfer/analogies.py` | Information-gain driven probe selection (G4) instead of hand-coded deficit_kinds |
| `process/intent_router.py` | Phase recognition framing — which waveform user produces |
| `process/task_state_match.py` | Continuous fit score replaces state_bucket discrete |
| `storage/recurring.py` | Explicit period encoded as oscillator frequency. Recurring goal = persistent low-frequency oscillation |

### Mismatches / friction points

| Component | Mismatch | Wave fix |
|---|---|---|
| Mode picker UI (frontend) | User picks discrete mode, overrides state-derived inference | Mode dropdown becomes optional override; primary path = state-derived blend |
| Time-based scheduling (DMN 10мин, briefing 20ч) | Clock-driven, не state-driven | State-condition triggers — fire когда state ready (e.g. briefing когда morning posterior settled), not просто часов |
| `wake_hour` profile field | User-declared fixed hour | Derive от actual wake patterns (когда юзер actually starts producing input после long quiet) |
| User cone visualization | Только Baddle cone rendered, нет user cone | Cascade зеркал full — render obe cones + resonance overlap (already в Active candidates) |
| `_data/reset` legacy thinking | Discrete reset event | Wave: «reset» = directed counter-wave injection (G5), не wipe |
| Frontend mode switcher | Modal switch ceremony | Continuous blend — mode emerges from state, dropdown only override |

### Already-generator components (Group G partial implementation)

Surprise: Baddle уже имеет нескольких generator-like behaviors. **Не
emerge from current state** (G1 Langevin), но scheduled triggers что
produce output без user input:

| Component | Generator role | Что нужно для G1-G6 alignment |
|---|---|---|
| `dmn_runners._run_dmn_continuous` | Discrete DMN tick walks graph, emits bridge signals | Continuous SDE between input events (G1) |
| `dmn_runners._run_dmn_deep_research` | Deep research generation cycle | Rollout-based scoring (G2) instead of trigger conditions |
| `dmn_runners._run_dmn_converge` | Convergence emission | Same — rollout-based |
| `night_cycle.run_night_cycle` | REM consolidation, scout pumps, archive rotation | Already aligned. Reframe as resonance pattern crystallization |
| `pump.scout` | Scout exploration mode | Generator imagination function (G6) |
| `transfer/analogies.pick_analogy` | Probe selection с rate limiting | Information-gain selection (G4) |
| `process/suggestions.collect_suggestions` | LLM-based observation suggestions | Could route through generator scoring |

**Это значит generator существует partially**. Just discrete-ticked
instead of continuous, scheduled instead of state-driven, hand-coded
instead of free energy-derived. Phase 5 (generator) = **reorganization
+ continuous-ification** существующего, не green-field implementation.

### Surprise findings

1. **Loop engine = full Kuramoto dynamics implementation already.**
   `capacity/loop_engine.py` имеет 5 coupled oscillators с lateral
   inhibition. `select_dominant` = phase-competition winner. `B4_Calibration`
   loop adapts weights via Welford running stats — это и есть Hebbian
   learning rate over oscillation observations. **Этот код буквально
   wave architecture в чистом виде** — просто никогда так не назван.

2. **NAND already in wave language.** `distinct()` zones map directly
   к phase relationships. CONFIRM = phase-locked (merge). EXPLORE =
   harmonics (elaborate). CONFLICT = anti-phase (branch). Single
   algorithm для всех 14 modes — modes только switch thresholds. Это
   **physically correct** wave thinking model.

3. **State graph = wave trajectory log.** Каждый записанный state —
   point на trajectory через state space. State graph traversal =
   walking past wave shapes. Resonance recall (C1) — просто state
   graph similarity search.

4. **PersonalState evidence accumulation = literally Hebbian deepening.**
   Posterior precision growth = wave attractor basin становится
   глубже. Conversation Qwen'а manual numpy weight updates — Baddle
   уже имеет proper Bayesian version с CLT-light gates.

5. **Sensor stream = wave input pipeline ready.** Уже unified, multi-
   source weighted aggregator. Adding modality (EEG/video/audio) =
   adapter only.

### Что это значит для plan

Migration не «build wave overlay over reactive system». Migration =
**explicit naming what's already there + filling small gaps**:

- **Phase 1-3** (read-only, queryable, multi-modal) — pure additive,
  ~30-50ч total, использует существующую architecture
- **Phase 4** (wave-mediated interaction) — refactor LLM prompt path
  использовать state vector, ~10-15ч
- **Phase 5** (generator) — continuous-ification existing DMN /
  night_cycle / scout, ~15-25ч
- **Phase 6** (simplification) — collapse редundancies, ~15-20ч

Total **~70-110ч across phases**. Spread за месяцы, validation между
phases. **Каждая phase ships independently** — partial value at every
step.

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

Этот документ — **completion roadmap**. Implementation only after тех
долг + explicit decision что Phase 1 starts. Каждая phase ships
independently — partial completion даёт partial value, не all-or-nothing.

---

## Prototype findings (2026-05-08 session)

Двa prototypes в session: `wave_mvp/` (parametric reference) и
`wave_mvp_free/` (parameter-free relation-primitive). Parametric version
dropped после validation и переезда insights — wave_mvp_free is the
direction. Findings ниже captured из обоих prototypes — большинство
empirical observations apply к parametric run, parameter-free findings
в финальной секции.

### Default parameters spec'a NOT работали

Initial parameters давали generic «every session looks similar»:

| Parameter | Spec implied | Empirical finding | Tuned to |
|---|---|---|---|
| Frequency band | wide [0.5, 2.0] | Kc≈0.27, oscillators desync from frequency spread alone — sync impossible regardless of input | [0.95, 1.05] (Kc≈0.02) |
| W_internal coupling | random×0.01 | Effective coupling ~0.008 — negligible, sync never triggered | mean field 1/N (uniform all-to-all) |
| COUPLING_K | 0.1 | Below critical для wide freq, no sync ever | 0.3 (above critical) |
| W_in init | random fully | Modality info averaged через каждого oscillator — conflict detection теряется | (initially blocks; later random + Hebbian — see «Block W_in finding») |

**Lesson:** Kuramoto sync requires K > Kc = 2/π × σ_freq. С wide
frequency band σ ≈ 0.43, Kc ≈ 0.27 — defaults в spec были below threshold.
Tight band σ ≈ 0.03 → Kc ≈ 0.02, K=0.3 well clear. Sync emerges from
input coherence, не from noise floor.

Tuned values для reference:
- `COUPLING_K = 0.3` — above critical
- `Frequency uniform[0.95, 1.05]` — narrow band, predictable sync threshold
- `HEBBIAN_LR = 0.005`, `HEBBIAN_DECAY = 0.0005`
- `W_internal = 1/N all-to-all mean field`
- `persist_decay = 0.92` в encoder (~12-tick half-life)

### Block W_in finding — hand-coded specialization недостаточно biological

**First implementation:** W_in инициализирован с modality-specialized blocks
(oscillators 0-15 listen mainly text channels 0-7, 16-31 audio, etc.). Это
делало phase variance чёткий conflict detector между modalities.

**User pushback (correct):** «Inputs не надо делить отдельно — все волны.
Через каждый может поступать что угодно.» Hand-coded blocks не biological:
neurons не знают что они visual / auditory. Specialization должна emerge
через Hebbian учение от input statistics.

**Updated implementation:** W_in random uniform init. Hebbian с decay
(below) shapes structure через usage. Stable patterns reinforce; quiet
fade. Modality-like grouping (если useful для tasks) emerges naturally.

**Trade-off:** Phase variance больше не чёткий modality-conflict detector
(modality info averaged через каждого oscillator). Но architecturally
honest. Within-modality semantic disorder (chaos scenario) тоже weak signal
через global metric. **Phase variance остаётся modality-LEVEL dissonance
detector — не within-modality semantic detector.**

### Persistent channels: input — wave, не impulse

**Implemented:** `UniversalEncoder` с `persist_decay=0.92`. Когда modality
data missing, channels → last × decay вместо zero. Текст «calm» в tick 0
sustains через next ~12 ticks с slow fade.

**Effect:** Combined с Hebbian dynamics permits «слабому persistent» врезаться
через time accumulation. Input — wave с temporal extent, не delta function.

### Hebbian с decay = «канавки» dynamics

**Update rule:** `dw[i,j] = lr × state[i] × input[j] − decay × w[i,j]`

**Empirical engraving experiments** (engraving_test.py, equal total integral 100):

| Pattern | Peak | Final (after signal off) | Time to 50% peak |
|---|---|---|---|
| Strong burst (A=2.0 × 50 ticks) | 3.94 | 1.49 (decayed) | 24 ticks |
| Medium pulse (A=1.0 × 100 ticks) | 3.89 | 1.51 (decayed) | 49 ticks |
| Weak continuous (A=0.1 × 1000 ticks) | 3.14 | 1.90 (decayed после off) | 435 |
| Very weak persistent (A=0.05 × 2000 ticks, signal still on) | 2.52 | **2.52** climbing | 753 |

**Findings:**
- **Strong fast engraves** (24 ticks к 50% peak) но **fast decay after signal off**
- **Weak persistent slow rise** (753 ticks) но **never decays while signal continues** reinforcing
- **Long-term winner: persistence**, не amplitude
- Equal total integral does NOT guarantee equal final engraving — distribution matters
- Weak persistent с amplitude 0.05 (still on) overtook strong burst final value 1.49
  через sustained reinforcement

**Это и есть «канавки»** что concept предсказал: постоянная вода углубляет
даже маленьким потоком; редкий ливень делает дыру что зарастает.

### Closed-loop validated: text → wave → text reconstruction

`inverse_demo.py` demonstrates round-trip:

1. **Forward:** TimeOscillator running + StreamingTextAdapter (words sequentially
   delivered ~3 wps) → resonator integrates → memory stores tuples
2. **Reverse:** `memory.reverse_recall(final_state)` walks backward через
   chain — finds entry whose state_after ≈ probe (cosine top-1), takes
   entry.state_before as next probe, reverses for chronological order

**Results: 100% exact match across 6 test phrases (8-17 words):**
- 8-word semantic phrase
- 7-word excited phrase
- 7-word anxious phrase
- 6-word repeated («calm peaceful» × 3)
- 9-word random unrelated topics
- 17-word long sentence с «the» repeating

Каждое: exact_match=1.0, bag_overlap=1.0, order_preserved=1.0,
similarities 0.98-0.99.

**Why it works:** State trajectory naturally diverges (different phase
combinations per tick). Repeated words get different states due к time
evolution. `used_indices` set в reverse_recall prevents collision при
ambigous matches.

**Architectural proof:** wave overlay's claim что «memory может recover
input через resonance dynamics» — empirically verified в чистой форме.

### Streaming text adapter: words как wave events

**Insight (user's):** Текст не нужно превращать в звук чтобы быть
волной — words ARE waves через temporal sequential delivery.

**Implemented:** `StreamingTextAdapter` queues words, encode() per tick
returns current word's embedding для `ticks_per_word`, then transitions
к next или zeros. Phrase «calm relaxed peaceful» приходит как 3 word-events
во времени, не один static vector.

**Effect:** Phrase emerges from temporal pattern. Resonator integrates over
phrase delivery time. Cross-modal coherence trivial (audio prosody arrives
same tick as words). Memory richer — stores trajectory shape, не endpoint
snapshot.

### Time-conditional memory recall (Group F refinement)

**Implemented:**
- `recall_by_time(target_phase, top_k)` — cosine over 6-dim time_phase
  finds entries from similar (circadian, ultradian, infradian) intersection
- `predict_state_at_time(target_phase)` — average state_after of similar-
  time entries — TOD-conditional posterior через multi-period

**Use case:** «what usually happens по средам в это время» — function
от specific multi-period phase intersection. Useful для proactive
scheduling, anticipated state matching.

### Что НЕ доказано (caveats)

Honest caveats после implementation:

1. **No proven advantage над simple statistics для modality conflict
   detection.** `np.var(modality_means)` на rolling window detects audio-loud-
   text-calm conflict похоже без Kuramoto.

2. **Memory recall via 64-dim cosine — naive at scale.** Vector DB (FAISS,
   Pinecone) more efficient + accurate для thousands of patterns.

3. **Wave architecture's unique value (predictive rollouts, Hebbian online
   learning, time-conditional recall) не tested vs simpler alternatives.**
   Test scenarios verifying conflict detection — simple stats also handles.

4. **TextAdapter VideoAdapter — stubs.** Real production needs sentence-
   transformers (validated работает) + librosa + MediaPipe + CLIP. Heavy
   infrastructure; sign of life не guaranteed advantage.

5. **G8 exploration_rate logic implemented но никто не calls update**
   — нужен sync_error feedback из downstream layer. Stub ready, integration
   pending.

### Reusable atoms для Baddle (concrete integration)

Three drop-in components от prototype без architectural commitment:

1. **TimeOscillator class** → `src/substrate/time_oscillator.py` (~30 LOC).
   Substrate сейчас implicit time через `expectation_by_tod` EMAs. Explicit
   class даёт TOD predictive prior как separate concept.

2. **per_modality_variance / subgroup_phase_variance pattern** → расширение
   `personal_state.py` для tracking variance групп axes (chem / capacity /
   valence). Polite **debugging tool** для понимания calibration progress.

3. **SensorAdapter Protocol** → formalize existing `sensors/stream.py`. Не
   functional change, чистая documentation.

**Что НЕ reusable directly:**
- `MultiChannelResonator` core — fundamentally другой semantics чем `rgk.py`
  (Bayesian posteriors over chem axes ≠ Kuramoto oscillator network)
- `WaveGenerator` — Baddle's DMN runners + scout pump делают analogous
  через scheduled triggers, divergent architecture

**Recommended Baddle integration path:** не landing wave overlay в Baddle.
Existing detectors hand-coded под specific behaviors что юзер uses; emergent
wave dynamics — risky bet что может lose precision. **Keep prototype as
reference**, atomic integrations (TimeOscillator + per_modality variance +
Protocol). Defer Phase 4-7 wave overlay пока не появится конкретная боль
existing detectors не closes.

### Spec body updates implied

Sections что нуждаются в clarification после prototype findings:

- **Group B (multi-channel):** clarify что hand-coded modality blocks
  tested but found non-biological. Recommendation: random + Hebbian
  emergence, не block init.
- **Group F3 (TimeOscillator):** confirm wall-clock sync matters.
- **Group G (generator) G8 exploration_rate:** stub implemented, нужен
  sync_error feedback wiring.
- **Group C3 (inverse problem):** implemented как `recall_for_target` —
  cosine over state_after, не gradient search. Match concept «conditioned
  retrieval» из «Refined architectural framing» секции.
- **Phase variance metric:** clarify это **modality-level** dissonance
  detector, не within-modality semantic detector.
- **MVP path Step 0:** prototype implements core MVP — reference for
  any future Baddle integration.

### Parameter-free findings (wave_mvp_free, finalized)

После parametric refactor session обнаружили critical architectural fix
и затем pivoted к ontology-honest design.

**Architectural fix (parametric):** original step() использовал amplitude
coupling `external = W_in @ channels`. Это просто modulates angular velocity,
не phase-lock. Phase coupling Kuramoto canonical: `external[i] =
sum_j W_in[i,j] · sin(channel_phase_j − osc_phase_i)` pulls oscillator
phase toward channel phase. Это и есть biology — neuron entrains к
presynaptic firing phase, не amplitude.

**Multi-task generality demonstrated (parametric):**
- 4 conflict types (phase scramble / freq mismatch / partial decoh /
  temporal chaos) × 6 detectors
- Wave detector с phase coupling + freq-aligned routing держит AUC≥0.998
  consistently
- `anti_corr` baseline ломается на partial_decoh (AUC 0.005 — anti-correlated)
- Это validates wave-as-generalist vs naive-stats-as-specialists

**Parameter-free pivot:** через ontology v3 узлы [1] различие первично,
[4] A≠A внутренняя асимметрия, [8] время = счётчик стабилизаций — wave
architecture должна работать без magic strengths. Только topology и
relations.

**`RelationalResonator`** (wave_mvp_free/core.py) achieves 4/5 ontology
behavioral criteria без `K`, `lr`, `freq_band`, `noise`, `kernel_sigma`:
- ✅ A≠A (phase drift через recurrent W_internal)
- ✅ A≠B (pairwise differentiation preserved)
- ❌ Collapse (R ~0.11, weak — нужен STDP для symmetry breaking)
- ✅ Distinguishability (different inputs → different attractor signatures)
- ✅ Holography (W matrices retain pattern shadow)

**Demo functional:** wave_mvp_free/demo.py с PhaseTextAdapter +
PhaseMemory достигает **100% reverse recall на 7-word phrase** даже без
strong collapse — chronological sort of top-N circular-similarity matches
preserves order. Similarity values low (0.07-0.19 vs parametric 0.98+) но
functional.

**TimeWaves added:** circadian/ultradian/infradian phase channels coupled
к resonator через regular W_in mechanism. Periods — physical reality,
не tuning. `[8]` ontology realized.

**Что нужно для full collapse:** architectural ingredients (не magic
strengths) — STDP, heterogeneous excitatory/inhibitory types, homeostatic
synaptic scaling, multi-stream parallel input. Это biology adds, не
constants.

**Conclusion:** parametric prototype validated direction (architecture
correct, generality real). Parameter-free prototype validated ontological
honesty (4/5 criteria без magic, demo functional). Direction forward —
wave_mvp_free + biological architectural ingredients.

---

## Происхождение и framing

Conversation `Downloads/resonance.txt` (Igor + Qwen, 4500 lines) от
2025-09-XX заложил concepts:
- Резонатор-как-память (Hebbian-канавки)
- Personal layer ~40МБ vs World knowledge LLM
- Soul file portability
- ISO-Wave-State standardization
- Wave-mediated interaction между AI и user
- Dissonance detection через prediction error

**Igor затем partially реализовал это в Baddle** через Slices 0a-0g
(PersonalState + posteriors), Slice 5 (loop engine = coupled
oscillators), W14.5c (Signal dispatcher), W16.2 (analogy probes как
resonance probes). Substrate-level architecture **direct implementation**
этих ideas — РГК Resonator class, NAND distinct-zones, loop engine
Kuramoto-like dynamics, sensor stream wave input pipeline, PersonalState
Hebbian-канавки proper Bayesian version.

**Не довёл до конца:** upper layers — wave-mediated interaction,
multi-modal extension, queryable wave хранилище, continuous generator,
portability endpoints, simplification collapses. Этот документ
**inventarizes недозавершённое** и предоставляет discrete completion
roadmap.

Не «explore новую architecture» — **«verify and complete original
architectural intent»**. Substrate ratifies concept (3+ года
implementation подтверждает что подход работает); upper layers — natural
continuation что просто не пришёл из-за pragmatic stops (stack
менялся, focus shifted к immediate features, solo dev capacity limits).

Phase D drained (todo-20) расчистил codebase для concept completion —
это и был необходимый prerequisite. Тех долг был noise что mascировал
underlying coherence existing wave-native parts. Теперь они visible —
wave overlay можно строить explicitly.
