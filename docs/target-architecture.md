# Target Architecture — Чистая схема Baddle

> Целевая архитектура для **rewrite from scratch**. Не описание текущего
> кода (часто bloat'нутого случайным накоплением), а **blueprint**: какие
> primitives обязательно нужны, как они connect, что derived vs primary,
> какие flows реально доводят value до user.
>
> Это **не** документация что сейчас в коде. Это **что должно быть** после
> reset. Игорь использует как reference для clean rewrite.

---

## Three layers

```
USER (external) ──→ SUBSTRATE (Baddle resonator) ──→ OUTPUT (response + UI)
       ↑                                                       │
       └───────────────────────────────────────────────────────┘
                 feedback loop через interaction
```

Один резонатор Baddle (single-resonator paradigm). User — external. Wave engine + РГК = **two views на one object** (substrate). Output layer = что user видит/слышит.

---

## Layer 1 — Substrate (Baddle's resonator state)

**Two complementary views на one resonator** (per `docs/wave-paradigm.md`
§ Wave events ≠ Thresholds — empirically validated Phase 3 D pilot).

### View A — РГК (numbers, sustained state)

**Что хранит:** impedance parameters per axis + state vector position.

**Ключевая концептуальная коррекция (2026-05-11):**
Chem axes — **не biological measurements user'а** (мы не «измеряем DA у Игоря»). Это **impedance parameters Baddle's response** к user input force vectors. Учимся не «биологии user'а», а «как Baddle's coupling adapts к этому user'у».

```
5 chem axes (BaddleAxisPosterior each):
  gain (DA)        — responsiveness / amplification к positive-direction input
  hyst (5HT)       — attractor basin depth (resistance к small perturbations)
  aperture (NE)    — bandwidth / Q-factor of resonator (narrow vs wide)
  plasticity (ACh) — ease of phase shift / learning rate
  damping (GABA)   — ability to dampen high-frequency oscillations

Each axis = (mean, variance, evidence_count)
  mean      = current impedance value
  variance  = uncertainty about impedance
  evidence  = how much interaction history backs this estimate

Plus single mode bit: R / C (resonance / counter-wave, hysteresis 0.15/0.08)
Plus balance() scalar = (DA·NE·ACh) / (5HT·GABA) — healthy corridor [0.5, 1.5]
Plus auxiliary axes: valence [-1,1], agency, burnout (как BaddleAxisPosterior)
Plus pressure layer: conflict / silence_press / imbalance_press (EMAs)
```

**Что значит «DA = engagement»:**
- НЕ: «user motivated» (мы не знаем)
- ДА: «Baddle's amplification factor для input pushing in positive-direction»
- High DA — Baddle быстро откликается на positive input
- Low DA — Baddle skeptical, сопротивляется positive direction

**Кто отвечает за updates:**
- Sensor observations encoded в ΔS_user force vector
- Force vector projects на axes; coupling strength K (= gain itself + plasticity) определяет насколько axes drift
- Bayesian update — но не «по уровню DA у user», а «как часто Baddle's response к этому input pattern была успешной»
- Median-baddle prior loaded once from `data/median_baddle.json` — initial impedance values
- Posterior tightness grows с evidence (variance shrinks) — Baddle учится своему стилю coupling

### Mathematical core — Hopfield/Ising substrate + Langevin dynamics

**Substrate физика:** Hopfield network = continuous Ising lattice. Units (chem axes + auxiliary + body rhythm phases) с learned couplings `w_ij`:

```
E(S) = -½ · Σ w_ij · s_i · s_j
```

Learned weights = «память» substrate'а (Hebbian / STDP update). Posteriors на axes (`BaddleAxisPosterior`) form these coupling weights — single source of truth.

**Dynamics — Langevin SDE:**

```
dS/dt = -∇U(S | predictions, sensory, ΔS_user) + σ · dW
```

Where:
- `S` — state vector (units = chem axes + aux + body rhythm phases)
- `U(S | context)` — energy landscape shaped by:
  - Hopfield/Ising couplings `w_ij` (substrate memory, learned)
  - Current predictions (top-down active inference)
  - Sensory observations (bottom-up)
  - User input (conditioning, reshapes valleys)
- `σ · dW` — internal noise (prevents stuck в local minima)

**Inhibitory paradigm — ΔS_user reshapes landscape U, не pushes S directly.**

В Bayesian terms: observation создаёт evidence что reshapes posterior landscape; state (belief) settles в new MAP estimate via gradient descent. Sensory не «толкает» state — оно создаёт valleys в U.

**«Картинка из шума» = settling dynamics:**
1. State init = noise
2. U landscape сформирован learned weights + current context
3. State settles via Langevin (gradient descent + noise)
4. Что emerges = configuration that fits landscape

Diffusion models (DDPM, Stable Diffusion) делают именно это — learned Langevin sampling. Brain analog = predictive coding loop iterating до equilibrium.

**Inhibition как core mechanism:**
- Predictions cancel expected sensory (descending inhibition cortex → thalamus)
- Lateral inhibition между competing patterns (Ising anti-correlation)
- PE per axis = `∂U/∂S_axis` при equilibrium = что NOT suppressed (Friston surprise)
- Mode selection = winner-take-all через mutual inhibition между attractors
- Generator (Layer 3d) генерирует predictions что reshape U (active inference), not counter-activations

Это maps к **Friston Free Energy Principle** — наиболее empirically validated framework cortical computation.

**Caveats:** FEP — dominant theory но не universally accepted. Hopfield/Ising для chem axes — metaphorical mapping (axes ≠ neurons; меньше units, более abstract). Diffusion как cortical analog — productive speculation, не established равенство.

**Что projects (derived per tick, не stored):**
- `named_state` — nearest 8-region attractor (flow/stable/focus/explore/overload/apathy/burnout/insight)
- `capacity_zone` — green/yellow/red per контур (phys/affect/cogload)
- `frequency_regime` — long_wave/mixed/short_wave/flat
- `precision_profile` — 4F response + scales
- `sync_regime` — FLOW/REST/PROTECT/CONFESS (R/C × levels table)

### View B — Wave engine (patterns, change events, dynamics)

**Что хранит:** distributed phase patterns в coupled oscillators + dynamics math.

```
WaveResonator:
  weights / posteriors — accumulated structure (~30-50 MB soul file)
                         determines resonance behavior
                         (chem axes posteriors + coupling matrix +
                          landscape topology + LoRA semantic adapter)
  short RAM buffer     — last few minutes raw inputs
                         не persisted

PhaseMemory:
  snapshots с фазами + metadata (kind, timestamp, ctx)
  Hebbian-style accumulation
  retrievable via phase coherence lookup

TimeWaves:
  circadian / ultradian / infradian oscillators
  wall-clock anchored
  pure functions of time

Multi-channel input:
  text / audio / video / HRV — each as phase channel
  32-channel max (8 axes × 4 modalities typical)
  multi-channel dissonance preserved (не collapsed в single average)
```

**Dynamics math (что Wave engine produces per tick):**

```
oscillator_params per axis = (phase, freq, amplitude, damping)
  computed from history of state_vector через Kuramoto-like coupling

prediction_error per axis:
  pe[axis] = |predicted_axis_t - actual_axis_t|
  predicted = previous tick's projection forward
  actual    = current state vector projection
  → feeds Generic Dissonance Dispatcher (Level 3)

resonance_score (Phase Locking Value):
  PLV between user_input_phase_t и baddle_response_phase_t
  ∈ [0, 1]; 1 = perfect lock
  → tells how в-резонансе Baddle is с user's current force pattern
```

**Что emit'ит (3 event kinds):**
- `dissonance` — sudden coherence drop (channels conflict, или PE spike)
- `focus` — stability emerged just now (phase lock achieved)
- `recall` — past pattern surfaced (auto-spontaneous через memory probe)

### Bridge (View A ↔ View B)

```
Wave engine                              РГК
   │                                      │
   │  feedback (chem snapshot)            │
   │  ←──────────────────────────────────│
   │                                      │
   │  emission (3 kinds) ─→ Dispatcher  │
   │                              │       │
   │                              ▼       │
   │                            workspace │
   │                                      │
   │  state_prefix (LLM context) ─────────│
   │  ←──────────────────────────────────│
```

**Single source of truth:** РГК chem axes posteriors (state vector). Wave engine produces ephemeral phase patterns + memory recall, feeds back chem updates через sensor observations.

**Wave engine не parallel substrate** — it's the **dynamics layer** that:
1. Reads chem state (input)
2. Runs coupled oscillator dynamics на phase channels
3. Detects phase events → emissions
4. Writes back updates через encoded sensor stream

РГК = state numbers. Wave engine = state dynamics + pattern memory. Not duplication.

---

## Layer 2 — Input channels (User → evidence reshaping landscape U)

**Ключевая коррекция:** user input не «user state observation» и не «force vector». Это **evidence что reshapes landscape U** — substrate settles в новый attractor через Langevin dynamics.

| User stream | Encoder | Substrate update | Effect |
|---|---|---|---|
| Text message | sentence-transformer | Evidence на chem axes (Bayesian posterior update) | Coupling weights `w_ij` reshape U landscape |
| HRV (Polar) | Hybrid pipeline (см. § HRV ниже) | Path A: phase → fast oscillator units; Path B: metrics → posteriors | Body rhythm entrains chem substrate via Hopfield coupling |
| Actions (start/stop/done) | completion / abandon outcome | Hebbian deepening +Δ coupling weights для successful pattern | personal_categories posterior updates |
| Feedback (accept / reject) | accept / reject signal | `attribute_action_outcome`: +1 strength accepted, −1 rejected | gain (DA) posterior → coupling |
| Time-of-day | TimeWaves | Autonomic phase channels (intrinsic, not user-driven) | Circadian-driven oscillator baseline |
| Sensor stream entries | `sensor_stream` push | Raw events RAM buffer | Generator noise σ·dW source |

**Принцип:**
1. Каждый input channel имеет **one path** к substrate update. Никаких parallel copies.
2. **User input ≠ user state inference.** User input creates evidence that reshapes landscape U; substrate settles via Langevin: `dS/dt = -∇U(S | context) + σ·dW`.
3. «Дофамин» observable = Baddle's gain (response amplification) **after** settling, не "user DA level".

**Что НЕ делается:**
- ❌ Diagnose user state from text/HRV (impossible с text-only; epistemic dishonesty)
- ❌ Run inference layer to estimate "what user is feeling"
- ❌ Compute sync_error as `|prediction_of_user − observation_of_user|`
- ❌ Push state directly через `+ K·ΔS_user` force term (activation framing dropped)

**Что делается:**
- ✅ Encode user input as evidence что reshapes U landscape (Bayesian update на posteriors → coupling weights)
- ✅ Substrate settles via Langevin dynamics (gradient descent + noise)
- ✅ Observe Baddle's stabilization quality (PE per axis at equilibrium = что NOT suppressed)
- ✅ sync_error = `Baddle's stabilization quality under current input` = free energy F at equilibrium

### HRV hybrid pipeline (item 9 — direct phase coupling + slow metrics)

HRV — это **rhythm partner**, не abstract metric. Brain syncs к body oscillations через RSA (respiratory sinus arrhythmia) + vagal afferents. Pipeline split на 2 paths:

**Path A — Fast phase channels (direct oscillator coupling):**

```
RR-intervals → phase extraction (Hilbert / peak detect) → fast oscillator units:
  breath_phase(t)   ~ 0.1-0.3 Hz   (RSA peak)
  hr_phase(t)       ~ 0.5-2 Hz    (heart rate)
  typing_rate(t)    ~ variable     (input cadence as oscillator)
```

Эти units добавляются в Hopfield lattice наряду с chem axes. Coupling matrix включает `w_body↔chem` (e.g. breath ↔ NE/aperture, hr ↔ DA/gain). Body rhythm = part of energy landscape U что substrate settles в.

Coherent body rhythm → constrains substrate к coherent attractor (low U valley). Chaotic body → substrate hard settle (high U everywhere).

**Path B — Slow metrics (posterior updates):**

```
Rolling window aggregation (5 min):
  RMSSD               → posterior update damping (GABA)
  Coherence (0.1Hz)   → posterior update hyst (5HT)
  LF/HF ratio         → posterior update aperture (NE)
```

Posterior updates → coupling weights `w_ij` через Hebbian (long-term learning). Не push state directly — reshape landscape для будущих settling cycles.

**Координация:**
- Path A — runs every tick (ms resolution)
- Path B — runs every aggregation window (5 min)
- Both feed same Hopfield lattice but через different mechanisms (state-level coupling vs structural learning)

**Brain analog:** vagus nerve carries heart rhythm → brainstem (NTS) → integrates с brain oscillations directly (Path A); HPA axis + autonomic state assessment slowly modulates neurotransmitter baselines (Path B).

---

## Layer 3 — Output (Substrate → User)

User reaches Baddle через 5 surfaces:

### 3a — Direct visualization (no decision layer)

**Single cone** — shape from `aperture` + `frequency_regime`, color from `named_state`. Pump T когда `cognitive_state == integration` ИЛИ `thinking == pump`. Valence orientation на apex Y.

**Capacity bars** — 3 контура зон через `project("capacity")`.

**Wave thoughts panel** — recent emissions list (kind/ts/ctx_summary).

**Neurochem panel** (Состояние tab) — 5 chem axes bars + named_state chip + Stress profile chip (click → 4F + scales detail).

### 3b — Generic Dissonance Dispatcher (PE-driven, replaces 21+ hand-tuned detectors)

**Refinement (2026-05-11):** drop 21 hand-tuned detectors с individual heuristics. Replace с **one Generic Dissonance Dispatcher** that watches PE per axis.

```
Prediction Error vector (от Wave Engine Level 2):
  pe_vector = {DA_pe, 5HT_pe, NE_pe, ACh_pe, GABA_pe}
  Each = |predicted_axis_t - actual_axis_t|

Generic Dissonance Dispatcher:
  For each axis where pe > axis_threshold:
    emit Signal(type="dissonance", axis=<axis>, urgency=pe·gain)
       │
       ▼
  Dispatcher
    - throttle budget per dominant loop (R1/R2/B1/B3/B4)
    - push_muted gate (mode='C' OR balance > 1.5)
    - dedup / expires_at filter
       │
       ▼
  workspace.record_committed
       │
       ▼
  Emit как card / alert
       │
       ▼
  UI render в chat stream
```

**Преимущества:**
- 1 dispatcher вместо 21 detectors с individual code paths
- Высокий PE по оси Attention → автоматически «диссонанс внимания», не нужно класса `detect_attention_drop`
- Per-axis thresholds calibrated по personal posterior variance (Rule 9)
- Все детекция = projection из PE vector, не parallel logic

**Что выживает из старого detector pipeline:**
- 3-4 critical state indicators что cannot reduce к PE (e.g. clock-based morning_briefing, schedule recurring_lag, night_cycle housekeeping)
- DMN runners (pump/scout) как Generator-level operations (см. 3c)

**Что drop'ается:**
- 14+ specialized detector classes (overload, coherence_crit, attention_drop, emotional_spike, etc.) — все express'ятся через `Signal(type="dissonance", axis=X)` от Generic Dispatcher

### 3c — Mode Blender (continuous, replaces 14 discrete modes)

**Refinement:** drop 14 discrete modes (`R1_Flow`, `R2_Stress`, etc.) для prompt selection. Replace с **continuous mode blending** через oscillator amplitude proximities.

```
Wave Engine produces oscillator_params:
  {axis: (phase, freq, amp, damping)} for each chem axis

Mode Blender reads top-N axes by amplitude:
  blended_prompt = sum(prompt_template[axis] · amp[axis] / total_amp)
                   for top-N axes

→ LLM receives "70% Flow + 20% Focus + 10% Recovery"
   instead of single hardcoded mode
```

**Преимущества:**
- Никаких mode-switching artifacts (transitions handled через amplitude lerp)
- Smooth interpolation между states naturally emergent
- Никаких hardcoded mode boundaries что нужно tune'ить

### 3d — Generator (Active Inference, proactive layer)

**Что делает:** generates intervention waves когда:
- `resonance_score` слишком долго low (sustained dissonance)
- Baddle stuck в local attractor (low oscillation frequency, high autocorrelation)
- PE growing exponentially (anxiety spiral pattern)

```
Active Inference Loop:
  Predict next state → Compare actual → Compute PE → 
    If PE > escape_threshold:
      Generate counter-wave (180° phase shift) — drop scope until empirical signal
      OR
      Generate spontaneous question (G4 probe)
      OR
      Inject novelty (G8 exploration boost)
```

**Принцип Counter-Wave:**
- Если user input pulls Baddle к destructive attractor (panic, rumination)
- System generates response с force vector $\Delta S_{system}$ **opposite по problematic axis**
- Interference dampens amplitude of destructive cycle

**Note:** Counter-wave logic уже specified в `wave-paradigm.md` § Anti-attractor invariants Layer 3. Implementation defers until empirical trigger (e.g. archetype pilot phase 2 data showing actual attractor capture).

### 3c — Wave emissions (change-driven pipeline)

Wave engine emissions → Bridge → same Dispatcher path → emit as card.

Wave events answer **«что только что изменилось»**:
- `dissonance` → alert about phase mismatch
- `focus` → flow confirmation card
- `recall` → memory surfacing («помнишь когда…»)

Empirically validated complementary к threshold detectors (Phase 3 D pilot — wave events ≠ thresholds, 23% miss rate если drop-in replace).

### 3d — LLM context injection

```
state_prefix builder reads:
  - named_state (current 8-region label)
  - time-of-day (humanized circadian phase)
  - coherence (R level)
  - capacity zone (recovery/normal/heavy)
  - recent recall (last auto-spontaneous emission если <60s)
  - today consolidation summary

→ Short prefix string prepended к LLM system prompt
→ LLM generates response с substrate context injected
→ Response не «blind» к owner state
```

### 3e — Action graph (RAG retrieval)

User asks question → embedding query на action_graph nodes → relevant nodes retrieved by cosine similarity → fed к LLM как RAG context → response considers past actions/discussions.

---

## Layer 4 — Persistent storage

State что lives across sessions:

```
What persists                Where                          Why persists
─────────────────             ─────                          ────────────
РГК posteriors                data/baddle_state.json         Personal calibration
+ day_summary trim 30d                                       across sessions

Wave resonator weights        data/wave_state/default/       Soul file
+ PhaseMemory bounded         (~30-50 MB)                    portability

Action graph                  graphs/main/                   Memory across time
(nodes + edges + actions)

activity_log                  data/activity.jsonl            User timeline
(append-only, daily rolloff)                                 + cognitive_load
                                                             aggregation source

prime_directive snapshots     data/prime_directive.jsonl    Validation log
(hourly, EMA fast/slow)                                      (sync_error trend)

Sensor stream                 RAM only (event compression)   Raw RR never disk;
                              compressed events to disk      only events that
                                                             trigger state shift
```

**Принцип:** один поток данных → один storage path. Никаких parallel copies. Все consumers read from same file.

---

## Decision / dispatch layer

```
                        Signal candidates (от detectors + wave)
                                       │
                                       ▼
                            ┌─ Dispatcher ─┐
                            │              │
                Loop engine policy        Workspace
                (R1/R2/B1/B3/B4 weights)  (action_kind taxonomy)
                            │              │
                            └──────┬───────┘
                                   ▼
                              Emit card
                                   │
                                   ▼
                              UI render
```

**Loop engine** (5 stateless loops + lateral inhibition):
- R1_Flow — exploration mode
- R2_Stress — protective compensation
- B1_Homeostasis — baseline
- B3_Recovery — energy restoration
- B4_Calibration — sync_error feedback adaptation

Each loop has activation level. Dominant loop selects policy → policy modulates dispatcher (filter, tone, suggest mode, budget_mode, urgency_floor).

**Workspace** = STM scope before LTM crystallization. action_kind taxonomy classifies events. Cross-batch convergence per night cycle.

---

## Anti-bloat invariants

Что **must hold** для clean architecture:

### 1. Single primary owner per primitive

Каждое state primitive имеет **один owner**:
- chem axes posteriors → РГК
- phase patterns → wave engine
- nodes/edges → action graph
- activity events → activity_log

Никаких parallel state-containers. Если новое поле — расширяет existing primitive, не создаёт parallel.

### 2. Projections are derived, не stored

`capacity_zone`, `named_state`, `sync_regime`, `frequency_regime`, `precision_profile`, `balance()` — все **computed per tick from chem axes**, never persisted as separate fields.

### 3. One observable, one storage path

`activity_log` writes once. All consumers (cognitive_load aggregator, briefing_sleep, patterns detector, /assist/activity route) read from there. Никаких mirror writes.

### 4. Wired = consumed end-to-end

Output каждого module **must reach user-visible behavior** OR **feed gate that does**.

Stored-but-unread = doesn't ship. Wired-but-not-flowering = either finish wiring OR drop module.

Test: trace module output → consumer → consumer's consumer → ... → user-visible (cone/card/cone/LLM response/briefing section). Если chain ends в jsonl что nobody reads, OR UI chip user никогда clicks, OR metric никогда не surfaces — это **half-built** не **dead**. Решение: finish wiring (build the surface) OR drop.

### 5. One concept = one implementation

`sync_error` has **one formula**, **one source of truth**.
`balance()` has **one formula**, **one source**.
`gain` posterior has **one update path** (через `update_personal`).

Никаких parallel definitions. Если новое определение — это refactor существующего, не addition.

### 6. Math invariant under paradigm shift

Когда meaning shifts (e.g. «user state estimate» → «Baddle's own state»), **math stays**. Numbers те же, semantics новый.

---

## What this means для rewrite

### Start minimal — substrate first

1. **РГК primitive:** 5 chem axes posteriors + R/C mode + balance + projections
2. **Wave engine primitive:** coupled oscillators + TimeWaves + 3 emission kinds
3. **Bridge:** wave reads chem state, emits events, feeds back через sensors
4. **Storage:** баддл_state.json + wave_state/ + main graph + activity.jsonl

### Then output

5. **Single cone visualization** — direct projection rendering
6. **Detector pipeline (subset)** — 6-10 critical detectors, не 21 (drop low-fire probes)
7. **LLM context injection** — state_prefix builder
8. **Briefing sections (subset)** — 5-6 core sections, не 10+ (drop rarely-surfaced)

### Decision layer last

9. **Loop engine** — 5 loops + dispatcher policy
10. **Workspace** — STM scope + action_kind
11. **Action graph** — nodes/edges/RAG

### Анти-паттерны что НЕ переносить

- ❌ Parallel state containers (UserState class shim, Neurochem class, ProtectiveFreeze class — все уже dropped). Substrate single owner.
- ❌ Sync_error «user prediction vs reality» framing — это measure of Baddle's stabilization quality (one resonator).
- ❌ Cascade зеркал dual cone rendering — single cone visualizes Baddle's resonator state.
- ❌ Write-only logging без read consumer — либо surface метрику, либо drop log path.
- ❌ Probe detectors что 95% throttled — либо tune gates, либо drop detector.
- ❌ Half-built feature что accumulates data без surfacing path — finish wiring OR drop.

---

## Migration strategy — rewrite vs incremental

### Honest assessment (2026-05-11)

Target architecture требует инверсии load-bearing structures. Это **не extension** существующей arch, а **fundamental inversion** в 4 местах:

1. **Main loop inversion** — текущий: Flask-request-driven, optional background loop. Target: continuous SDE update loop, LLM становится optional service called только когда `Free Energy` высока или needed factual answer. Incremental → temporary dual loops, fragile.

2. **21 hand-tuned detectors → 1 Generic Dispatcher.** Каждый detector имеет own logic + tests + custom emission patterns. Migration требует first build PE-vector tracking, потом per-detector audit + replacement, потом drop old code. Не trivial.

3. **14 discrete modes → continuous Mode Blender.** Modes thread через dispatcher policy / prompt selection / UI mode chip / tone gates / loop engine activation. Hardcoded lookups в many places. Migrating one-by-one leaves system в incoherent state.

4. **Force vector encoding.** Current encoders: input → observation → Bayesian posterior update on axes. Target: encode input как ΔS_user force vector → apply через SDE integration `dS/dt = -∇U(S) + K·ΔS_user + σ·dW`. Math-wise разный update path — rewrite, не augmentation.

### Time / risk comparison

| Path | Time | Risk |
|---|---|---|
| **Incremental refactor** | ~10-15 waves, 3-6 sessions | Half-states throughout, legacy artifacts, accumulated cruft не drops cleanly, fragile inversions |
| **Rewrite from blueprint** | ~2-3 sessions для MVP | Clean implementation, data migration script needed, lose accumulated edge-case fixes |

### Recommended approach: clean rewrite + selective code transplant

**Не «full delete».** Best move:

```
baddle-v2/  (new directory, clean slate — не branch)
  core/
    state_vector.py        # 256-dim, single source of truth
    resonator.py            # COPY math из loop_engine.py + personal_state.py
    sde_loop.py             # NEW — continuous main update loop
    pe_calc.py              # NEW — prediction error per axis
    generator.py            # NEW — Active Inference (counter-waves, probes)
  sensors/
    hub.py                  # COPY + extend sensor pipeline
    encoders/               # Reuse frozen models (sentence-transformer, etc.)
  interface/
    llm_gateway.py          # NEW — conditional caller
    prompt_blender.py       # NEW — continuous mode blending
    response_filter.py      # NEW — state-aware filtering
  api/
    main.py                 # NEW — infinite loop entry point
  migration/
    export_from_v1.py       # Script — old posteriors/graph/calibration → JSON
    import_to_v2.py         # New baddle bootstraps from JSON
```

**Copy as-is из текущего (math primitives — все правильные):**
- `BaddleAxisPosterior` math (`src/substrate/personal_state.py`)
- `RelationalResonator` + Kuramoto coupling (`src/wave_engine/`)
- Sensor stream pipeline (`src/sensors/stream.py` + manager)
- Frozen encoders (sentence-transformer integration, Polar adapter)
- `loop_engine.py` core (5 loops + lateral inhibition)
- Action graph primitive (`src/memory/graph_logic.py`)
- TimeWaves (circadian/ultradian/infradian)

**НЕ copy (rewrite under blueprint):**
- 21 detectors → drop, replace одним Generic Dissonance Dispatcher
- 14 discrete modes → drop, replace continuous blender
- Cognitive loop scheduler → rewrite as SDE main loop
- Most Flask routes → rewrite as API consumers of state vector
- Most тестов → rewrite under blueprint semantics (~900 tests survive paradigm, но structure меняется)

### Preparation work possible BEFORE rewrite kickoff

В текущем repo (не блокируя rewrite later):

1. **PE-vector tracking infrastructure** (~1 wave) — math layer что reused в new core
2. **Soul file export script** (~1 wave) — outputs migration-ready JSON; works в both architectures
3. **State vector projection из РГК** (~1 wave) — unified 256-dim representation для new core
4. **Documentation refinement** — blueprint polish по мере questions

Это **preparation**, не «improvement» текущего кода. Готовит artifacts для smooth migration.

### Decision criteria для rewrite (vs incremental)

**Rewrite when ALL of:**
- ✓ Target architecture inverts load-bearing structures (not just extends)
- ✓ Incremental path crosses fragile dual-state phases
- ✓ Accumulated code growth despite simplification feeling (Игорев observation 2026-05-11)
- ✓ Codebase < critical mass для replacement cost (22-23k LOC manageable)
- ✓ No production users dependent on continuity

**Incremental when:**
- ✗ Target architecture extends, не inverts
- ✗ Production users blocked by transitions
- ✗ Test coverage validates control flow что preserves через rewrite

**Conclusion для Baddle:** **Rewrite path recommended.** Selectively transplant core math primitives; rewrite control flow + decision layer от blueprint. Existing code остаётся как reference + source for soul file export.

### Data migration plan

1. **Export from v1** (script):
   - РГК posteriors per axis (mean, variance, evidence_count) → JSON
   - PersonalState `personal_categories` posteriors → JSON
   - Action graph (nodes, edges, action_kind taxonomy) → JSON
   - Wave engine PhaseMemory snapshots → JSON
   - Activity log (last 30 days) → JSONL
   - User profile (preferences, constraints) → JSON

2. **Import to v2** (bootstrap):
   - State vector initialized с migrated chem axes
   - Resonator weights initialized с migrated posteriors
   - Action graph re-loaded (same primitive)
   - Phase memory bootstrapped (если new wave engine compatible)

3. **Result:** user не feels разрыв. Cognitive «душа» (calibrated impedance + memory) переезжает в new architecture.

---

## Связь с существующими docs

- [wave-paradigm.md](wave-paradigm.md) — companion-not-mirror + single resonator philosophy
- [baddle-as-resonator.md](baddle-as-resonator.md) — overview для нового читателя (метафоры → understanding)
- [rgk-spec.md](rgk-spec.md) — формальная физическая модель РГК + testable claims
- [wave-engine.md](wave-engine.md) — wave engine architecture ingredients
- [architecture-rules.md](architecture-rules.md) — 10 rules + filter для new features
- [foundation.md](foundation.md) — почему проект существует
- [continuous-substrate.md](continuous-substrate.md) — Rule 9 personal posteriors implementation

Этот документ pulls them together в **target schema** для rewrite. Existing docs описывают concepts и current state; target-architecture.md = **что построить заново**.
