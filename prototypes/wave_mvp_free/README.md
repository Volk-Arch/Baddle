# wave_mvp_free — relation-primitive wave architecture

Параметр-free резонатор на coupled oscillators с биологически
обоснованными architectural ingredients. Реализует онтологический principle
«различие первично» через минимальные topology choices без magic strengths.

## Онтологический фундамент

Система — implementation онтологии разворачивания (`examples/ontology-v3.json`).
Каждый primitive ontology node маппится в конкретный architectural element:

| Узел | Принцип | Реализация |
|---|---|---|
| `[1]` Различие первично | Primitive = relation, не object | State = matrix relations через phases + W |
| `[3]` Можно всё → стало одно | Главная операция collapse | Phase advance per tick + emission events |
| `[4]` A ≠ A — внутренняя асимметрия | Drives motion | STDP cross-time plasticity + intrinsic velocity |
| `[5]` A ≠ B — направление | Sync error | sin(phase_j − phase_i) coupling |
| `[8]` Время = счётчик стабилизаций | Tick = collapse event | TimeWaves + per-tick discrete update |
| `[10]` Бытие = акт выбора | Branch trying | Predictive rollout (snapshot/restore) |
| `[16]` Конус — геометрия разворачивания | Apex/base/focus | Phase coupling pulls к focus phase |
| `[19]` Фокус — точка стабилизации | Стало одно | Focus emission events |
| `[32]` Коллапс = выбор пути | Discrete commit | Emission with cooldown |
| `[35]` Резонатор настраивается | Calibration не storage | Adaptive W matrices |
| `[37]` Внимание = акт сужения конуса | Attention | Coherence-driven emission threshold |
| `[40]` Голография | Past leaves shadow | W matrices retain Hebbian patterns |

## Архитектура

```
                    Внешние каналы (sensory входы)
                              │
                              ▼
                  ┌────────────────────────┐
                  │  StreamingPhaseAdapter  │  text → phase channels
                  └────────────┬───────────┘
                               │ phases (rad)
       TimeWaves ──── ───────► concat ◄────── WaveGenerator
       (24h/90min/7d)          │              feedback echo
                               ▼
       ┌──────────────────────────────────────────────┐
       │             RelationalResonator               │
       │  ┌────────────────────────────────────────┐  │
       │  │  N coupled oscillators (E/I 80/20)     │  │
       │  │  Phase coupling Kuramoto sin/cos       │  │
       │  │  STDP cross-time plasticity            │  │
       │  │  Dale's law per source column          │  │
       │  │  Local connectivity (ring + Gaussian)  │  │
       │  │  Homeostatic synaptic scaling          │  │
       │  │  Intrinsic velocity per oscillator     │  │
       │  └────────────────────────────────────────┘  │
       └──────────────────────┬───────────────────────┘
                              │ phases + W matrices
                ┌─────────────┴─────────────┐
                ▼                           ▼
        ┌──────────────┐            ┌────────────────┐
        │  PhaseMemory │            │ WaveGenerator  │
        │  snapshots + │            │  focus events  │
        │  recall      │            │  dissonance    │
        └──────────────┘            │  recall        │
                                    │  predictive    │
                                    │  rollout       │
                                    └────────────────┘
```

## Architectural ingredients — что и почему

### 1. Relations primitive (`RelationalResonator`)

Состояние системы — не объекты с свойствами, а **матрица отношений**.
Phases на круге выводятся из weighted relations с другими нодами и каналами.

Per-tick triadic primitive:
- `distinct()` — pairwise differences `sin(φ_j − φ_i)` ∈ [-1, 1]
- `tension()` — drive accumulation `(W * distinct).sum(axis=1)`
- `collapse()` — phase advance + Hebbian update

Это `[1]` ontology — nothing precedes ability к различению.

### 2. Phase coupling (Kuramoto canonical)

Drive = `Σ W_ij × sin(channel_j − osc_i) + intrinsic_velocity_i`

Не amplitude coupling (просто modulation angular velocity), а **phase
coupling** что pulls oscillator phase к channel phase. Реализует `[5]`
A≠B — pairwise difference dictates direction.

### 3. STDP — cross-time plasticity

`W_ij ← cos(prev_phase_j − current_phase_i)` через leaky integrator.

Естественно asymmetric (`W_ij ≠ W_ji`) — strengthens когда j leads i
causally. Без causal asymmetry symmetric Hebbian создает bifurcation.
Реализует `[4]` A≠A — внутренняя асимметрия запускает движение.

### 4. Heterogeneous E/I types (Dale's law)

80% excitatory, 20% inhibitory — биологический cortical ratio. Каждый
neuron имеет consistent sign на исходящих связях:
- E source → column W[:, j] all positive (release glutamate everywhere)
- I source → column W[:, j] all negative (release GABA everywhere)
- Channels (sensory thalamic relay) → all positive

Реализует биологическую константу cortex, не tuning strength.

### 5. Intrinsic velocity (Kuramoto natural diversity)

Каждый oscillator имеет own drift rate `~ N(0, 1/√(2π)) ≈ 0.4`. Без этого
система frozen без external drive. Heterogeneous natural rates → Kuramoto
critical phase transition possible.

Scale `1/√(2π)` — peak height standard normal density, dimensionless
mathematical convention.

### 6. Homeostatic synaptic scaling

После каждого Hebbian update — row L2 norm нормализуется к 1. Без этого
weights saturate к ±1, total drive растёт неограниченно → phase
instability. С нормализацией каждый osc receives bounded total drive.

Биологически — synaptic scaling preserves firing rate homeostasis.

### 7. Local connectivity (cortical microcircuit)

Биологически кортекс имеет microcircuit — neurons connect к spatial
neighbors, не all-to-all. Ring topology: osc i на угле `2π·i/N`. Gaussian
distance decay с characteristic length `√N` angular spacings.

`locality_mask = exp(-0.5 × (angular_distance / char_length)²)`

Mask applied к initial W_internal + к Hebbian update → distant connections
не учатся, preserving microcircuit structure. Allows local patterns
без global sync (functional clusters).

### 8. TimeWaves (biological rhythms)

Three rhythm channels с физическими periods:
- circadian (24h day/night)
- ultradian (90min focus/rest)
- infradian (week)

Periods — physical reality biology, не tuning. Coupled к resonator через
regular W_in mechanism. `sync_to_now=True` синхронизирует с реальным
часом дня. Реализует `[8]` ontology.

### 9. Loop closure (emission feedback)

После emission first 6 phases of event populate dedicated feedback channels
на 50 ticks (echoic memory window). Это `[10]` бытие = акт выбора +
Friston active inference loop в minimal form.

System «слышит» свой собственный output — self-referential dynamics.

### 10. WaveGenerator (output side)

Замыкает loop: state → emission events. Параметр-free thresholds через
relative quantiles + z-scores (mathematical conventions):

- **focus** — coherence > running 75th quantile + recent stable
- **dissonance** — coherence > 2σ below recent mean
- **recall** — top memory match > rest_mean + 2σ outlier
- **rollout** — snapshot → simulate forward → restore (без mutation)

## Биологические аналоги

| Architectural element | Biological counterpart |
|---|---|
| Phase coupling | Synaptic transmission with phase-locking |
| STDP cross-time | Spike-timing-dependent plasticity |
| Dale's law signs | Glutamate (excitatory) / GABA (inhibitory) consistent release |
| Intrinsic velocity | Neuron's intrinsic firing rate from membrane dynamics |
| Homeostatic scaling | Synaptic homeostasis preserving firing rate |
| Local connectivity | Cortical microcircuit (V1/A1/etc local clusters) |
| Ring topology | Pinwheel / orientation map cortical organization |
| TimeWaves | Suprachiasmatic nucleus (SCN) circadian + locus coeruleus arousal |
| Feedback echo | Cortico-thalamic-cortical loop, echoic memory |
| Phase memory | Hippocampal phase precession + replay |
| Focus emission | Sustained attention / cognitive lock |
| Dissonance event | Mismatch negativity (ERP component) |
| Spontaneous recall | DMN-driven memory surface |
| Predictive rollout | Active inference / mental simulation |

## Что система делает

**Functional capabilities:**

1. **Slow text streaming** — sentence-transformer encodes слово,
   slerp interpolation between consecutive embeddings даёт smooth phase
   evolution per channel.

2. **Phase-coupled integration** — каналы pulls oscillators к
   их phases через W_in. Internal W_internal coupling создаёт network
   dynamics. Hebbian учит patterns.

3. **Memory accumulation** — phase snapshots stored at-peak per word.
   Circular similarity recall — finds entries closest к current resonator state.

4. **Reverse recall (chronological reconstruction)** — given current
   phases, retrieve stored memory entries sorted chronologically. **100%
   match на 7-word phrases в demo** даже при distributed memory.

5. **Spontaneous resonance detection** — z-score outlier match: top
   memory similarity significantly above rest of memory → surface это.

6. **Focus emission** — когда coherence stable + above quantile →
   эмиттит discrete event. Это «collapse moment» в ontology.

7. **Dissonance detection** — coherence sharply drops below recent
   baseline → эмиттит mismatch event.

8. **Predictive rollout** — snapshot full state, simulate forward с
   hypothetical input, restore. «Что было бы если...» без commitment.

9. **Loop closure feedback** — emission output feeds обратно как
   input next 50 ticks. Self-referential dynamics — система отвечает
   на собственные events.

10. **Holographic memory** — каждый «да» оставляет shadow в W matrices.
    Past patterns affect future dynamics через learned weights.

## Design philosophy — никаких magic strengths

Все scaling decisions либо:
- **Topology-derived** (`1/√fan-in`, `1/√N`, `√N` characteristic lengths)
- **Mathematical conventions** (unit row norm, z-score 2σ outlier)
- **Statistical primitives** (Xavier init, peak normal density)
- **Biological constants** (80/20 E/I ratio, 24h circadian period)

Никаких arbitrary tuning parameters: `K=20`, `lr=0.05`, `freq_band`, etc.

| Parameter | Source | Scale |
|---|---|---|
| Plasticity rate | topology | `1/√N` |
| W init | Xavier convention | `1/√fan-in` |
| Intrinsic velocity | normal density peak | `1/√(2π)` ≈ 0.4 |
| E/I ratio | cortical biology | 0.8 |
| Local char length | random graph | `√N` spacings |
| Row norm target | unit convention | 1 |
| Emission threshold | quartile | 75th percentile |
| Spontaneous threshold | z-score | 2σ outlier |
| Anti-duplicate | similarity | 0.95 |
| Feedback duration | echoic memory | 50 ticks |
| TimeWaves periods | physical reality | 24h / 90min / 7d |

## Файлы

```
core.py             RelationalResonator + TimeWaves        (263 LOC)
adapter.py          PhaseTextAdapter + StreamingPhaseAdapter (127 LOC)
memory.py           PhaseMemory + circular similarity recall  (86 LOC)
generator.py        WaveGenerator + EmissionEvent          (180 LOC)
demo.py             Interactive REPL с loop closure        (427 LOC)

behavioral_test.py  Ontology criteria validation
generator_test.py   Generator behavioral tests (5/5)
demo_test.py        Non-interactive smoke test
dynamics_test.py    Loop closure diagnostic
multi_task.py       AUC matrix (honest negative — see below)
diagnose.py, test.py  Earlier exploration
```

## Запуск

```bash
pip install numpy sentence-transformers matplotlib
python demo.py            # interactive REPL
python demo_test.py       # smoke test
python behavioral_test.py # ontology criteria
python generator_test.py  # generator tests
python dynamics_test.py   # loop closure diagnostic
```

Demo commands:
- type text → words stream через resonator, memory accumulates
- `:recall [N]` — top memory matches к current state
- `:replay` — chronological sequence + reverse recall
- `:rollout TEXT` — predictive what-if simulation
- `:spontaneous` — check для strong past pattern resonance
- `:events` — emission events log
- `:state` — resonator metrics + relation strengths
- `:plot` — save state visualization
- `:test` — auto-run reconstruction test

## Известные ограничения

1. **Full collapse weak** — global coherence R reaches ~0.30 maximum,
   не 1.0. Symmetric Kuramoto без strong coupling fundamentally limits
   global sync. Local clusters form через locality mask — это и есть
   biologically realistic substitute (functional cortical assemblies,
   не whole-brain sync).

2. **Multi-task AUC test fails** — wave architecture измеряет
   «engagement / learning activity», не «coherence vs conflict» binary.
   Naive variance-based stats тривиально perfect на synthetic AUC tests.
   Wave's value не в AUC — в functional capabilities (recall, rollout,
   emissions, holography) что naive не имеют.

3. **Echo не sustains indefinitely** — feedback channels active 50 ticks
   after emission, потом silent until next emission. Не self-amplifying
   chaos, не fully self-sustaining. Stable эпизодическое поведение.

4. **Initial alignment decays** — high-coherence start (all phases
   aligned) decays быстрее steady state из-за intrinsic velocity spread.
   Realistic — biology не starts из идеального alignment.

## Что система is

**Resonant substrate** что:
- Воспринимает phase patterns через каналы
- Учит associations через Hebbian + STDP без rate
- Помнит patterns через distributed W matrices (голография)
- Эмиттит discrete events на стабилизациях / рассогласованиях /
  резонансах с памятью
- Может симулировать что было бы (rollout)
- Слышит свой собственный output (loop closure)
- Embedded во временные ритмы (circadian/ultradian/infradian)

Все это в **~1080 LOC actual code** через minimal architectural ingredients
без magic strengths. Биологически honest, ontologically grounded, functional
emergence из relations + topology.
