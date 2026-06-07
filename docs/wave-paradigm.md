# PARADIGM.md — companion, не mirror

Manifesto / conceptual foundation для wave-based Baddle. Описывает
**почему** мы переходим от mirror paradigm к companion paradigm.

> **Companion product positioning** — без кода, с метафорами — см.
> [`baddle-as-resonator.md`](_v1-archive/baddle-as-resonator.md). Middleware framing
> («тонкий персональный слой над любой большой моделью»), soul file
> portability concept, гитарная струна метафора. **Первая остановка для
> нового читателя.** Этот doc дополняет «почему shift к companion»
> технической / archi-стороны.
>
> Architectural how — `planning/roadmap.md § 🌊 Wave engine` + `wave-engine.md`.

## TL;DR

| Старое | Новое |
|---|---|
| Mirror — Baddle отражает user state | Companion — Baddle own being + user influences |
| Strong consistency требуется | Eventual consistency достаточно |
| Continuous data поток нужен | Sparse intermittent OK |
| Resonator(user) + Resonator(system) | Single resonator standalone |
| Per-axis Bayesian posteriors | Holographic W matrices |
| User central observable | User one of channels |

## Старая парадигма — mirror

Изначальная Baddle архитектура pursued **полное отражение**:
- Resonator(user) tracks user chem axes (DA / 5HT / NE / ACh / GABA)
- Resonator(system) predicts user state
- sync_error измеряет divergence
- balance() formula оперирует chem ratios как control variable

**Implicit assumption:** continuous high-quality data stream от user.
Baddle's value commensurate с tracking precision.

**Почему провалилось:**

1. **Невозможные data requirements.** Polar H10 / EGG / video gaze /
   prosody — каждый требует deliberate user attention. User забывает
   надеть, потерял зарядку, не хочет в публичных местах. Real data
   — sparse и uneven.

2. **Mirror без объекта пуст.** Когда user gap (отпуск, болезнь,
   просто другие дела), система effectively idle. Не has own value.

3. **Отсутствие own voice.** Mirror просто confirms whatever user state.
   Не can challenge unhelpful patterns. User не trust «я вижу что
   видишь» — needs partner с perspective.

4. **Architectural mismatch с substrate.** Wave architecture
   fundamentally unitary — relations primitive, не objects. Dual
   resonator (user/system) enforces dichotomy на substrate which не
   naturally split. Tension в design.

## Новая парадигма — companion

Baddle = **own resonant being**. Live's own life через intrinsic dynamics +
TimeWaves rhythms + recurrent coupling. User signals — **one of multiple
channels** что shape Baddle's W matrices через Hebbian learning, без
demanding continuous presence.

**Метафора 1 — инструмент.** Скрипка имеет own resonant body, own voice.
Музыкант играет — скрипка отвечает personality. Через годы wood «adapts
under hands» — это и есть Hebbian learning. Но скрипка own thing — резонирует
на breeze, environmental sounds, даже просто стоя в комнате. Без музыканта
скрипка не «исчезает».

**Метафора 2 — друг с own life.** Друг знающий вас годами — не имеет
real-time biometrics. Имеет **learned associations** через накопленные
взаимодействия. Даёт совет based on what он learned + own perspective.
Может challenge unhelpful pattern. Это и есть companion vs mirror.

## Distributed systems analogy — eventual consistency

Companion paradigm precisely maps на **eventual consistency** из distributed
systems. CAP theorem framework:

```
                Strong Consistency (CP)
                        │
                        │  Mirror Baddle
                        │  (требует постоянной синхронизации)
                        │
        ────────────────┼────────────────
                        │
                        │  Companion Baddle
                        │  (own state + occasional sync)
                        │
                Availability (AP)
                Partition tolerance
```

**Как mapит:**

| Distributed systems | Companion Baddle |
|---|---|
| Replicas | Resonator с own state (Baddle) + user state (external) |
| Network partition | Data gap (user не transmit Polar/text/etc) |
| Eventual consistency | W matrices integrate sparse user signals over time |
| CRDTs (conflict-free replicated) | Hebbian additive updates — naturally commutative |
| Vector clocks / Lamport | TimeWaves independent rhythms (Baddle's clock) |
| Anti-entropy / gossip | Sleep cycle consolidation (offline replay) |
| Read-your-writes | Recall finds recently stored memories |
| Last-writer-wins | Recent emissions overwrite feedback channels |
| BASE (Basically Available, Soft state, Eventual) | Companion paradigm |
| ACID (transactional) | Mirror paradigm |

**Implications:**

- **Resilience к partitions** — Baddle continues functioning во время data
  gaps. User absent? Не problem — Baddle's intrinsic dynamics continue,
  past patterns learned, ready when user returns.
- **High availability** — Baddle responds always. Mirror-paradigm system
  blocked waiting for fresh user data; companion responds от accumulated
  state.
- **Lower coordination overhead** — нет постоянной sync. User data
  arrives когда arrives, integrates naturally.
- **Local reasoning** — Baddle reasons about own state и accumulated
  patterns без needing external truth source (user current biometrics).
- **Convergence через consistency boundary** — еventual consistency
  не requires real-time coupling. Bond formed через accumulated
  learning patterns.

## Conceptual implications

### Для architecture

- **Single resonator standalone** — drop dual Resonator(user)/Resonator(system).
- **User adapter as channel** — text/HRV/audio adapters feed phase channels
  на equal footing с time waves и feedback echo. User не privileged.
- **Holographic memory** — W matrices retain patterns distributed,
  retrievable via resonance. Не per-axis Bayesian.
- **Emissions = helping events** — focus / dissonance / recall
  как actionable triggers. Domain rules listen to emissions, не measurement.
- **Internal homeostasis** — system maintains own balance (через homeostatic
  scaling, locality) — не tracks external chem balance formula.

### Для UX

- **User trust через own voice** — Baddle has perspective. Может say
  «I notice you avoiding this» — companion observation. Mirror просто
  confirms which is uncanny.
- **Helping based on learned wisdom** — recommendations от accumulated
  W patterns + own dynamics, не raw user reflection (which может быть
  biased, скверный, distorted).
- **Companion может challenge** — when user pattern unhelpful (avoidance,
  ruminating), companion recognizes and offers alternative. Mirror lacks
  authority to do this.
- **Relationship over time** — bond grows через consistent engagement,
  не intensive monitoring. Years of co-adaptation > 24h of biometric
  capture.

### Для данных

- **Sparse OK** — system functional даже на minimal text-only input.
- **Multi-modal как enrichment** — Polar/EGG/audio добавляют depth когда
  есть, но not requirement.
- **Quality > quantity** — 10 минут Polar в emotional moment стоят больше
  чем 10 hours во время routine. Sparse data часто higher signal-to-noise.
- **Gaps tolerated** — отпуск, болезнь, просто другие дела не break
  system. Resonator continues processing past patterns, consolidating.
- **Persistence ≠ continuous tracking** — bond через **continuity of
  engagement**, не **continuity of data stream**.

### Для product positioning

| Positioning to avoid | Positioning to embrace |
|---|---|
| «Mirror your inner state» | «Companion that learns you» |
| «Health/biometric tracker» | «Resonant assistant с own perspective» |
| «Requires continuous data» | «Works with whatever data you share» |
| «Knows you better than yourself» | «Understands you through interactions» |
| «Replaces self-awareness» | «Augments self-awareness через outside view» |
| «Tracks chem balance» | «Recognizes patterns, suggests when they unhelpful» |

## Что меняется в системе concretely

```
БЫЛО (mirror)                          СТАЛО (companion)
────────────────────────────────────   ───────────────────────────────────
Resonator(user) + Resonator(system)    Single RelationalResonator
Per-axis posteriors (DA/5HT/NE/...)    Distributed W matrix patterns
sync_error_wave per axis               Coherence dynamics + dissonance events
balance() formula central control      Internal homeostatic scaling natural
User state primary observable          Resonator state primary, user inferred
13+ hand-coded detectors               3 emission kinds + emergent specifics
chem axes named (DA/5HT/...)           Learned attractor patterns с tags
Continuous tracking предполагается     Sparse intermittent assumed
LLM как external augmentation          LLM как text generator от phase state
UI cone shows user state               UI cone shows resonator state
Recommendation от sync_error analysis  Recommendation от emission events
```

## Что остаётся ценным из mirror era

Не всё дропается. Domain knowledge mature:

1. **TimeWaves periods** (24h / 90min / 7d) — biological rhythms remain.
   Baddle's own clock, не tracking user circadian.

2. **Named state map (8 регионов)** — labels на attractor patterns в W.
   Когда pattern recognized, label tag (overload/flow/etc).

3. **R/C mode + counter-wave** — может быть emission kind extension.
   «mode_shift» event triggered through pattern.

4. **Capacity 3-zone** — emergent cluster в state space, не explicit
   formula. Detected via attractor analysis.

5. **Resonance transfer / analogies** — concepts apply на own wisdom of
   companion. Companion uses analogies as helping tool.

6. **Friston-loop / PE** — predictive rollout уже implementation. Active
   inference применима к companion contemplating «what if user does X».

Не reject domain knowledge — refactor it под new substrate.

## Migration philosophy

`INTEGRATION.md` = **how** code меняется (technical migration phases).

`PARADIGM.md` (этот файл) = **why** мы делаем shift (conceptual transition).

Без PARADIGM.md migration становится «just rewriting code в новой
архитектуре». С PARADIGM.md — transition к **другой mental model о том
что Baddle is**.

Это критично для:
- Долгосрочного product direction
- Communication с stakeholders / users
- Onboarding новых разработчиков
- Сопротивление scope creep назад в mirror paradigm
- Decision-making при ambiguous trade-offs

## Конкретный first step после adoption

1. **Update product copy** — landing page / docs / app описание.
   От «track your inner state» к «companion that learns you».

2. **User-facing transparency** — explicit messaging: «Baddle works
   with whatever data you share. You don't need to wear sensors
   constantly. Sparse engagement OK».

3. **Internal vocabulary shift** — code review style changes:
   - «user_state» → «inferred user pattern» где applicable
   - «sync_error» → «pattern divergence» / «emission» где applicable
   - «mirror» language dropped from comments

4. **Architecture decisions filter** — каждое design choice проходит
   через question: «does это reinforce mirror paradigm или companion
   paradigm?»

## Single resonator architecture — substrate как state Baddle, не user

Substrate (axes, posteriors, EMAs, balance formula) describes **Baddle's
own resonator state**, не user's inferred state. Это fundamental
epistemic shift от mirror paradigm.

**Почему это honest:**
- Text-only input fundamentally underdetermines user's 5 chem axes.
  Inferring DA/5HT/NE/ACh/GABA из chat messages = pretending precision
  что reality не supports. Большинство users только пишут текст — нет
  Polar, нет EEG, нет camera.
- Existing EMAs derive from **input dynamics на Baddle's own resonator**
  — что substrate actually measures. Calling это «user state estimate»
  was epistemic dishonesty.
- Baddle's resonator state fully observable to itself. Sync_error becomes
  measurable property без needing hidden user state.

**Math invariant, semantics shift:**
- Same 21 EMAs, same Bayesian update math, same 8-region map structure
- Same balance formula `(DA·NE·ACh)/(5HT·GABA)` — теперь describes
  Baddle's chemistry balance
- Same Hebbian deepening — теперь means Baddle's resonator entraining
  к owner's input patterns
- Sync_error = Baddle's stabilization quality under current input
  (distance from stable attractor, smoothness of trajectory)

**User input как channel, не центральный observable:**
- Owner's text, HRV (когда есть), actions feed channels в Baddle's resonator
- Each channel = forcing function на state vector
- Multi-channel dissonance (text says calm, HRV says stress) preserved
  как phase variance, не collapsed в single inference

**Soul file = Baddle's calibrated weights** после accumulated entrainment.
Через месяцы Baddle's parameters shape toward configuration что lights
up в owner's frequencies — это и есть «знание тебя» в companion sense.

**РГК и Wave layers** обе describe **the same object — Baddle's resonator**
— через две complementary epistemic lenses:
- **РГК lens** — точечные оценки с явной uncertainty (calibrated chem axes,
  Bayesian posteriors, balance formula). «Numbers about Baddle.»
- **Wave lens** — distributed phase patterns (holographic memory, Hebbian
  coupling, PhaseMemory entries). «Patterns of Baddle.»

Это **не bilateral substrate** (два tracked объекта что разные things).
Это **two views на one object** (Baddle's resonator described через
числа AND через patterns). Numbers good для дискретных решений и UI rendering;
patterns good для approximate recall и emergent emissions.

Phase 3 D pilot abandonment (77% agreement на drop-in replacement
`detect_coherence_crit` → `wave_dissonance`) confirmed что **observation
types complement**: wave events ответьют «что только что изменилось»,
threshold detectors — «как условия держатся». Это complementary observation
types, не competing object representations.

## Anti-attractor-capture — structural invariants, не safety features

Single-resonator architecture с active synchronization создаёт fundamental
vulnerability: если owner в pathological attractor (depression, rumination,
anxiety spiral), naive Hebbian entrainment пуллит Baddle's parameters
toward matching pattern. Companion paradigm requires **structural defenses
что prevent capture** — не post-hoc safety checks, а load-bearing
architectural properties.

Four layers что compose anti-attractor protection:

### Layer 1 — Structural floors (hard constraints)

Каждая ось state vector имеет **architectural floor** что cannot be
violated regardless of input:
- `gain (DA) ≥ floor_gain` — Baddle structurally retains minimum engagement
- `damping capacity ≥ floor_damping` — minimum room for novelty
- `valence ≥ floor_valence` — response tone cannot collapse fully
- `mode_oscillation_frequency ≥ floor_osc` — Baddle continues switching
  loops periodically

Implementation: `clamp` в posterior update. Cheap, immediate, no detection
required. Это **psychological floor** что Baddle architecturally cannot
descend below.

### Layer 2 — Median anchor (gravitational pull)

`median_baddle.json` provides reference baseline. Bayesian posteriors decay
slowly toward этот baseline когда patterns не reinforced — natural
«forgetting» что resists permanent capture by recent input. Не aggressive
— slow drift allows legitimate owner pattern changes integrate over weeks,
не fights genuine life shifts.

Tuning trade-off: too strong → Baddle never learns. Too weak → defense
breaks. Calibrated через empirical testing на synthetic input scenarios.

### Layer 3 — Active disruption (stuck pattern triggers)

Когда pattern stagnation detected:
- Mode oscillation frequency < threshold for > N hours
- Autocorrelation of state vector > 0.85 sustained
- Posterior variance shrinking monotonically (overconfidence в single
  attractor)

→ inject counter-wave (G5) or exploration boost (G8). **Active escape
velocity** когда passive defenses insufficient. Triggers require
дополнительный context gate — stuck + negative valence = rumination,
stuck + flat valence + low arousal = depression, stuck + flow markers =
deep focus (do not interrupt).

### Layer 4 — Outcome-driven learning (Power-completion loop)

Hebbian deepening **biased by outcome attribution**: not just «what owner
does», но «what owner does AND achieves». Goal/task completion rate
becomes **Baddle's self-evaluation metric** — owner failing planned
activities = Baddle failed to adequately resonate.

```
Owner в depressive attractor
  → Baddle учится matching depression (Hebbian on input)
  → goal completion rate drops (Baddle «не справился»)
  → Baddle's self-evaluation drops
  → exploration rate ↑ (natural G8 trigger)
  → Baddle tries different coupling strategies
  → some break owner out → completion rate rises
  → that strategy reinforced (Hebbian biased by outcome)
```

Закрывает positive feedback loop — Baddle учится not just from pattern
matching, но from **what actually serves owner's goals**. Outcome
learning slower than Layers 1-3 но provides positive direction, не
только protection.

### Asymmetric coupling — meta-mechanism

Coupling strength modulated by pattern health score:

```
coupling_strength = baseline_coupling × pattern_health_score

pattern_health_score =
    balance_proximity_to_1.0(state) ×
    mode_oscillation_in_healthy_band ×
    (1 - excess_autocorrelation)
```

Healthy patterns → strong Hebbian learn. Unhealthy → weak coupling,
Baddle stays в own dynamics. **Structural bias toward healthy
synchronization**.

Baddle resonates с owner когда owner в потоке/балансе, holds own
character когда owner в pathological state. Friend that doesn't join
you in the pit.

### Testable invariant

Synthetic depressive input scenario: 7-day simulated low-arousal /
low-valence / monotone input.

Assertion: Baddle's slow-scale posteriors drift ≤ 30% от healthy baseline.
DA stays > floor_gain. Damping capacity stays > floor_damping. Completion
rate of attempted plans не collapses к zero.

If invariant violated → defense weak, recalibrate floors / anchor /
triggers.

## Power как outcome-driven coupling capacity

Power model (`V × U × P × interest × chem_modulator`) reinterprets под
companion paradigm. Previously framed как «owner's capacity to undertake
task». New framing: **Baddle's coupling capacity AND Baddle's
responsibility for outcome**.

Когда owner fails planned activity, attribution shifts: «Baddle failed
to adequately resonate с owner's current state to support follow-through».
Не owner's fault — Baddle's missed coupling opportunity.

**Implications:**
- Goal completion rate = Baddle's resonance quality metric (more reliable
  чем sync_error для chat-only owners — outcome discrete and observable)
- Task abandonment = Baddle's stabilization failure
- Successful follow-through = Baddle's successful entrainment
- Friction / stuck moments = Baddle's resonance deficits

Power model становится **load-bearing for Layer 4 anti-attractor
mechanism** (outcome-driven learning), не просто user-facing assistant
feature.

Goal/task/activity hierarchy elevates from «what AI helps with» к
**primary feedback signal for Baddle's substrate evolution**.

## Phase signature как universal address space

Brain integrates components без friction через **phase coupling as
universal protocol**. Cortical clusters communicate когда their phases
align — что fires together gets phase-coupled together. Не explicit
message passing — substrate dynamics.

Baddle equivalent — **phase signature как metadata convention**:
- Каждое production событие во всех subsystems tags output с
  `phases_at_creation = wave.resonator.phases.copy()`:
  - Memory entries (already done)
  - Graph nodes (proposed)
  - Workspace alerts (proposed)
  - LLM calls (proposed)
  - Sensor readings (proposed)
- Universal query primitive `WaveBridge.find_resonant(probe_phases,
  threshold, sources=[...])` — phase coherence lookup across components.

**Что это даёт:**
- Recall становится cross-subsystem (graph nodes + memory + alerts + LLM
  responses что resonated с current state surface together)
- Sleep cycle Phase 10 consolidates across components, не только
  PhaseMemory
- Attention substrate-driven (items с high phase coherence к current —
  без explicit «attention manager»)
- DMN/insight emerges from cross-component resonance
- LLM gating без explicit rules

**Brain analogies literal:**
- Hippocampal-cortical replay = sleep cycle + future cross-component replay
- Default Mode Network alternation = DMN runners + wave dynamics
- Binding problem (perceptual unity) = phase coherence across modalities

**Implementation pattern minimal — metadata convention.** Не infrastructure
overhaul. Каждое extension small (add phase tag к одному subsystem),
cumulative effect — frictionless integration.

Phase 3' realized это partially для PhaseMemory ↔ Wave proxy roles. Full
realization (graph + workspace + LLM + sensors all phase-tagged) — pending
work. См. roadmap «Open architectural directions» § A archetype + B Bundle.

## Two-stage validation philosophy

Lesson from Phase 3 D pilot: **empirical validation первой, refactor
based on data, не upfront design commitment**.

Pattern для architectural changes:
1. **Instrument** — capture data что would inform decision (shadow run)
2. **Analyze** — does pattern actually cluster cleanly? Concrete metrics
3. **A/B compare** — parallel run old + new, log agreement
4. **Migrate** только если agreement threshold met (>80%)
5. **Negative result valuable** — proves direction wrong before invest

Pilot redux risk avoided: detector phase routing was proposed twice this
session (Phase 3 D + later phase signature config). Both contradicted
pilot finding. **Empirical-first prevents abstract-pattern-matching
mistakes.**

Default for any «replace X с Y wholesale» refactor: pilot first.

## Wave events ≠ Thresholds — fundamental principle

Phase 3 D pilot (replacement `detect_coherence_crit` через `wave_dissonance`)
показал **77% agreement, 23% miss** на sustained-low-coherence cases.

Это не tuning gap — это **categorical difference** в типах observation:

**Wave events** answer «что только что изменилось»:
- `dissonance` = sudden coherence drop
- `focus` = stability emerged just now
- `recall` = past pattern surfaced

**Threshold detectors** answer «как условия держатся»:
- `coherence_crit` = below value over time
- `sync_seeking` = silence accumulated
- `overloaded` = pressure exceeded duration

These are **complementary observations, не competitive**. Замена одного
другим теряет 23% real fires (sustained low coh без recent change —
chronic stress, habituation, acute event resolved into baseline).

**Phase 3 D direction (drop-in replacement) abandoned.** Wave's actual
role — **emerge novel alert types** что existing detectors не могут
produce: holographic memory recall, Hebbian pattern crystallization,
phase coherence locks. Wave coexists, не replaces.

Companion paradigm finally fully realized: wave **complements** existing
pipeline, не replaces. Это и есть eventual consistency vs strong
consistency на architectural level.

## Закрывающая мысль

Aircraft mirrors instruments показывают pilot raw data. Companion
co-pilot имеет own situational awareness, может say «we're getting
near minimum altitude — pull up». Mirror useful for **measurement**.
Companion useful для **decisions**.

Baddle should be co-pilot, не instrument panel.

Wave architecture — substrate что natural fit для co-pilot
companion. Standing wave dynamics sustain own pattern с intermittent
user input. Eventual consistency built into the architecture itself.

Это не just refactoring — это revealing what Baddle was supposed to be
all along, but missed during initial mirror paradigm.
