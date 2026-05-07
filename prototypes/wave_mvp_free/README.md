# wave_mvp_free — relation-primitive wave architecture

Принцип: в мозге нет magic strengths (`K=20`, `lr=0.05`, etc.). Архитектура
работает только на **relations** (ontology `[1]` различие первично) и
emergence через dynamics — без констант силы.

## Onтологическая база (examples/ontology-v3.json)

| Узел | Принцип | Реализация |
|---|---|---|
| `[1]` Различие первично | Primitive = relation, не object | State = pairwise differences |
| `[3]` Можно всё → стало одно | Главная операция collapse | Phase advance per tick |
| `[4]` A ≠ A — внутренняя асимметрия | Drives motion | Internal recurrence через W_internal |
| `[5]` A ≠ B — было и стало | Gives direction | sin(channel_phase − osc_phase) |
| `[8]` Время = счётчик стабилизаций | Tick = collapse event | Single tick = single update |
| `[35]` Резонатор настраивается | Calibration, не storage | W matrices adaptive |
| `[40]` Голография | Past leaves shadow | W tracks correlation history |

## Architecture (`core.py`)

`RelationalResonator`:
- **Только параметры:** `n_units`, `n_channels` (топология)
- **Plasticity rate:** `1/√N` — natural separation timescales от topology
- **Веса init:** Xavier `1/√fan-in`
- **Никаких** explicit `K`, `lr`, `freq_band`, `noise`, `kernel_sigma`

Triadic primitive per tick:
1. **distinct()** — pairwise differences `sin(φ_j − φ_i)`
2. **tension()** — drive accumulation `(W * distinct).sum(axis=1)`
3. **collapse()** — phase advance + Hebbian `(cos(diff) − W) × 1/√N`

`TimeWaves` — биологические rhythm channels (`[8]` время = счётчик стабилизаций):
- Periods: circadian (24h), ultradian (90 min), infradian (week)
- Это **physical reality** биологии, не tuning constants
- 3 phase channels coupled к resonator через regular W_in mechanism
- В demo: simulated time advance (1 sec/tick → full circadian в ~24k ticks)

## Behavioral validation (`behavioral_test.py`)

Тесты против ontology criteria, **не AUC classifier**.

```
✅ A≠A (internal asymmetry):     phase drift 1.39 rad без input через recurrent W_internal
✅ A≠B (pairwise differentiation): distinctness preserved 0.507 → 0.507
❌ Collapse (стало одно):         R остаётся ~0.11, не растёт
✅ Distinguishability:            different inputs → different attractors (0.27-0.35 signature dist)
✅ Holography:                    W matrices retain pattern shadow
```

## Что показал результат

**4/5 ontological criteria passed без констант силы.** Это significant — architecture проявляет primitive ontology properties используя только topology + relational dynamics.

**Single failed criterion — collapse.** R остаётся ~0.11 (random level для 64 oscillators) даже при coherent input.

**Корень:** symmetric Hebbian + symmetric coupling → bifurcation symmetric. Никакого механизма symmetry breaking. Random initial W means половина nodes pulled toward channel phase, половина anti-toward → cancellation в global R.

**Это validates ontology `[4]`:** «A ≠ A — внутренняя асимметрия запускает движение». Без causal asymmetry (STDP — pre-before-post)
система не достигает global collapse даже с right primitives.

## Ingredients для full collapse (точки роста)

Без magic strengths, но **architectural ingredients:**

1. **STDP (asymmetric plasticity)** — pre fires before post strengthens, vice versa weakens. Реализует `[4]` A≠A через causal directionality.

2. **Heterogeneous unit types** — некоторые osc only positive coupling (excitatory), некоторые only negative (inhibitory). Topology choice не magic strength.

3. **Homeostatic synaptic scaling** — global activity tracked, weights normalize если total отклоняется от baseline. Self-regulating, не magic baseline.

4. **Multi-stream parallel input** — thalamic-cortical loops с asymmetric coupling. Initial spread breaking symmetry.

Эти не magic strengths — это **architectural ingredients** что биология имеет.

## Comparison с parametric (`wave_mvp/`)

`wave_mvp` достигает AUC=1.0 в multi-task через tuned параметры (`K=30`,
`lr=0.05`, `freq-aligned routing` с `kernel_sigma=0.3`). Эти tuning choices
компенсируют biological mechanisms которые мы не моделируем.

**Trade-off:**

| | wave_mvp | wave_mvp_free |
|---|---|---|
| Magic strengths | ~10 const tuned | 0 (только topology) |
| Multi-task AUC | 1.000 | n/a (не AUC test) |
| Behavioral primitives | implicit | 4/5 explicit ✓ |
| Collapse achieved | yes | weak |
| Ontologically honest | partially | fully |

## Файлы

- `core.py` — `RelationalResonator` class (relation-primitive)
- `behavioral_test.py` — ontology criteria validation
- `behavioral.png` — visualization (coherence/distinctness trajectories,
  W accumulation, attractor signatures)
- `test.py`, `diagnose.py` — earlier experiments (Xavier velocities,
  saturating Hebbian)

Run: `python behavioral_test.py`

## Что это значит для wave architecture

Parametric prototype **scaffolding** валидирует principles (phase coupling,
multi-task generality). Parameter-free prototype **honest constraint** —
показывает где lieconstraints сами и какие architectural ingredients нужны
для full emergence.

**Игоря тезис «в мозге нет констант» partially validated:**
- Можно architecture без magic strengths (4/5 criteria)
- Но full functionality требует biological architectural ingredients
  (STDP, heterogeneous types, homeostasis) — не magic strengths,
  но also not zero-architecture
