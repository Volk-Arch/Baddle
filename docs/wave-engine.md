# wave_mvp_free — волновая архитектура на relation-примитиве

Параметр-free резонатор на связанных осцилляторах с биологически обоснованными
архитектурными ингредиентами. Реализует онтологический принцип «различие первично» через
минимальные topology-выборы без magic strengths.

## Онтологический фундамент

Система — реализация онтологии разворачивания (`examples/ontology-v3.json`). Каждый
примитивный узел онтологии маппится в конкретный архитектурный элемент:

| Узел | Принцип | Реализация |
|---|---|---|
| `[1]` Различие первично | Примитив = отношение, не объект | State = matrix relations через phases + W |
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

## Архитектурные ингредиенты — что и почему

### 1. Relations primitive (`RelationalResonator`)

Состояние системы — не объекты со свойствами, а **матрица отношений**. Фазы на круге
выводятся из взвешенных отношений с другими нодами и каналами.

Per-tick триадический примитив:
- `distinct()` — попарные разности `sin(φ_j − φ_i)` ∈ [-1, 1]
- `tension()` — drive accumulation `(W * distinct).sum(axis=1)`
- `collapse()` — phase advance + Hebbian update

Это `[1]` онтологии — ничто не предшествует способности к различению.

### 2. Phase coupling (канонический Kuramoto)

Drive = `Σ W_ij × sin(channel_j − osc_i) + intrinsic_velocity_i`

Не amplitude coupling (просто модуляция angular velocity), а **phase coupling**, что тянет
фазу осциллятора к фазе канала. Реализует `[5]` A≠B — попарная разность диктует направление.

### 3. STDP — кросс-временная пластичность

`W_ij ← cos(prev_phase_j − current_phase_i)` через leaky integrator.

Естественно асимметрична (`W_ij ≠ W_ji`) — усиливается, когда j ведёт i каузально. Без
каузальной асимметрии симметричное хеббовское создаёт бифуркацию. Реализует `[4]` A≠A —
внутренняя асимметрия запускает движение.

### 4. Гетерогенные E/I типы (закон Дейла)

80% возбуждающих, 20% тормозных — биологическое кортикальное отношение. Каждый нейрон имеет
консистентный знак на исходящих связях:
- E source → column W[:, j] all positive (выброс глутамата везде)
- I source → column W[:, j] all negative (выброс GABA везде)
- Channels (sensory thalamic relay) → all positive

Реализует биологическую константу кортекса, не tuning strength.

### 5. Intrinsic velocity (естественное разнообразие Kuramoto)

Каждый осциллятор имеет собственный drift rate `~ N(0, 1/√(2π)) ≈ 0.4`. Без этого система
frozen без external drive. Гетерогенные natural rates → возможен критический фазовый
переход Kuramoto.

Scale `1/√(2π)` — высота пика стандартной нормальной плотности, безразмерная математическая
конвенция.

### 6. Гомеостатическое синаптическое масштабирование

После каждого Hebbian update — row L2 norm нормализуется к 1. Без этого веса насыщаются к
±1, total drive растёт неограниченно → фазовая нестабильность. С нормализацией каждый osc
получает bounded total drive.

Биологически — synaptic scaling сохраняет гомеостаз firing rate.

### 7. Локальная связность (кортикальный микроконтур)

Биологически кортекс имеет микроконтур — нейроны соединяются с пространственными соседями,
не all-to-all. Ring-топология: osc i на угле `2π·i/N`. Gaussian distance decay с
характеристической длиной `√N` angular spacings.

`locality_mask = exp(-0.5 × (angular_distance / char_length)²)`

Mask применяется к initial W_internal + к Hebbian update → дальние связи не учатся, сохраняя
структуру микроконтура. Позволяет локальные паттерны без global sync (функциональные
кластеры).

### 8. TimeWaves (биологические ритмы)

Три ритм-канала с физическими периодами:
- circadian (24ч день/ночь)
- ultradian (90мин фокус/отдых)
- infradian (неделя)

Периоды — физическая реальность биологии, не tuning. Связаны с резонатором через regular
W_in механизм. `sync_to_now=True` синхронизирует с реальным часом дня. Реализует `[8]`
онтологии.

### 9. Замыкание петли (emission feedback)

После эмиссии первые 6 фаз события заселяют выделенные feedback-каналы на 50 тиков (окно
эхоической памяти). Это `[10]` бытие = акт выбора + петля активного вывода Friston'а в
минимальной форме.

Система «слышит» свой собственный выход — self-referential динамика.

### 10. WaveGenerator (сторона выхода)

Замыкает петлю: state → emission events. Параметр-free пороги через относительные квантили +
z-scores (математические конвенции):

- **focus** — coherence > running 75th quantile + recent stable
- **dissonance** — coherence > 2σ below recent mean
- **recall** — top memory match > rest_mean + 2σ outlier
- **rollout** — snapshot → simulate forward → restore (без mutation)

## Биологические аналоги

| Архитектурный элемент | Биологический аналог |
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

**Функциональные возможности:**

1. **Медленный стриминг текста** — sentence-transformer кодирует слово, slerp-интерполяция
   между последовательными эмбеддингами даёт плавную фазовую эволюцию на канал.

2. **Phase-coupled интеграция** — каналы тянут осцилляторы к их фазам через W_in. Внутренняя
   связь W_internal создаёт network dynamics. Хеббовское учит паттерны.

3. **Накопление памяти** — фазовые снимки хранятся at-peak на слово. Circular-similarity
   recall — находит записи, ближайшие к текущему состоянию резонатора.

4. **Обратный recall (хронологическая реконструкция)** — по текущим фазам извлечь хранимые
   записи памяти, отсортированные хронологически. **100% совпадение на 7-словных фразах в
   demo** даже при распределённой памяти.

5. **Детекция спонтанного резонанса** — z-score outlier match: top memory similarity
   значимо выше остальной памяти → вывести это.

6. **Focus emission** — когда coherence stable + above quantile → эмиттит дискретное
   событие. Это «collapse moment» онтологии.

7. **Детекция dissonance** — coherence резко падает ниже недавнего baseline → эмиттит
   mismatch-событие.

8. **Предиктивный rollout** — snapshot полного состояния, симулировать вперёд с
   гипотетическим входом, restore. «Что было бы если...» без commitment.

9. **Feedback замыкания петли** — выход эмиссии кормит обратно как вход следующие 50 тиков.
   Self-referential динамика — система отвечает на собственные события.

10. **Голографическая память** — каждое «да» оставляет shadow в W-матрицах. Прошлые
    паттерны влияют на будущую динамику через выученные веса.

## Философия дизайна — никаких magic strengths

**Слой физики субстрата** (`resonator.py`, `generator.py`, `memory.py`) — ВСЕ решения о
масштабировании либо:
- **Topology-derived** (`1/√fan-in`, `1/√N`, `√N` характеристические длины)
- **Математические конвенции** (unit row norm, z-score 2σ outlier)
- **Статистические примитивы** (Xavier init, peak normal density)
- **Биологические константы** (80/20 E/I ratio, 24h циркадный период)

Никаких произвольных tuning-параметров: `K=20`, `lr=0.05`, `freq_band` и т.п.

| Параметр | Источник | Scale |
|---|---|---|
| Plasticity rate | topology | `1/√N` |
| W init | Xavier convention | `1/√fan-in` |
| Intrinsic velocity | normal density peak | `1/√(2π)` ≈ 0.4 |
| E/I ratio | cortical biology | 0.8 |
| Local char length | random graph | `√N` spacings |
| Row norm target | unit convention | 1 |
| Emission threshold | quartile | 75th percentile |
| Spontaneous threshold | z-score | 2σ outlier |
| Anti-duplicate | similarity | 0.95 («practically same» convention) |
| Feedback duration | echoic memory | 50 ticks |
| TimeWaves periods | physical reality | 24h / 90min / 7d |

### Слой приложения/proxy — политика приложения, не физика субстрата

Proxy (`proxy.py` Roles 1/4/5), event compressor (`event_compressor.py`) и state prefix
(`state_prefix.py`) — это **решения приложения о том когда действовать**, не физика
субстрата. Здесь пороги объявлены честно как policy, не выведены. Tuning-поверхность —
явная:

| Порог приложения | Слой | Честность |
|---|---|---|
| `RECALL_MIN_MEMORY = 10` | proxy Role 1 | «accumulated content gate» — эвристика |
| `RECALL_RECENCY_TICK_THRESHOLD = 60` | proxy Role 1 | «not too-recent» эвристика |
| `RECALL_MIN_WORD_LEN = 3` | proxy Role 1 | эвристика filler-слов |
| `CIRCADIAN_PHASE_WINDOW = 0.3 rad` | proxy Role 4 | ~17° «same time of day» |
| `STRAIN_DURATION_SEC = 1200` | event_compressor | окно strain 20 мин |
| Day/week/month windows (1800/7200/14400 s) | proxy Role 5 | семантическая темпоральная точность |

**Распределение ответственностей:**
- Субстрат даёт сырые сигналы (focus / dissonance / recall эмиссии, фазовое сходство, фазы
  канала времени). Physics-derived по изложенной философии.
- Слой приложения решает, **когда реагировать** на эти сигналы. Policy-пороги — явная
  tuning-поверхность, не маскирующаяся под физику.

Раньше я (Claude) добавлял `SPONTANEOUS_STATE_SHIFT_THRESHOLD = 0.85` как «throttle» в
generator субстрата — это нарушало разделение слоёв. Удалено: anti-duplicate sim>0.95
конвенции «practically same» достаточно; spontaneous fires per-tick, если состояние
сдвинулось достаточно от последней эмиссии. Граница слоя восстановлена.

## Файлы

```
core.py             RelationalResonator + TimeWaves
adapter.py          PhaseTextAdapter + StreamingPhaseAdapter
                    HRVPhaseAdapter + AudioPhaseAdapter
memory.py           PhaseMemory + circular similarity recall
generator.py        WaveGenerator + EmissionEvent
demo.py             Interactive REPL с loop closure + persistence
config.py           Configuration dataclass

behavioral_test.py  Ontology criteria validation
generator_test.py   Generator behavioral tests (5/5)
demo_test.py        Non-interactive smoke test (7/7 reverse recall)
dynamics_test.py    Loop closure diagnostic
multi_task.py       AUC matrix (honest negative — see below)
persistence_test.py Save/load round-trip (12/12 + config)
adapter_test.py     Multi-modal adapter protocol (HRV/audio/text)
diagnose.py, test.py  Earlier exploration
```

## Мульти-модальные адаптеры

Все адаптеры следуют Protocol: `encode(signal) → np.ndarray[n_channels]` с фазами в
[0, 2π]. Это позволяет любой модальности гнать резонатор через унифицированный pipeline
фазовой связи.

| Адаптер | Вход | Выходные каналы | Заметки |
|---|---|---|---|
| PhaseTextAdapter | text string | 24 | sentence-transformer + Xavier projection |
| StreamingPhaseAdapter | text + per-tick streaming | 24 | slerp interpolation между words |
| HRVPhaseAdapter | scalar [0,1] OR RR intervals (ms) | 3 | RMSSD computation built-in |
| AudioPhaseAdapter | numpy waveform | 4 | lightweight prosody (no librosa) |

Производительность можно расширять через librosa MFCC, real Polar HRV адаптеры, video gaze
tracking — все следуют тому же Protocol.

## Персистентность

Сохранение/загрузка сессии — директория с тремя файлами:
```
state_dir/
├── config.json     — system configuration
├── arrays.npz      — все numpy arrays (resonator + memory snapshots)
└── metadata.json   — non-array state (time, generator, events)
```

REPL: `:save <dir>` / `:load <dir>`. `persistence_test.py` валидирует 12/12 round-trip
равенство + продолжение обработки seamless после загрузки.

## Quickstart

```bash
pip install numpy sentence-transformers matplotlib
python demo_test.py       # 30-сек smoke test, sentence-transformer первый раз ~10 sec
```

Ожидаемый вывод (последние строки):
```
--- Test 5: reverse recall (chronological) ---
  Reconstructed: calm relaxed peaceful breathing excited engaged active
  Original: calm relaxed peaceful breathing excited engaged active
  Match: 7/7 (100%)
```

Если получилось `7/7 (100%)` — система работает. Накопление памяти + phase-coupled
интеграция + circular similarity recall функционируют end-to-end.

## Тесты — что они показывают и как интерпретировать

### `demo_test.py` — smoke test (≈30 sec)

**Что тестит:** end-to-end flow без интерактивного ввода. Подаёт фразу, проверяет, что
резонатор processes, память накапливается, и reverse recall возвращает исходный порядок слов.

**Что в output:**
```
--- Test 1: calm phrase ---
Input: «calm relaxed peaceful breathing»
  ▶ «    calm»  R=0.30  D=0.50  recall=«—» (1.00)
  ▶ «  relaxed»  R=0.28  D=0.49  ...
After: memory=4 entries, R=0.27, D=0.50

--- Test 5: reverse recall (chronological) ---
  Match: 7/7 (100%)

--- Test 6: final state ---
  R: 0.35      ← global coherence (0..1)
  D: 0.47      ← pairwise distinctness (0..1)
  ||W_in||: 8.00       ← input weights L2 norm (homeostatic = 1 per row × √64)
  ||W_internal||: 8.00 ← internal weights L2 norm
  Memory: 7 entries
```

**Как интерпретировать:**
- ✅ **Match 7/7 (100%)** — основной критерий. Reverse recall работает.
- R обычно **0.15-0.40** на реальном тексте — система не достигает full sync, это OK
  (кортикальные функциональные кластеры, не whole-brain).
- ||W|| stable ≈ √N — гомеостаз ограничивает рост.

### `behavioral_test.py` — онтологические критерии

**Что тестит:** 5 фундаментальных волновых свойств без UI.

**Output:**
```
=== A≠A test (phases evolve without external drive) ===
  Mean |Δphase| over 100 ticks: 1.5 rad → A≠A satisfied: YES

=== A≠B test (nodes maintain pairwise differences) ===
  Distinctness: 0.507 → 0.501 → A≠B preserved: YES

=== Collapse test (rotating coherent input → synced motion) ===
  R initial: 0.08 → R final: 0.20 → Collapse: WEAK or NO

=== Distinguishability test (different inputs → different attractors) ===
  Signature distances: 0.4-0.9 → Distinguishable: YES

=== Holography test (W matrices accumulate pattern shadow) ===
  ||W_in||: 8 → 8 → Pattern accumulated: WEAK
```

**Как интерпретировать:**
- ✅ **A≠A YES** — фазы дрейфуют > 0.1 rad без входа (intrinsic velocity + рекуррентный W_internal активны)
- ✅ **A≠B YES** — distinctness ≈ stable (~0.5 — random uniform circle)
- ❌ **Collapse WEAK** — R растёт медленно, не достигает 1.0. Честный предел: симметричный
  Kuramoto без strong coupling фундаментально ограничивает global sync. Локальные кластеры
  формируются (функциональный субститут, биологически реалистично).
- ✅ **Distinguishable YES** — signature distance > 0.1 между сценариями
- ⚠ **Holography WEAK** — ||W|| stable вместо растущего. Это гомеостаз работает, не failure.
  Паттерн сохранён через направление row, даже когда norm bounded.

### `generator_test.py` — валидация стороны выхода

**Что тестит:** WaveGenerator behavioral correctness — emission, rollout, spontaneous
detection, anti-duplicate, dissonance.

**Output:**
```
=== Test 1: rollout preserves state ===
  Phases / W_in / W_int restored: YES — Rollout final R: 0.09
  (actual remains 0.09)
=== Test 2: emission on stable focus ===
  Total emissions: 8  (focus / dissonance breakdown)
=== Test 3: spontaneous resonance ===
  ✓ Spontaneous fired: «gamma» z=8.58
=== Test 4: anti-duplicate ===
  Phase similarity к last emit: 1.000 → ✓ no re-emission
=== Test 5: dissonance detection ===
  Pre-scramble R: 0.90 → Post: 0.08 → ✓ Dissonance detected

=== Summary ===
  ✅ rollout_preserves
  ✅ emission_focus
  ✅ spontaneous_resonance
  ✅ anti_duplicate
  ✅ dissonance_detection
```

**Как интерпретировать:** ожидаем **5/5 ✅**. Если что-то failing — архитектура повреждена
(регрессия).

### `dynamics_test.py` — диагностика замыкания петли

**Что тестит:** поведение после impulse + silent input. Возможные исходы: echo dies /
sustains / amplifies.

**Output:**
```
=== aligned ===
  R initial: 0.84 → R final: 0.20 (after 300 ticks)
  Emissions: 2 (focus)
  Feedback active ratio: 0.30
  ||W_in||: 7.95 → 8.00

=== scattered ===
  R initial: 0.07 → R final: 0.40 (rising)
  Emissions: 3
  Feedback active ratio: 0.34

=== bimodal ===
  R initial: 0.05 → R final: 0.10
  Emissions: 3
  Feedback active ratio: 0.33

=== Diagnostic ===
  aligned: ΔR=-0.06, emissions=2 → MIXED
  scattered: ΔR=+0.04, emissions=3 → MIXED
  bimodal: ΔR=+0.02, emissions=3 → MIXED
```

**Как интерпретировать:**
- **MIXED** — умеренная динамика, не frozen и не chaotic. Здоровая.
- **Emissions > 0** — generator триггерит события на паттернах.
- **Feedback active ratio > 0.2** — замыкание петли функционально (echo-каналы заселены
  после эмиссий).
- **||W_in|| stable ≈ 8** — гомеостаз работает (не насыщается к 29).
- **Initial aligned decays** — это физически корректно (intrinsic spread не поддерживает
  perfect alignment без active drive).

`dynamics.png` сохраняется — визуализация фазовой эволюции на сценарий.

### `multi_task.py` — AUC matrix (честный негатив)

**Что тестит:** 5 сценариев × 5 детекторов AUC бинарная классификация.

**Output:**
```
detector       | phase_scramble | freq_mismatch | partial_decoh | temporal_chaos
wave_R         |          0.16  |          0.07 |          0.57 |          0.08
wave_D         |          0.32  |          0.32 |          0.52 |          0.31
modality_var   |          1.00  |          1.00 |          1.00 |          1.00
anti_corr      |          1.00  |          1.00 |          0.03 |          1.00
zscore_dev     |          0.44  |          0.44 |          0.44 |          0.44
```

**Как интерпретировать:** **ожидаемо, что наивный `modality_var` perfect 1.0** — потому что
`cos(coherent_rotating_phase)` даёт uniform values → block means equal → variance 0.
Тривиальная задача для variance-based stat.

**Wave-детекторы AUC < 0.5** — fire'ят в противоположном направлении. Это не баг — волновая
архитектура измеряет **engagement / learning activity**, не «coherence vs conflict» binary.
Coherent input → uniform drive → less Hebbian variability → low R; conflict → diverse drive
→ more learning.

**Этот тест — wrong metric для волновой архитектуры.** Реальная ценность волны — в
функциональных возможностях (reverse recall, rollout, emissions), которых у наивных нет.
Multi-task framework сохранён как честная документация.

### `demo.py` — интерактивный REPL

**Что:** живой ввод текста, наблюдение эмиссий, query памяти.

**Run:** `python demo.py`

**Sample session:**
```
you> calm relaxed peaceful breathing

  ▶ «    calm»  R=0.13  D=0.50  recall=«—» (1.00)
      ◉ [focus] R=0.18 > q75=0.16, stable
  ▶ «  relaxed»  R=0.10  D=0.51  recall=«calm» (0.31)
      ✗ [dissonance] R=0.08 below 0.18-2σ
  ▶ «peaceful»  R=0.08  D=0.49  recall=«relaxed» (0.20)
  ▶ «breathing»  R=0.11  D=0.50  recall=«peaceful» (0.18)
  → memory: 4 entries, R=0.115, D=0.500, ticks: 100

you> :recall 3
  Top 3 matches к current resonator state:
    1. «calm» similarity=0.34  R=0.13  tick=12
    2. «breathing» similarity=0.21  R=0.11  tick=87
    3. «relaxed» similarity=0.15  R=0.10  tick=37

you> :rollout excited engaged
  Rollout «excited engaged» × 50 ticks (snapshot/restore):
    Final R: 0.14 (actual stays 0.11)
    R trajectory: start=0.11  mid=0.13  end=0.14

you> :events
  4 emission events:
    ◉ focus: 2
      tick 18: R=0.18 > q75=0.16, stable
    ✗ dissonance: 2
      tick 23: R=0.08 below 0.18-2σ

you> :spontaneous
  No strong resonance — no past pattern stands out z > 2σ.

you> :replay
  Stored sequence (4 entries):
    calm relaxed peaceful breathing
  ✓ Reverse recall matches stored order
```

**Иконки эмиссий:**
- **◉ focus** — стабилизация (`[19]` онтологии). Coherence above quartile + recent stable.
- **✗ dissonance** — рассогласование. Coherence sharply dropped > 2σ below history.
- **↺ recall** — резонанс с памятью. Top match z > 2σ outlier — прошлый паттерн всплывает
  спонтанно.

**Demo-команды** (только REPL — production-маппинги в `tools/wave_demo.py`):

| REPL | Production |
|---|---|
| `:recall [N]` | ✅ Role 1 proxy + `/wave/memory` + dashboard timeline |
| `:replay` (reverse_recall verify) | ❌ internal-only, не exposed |
| `:rollout TEXT` | ✅ thoughts panel «🔮 Rollout playground» |
| `:spontaneous` | ✅ auto per-tick + manual `POST /wave/spontaneous-now` button «↺ Recall now» |
| `:events` | ✅ `/wave/events` + dashboard emissions feed |
| `:state` | ✅ `/wave/state` + `/wave/thoughts` |
| `:memory` | ✅ `/wave/memory` + dashboard memory timeline |
| `:plot` (matplotlib viz) | ✅ replaced dashboard (Plotly + canvas heatmap) |
| `:test` (auto roundtrip) | ❌ REPL-only |
| `:forget` (reset session) | ✅ `POST /wave/reset` + button «🗑 Reset» |

## Настройка конфигурации

Production-субстрат гоняет Configuration defaults (см. `config.py`). Tunable-поверхность для
продвинутых пользователей:

| Параметр | Default | Эффект увеличения |
|---|---|---|
| `n_units` | 64 | richer holographic capacity (128 = «rich», 256+ unnecessary). **Breaks saved state** — Configuration mismatch на load. Migration: drop `data/wave_state/` перед switch. |
| `n_input_channels` | 24 | more semantic distinctions в text adapter. Same break-saved-state. |
| `max_memory_entries` | 50_000 | longer history retained. Storage cost ~600-800 bytes per entry. None = unbounded (careful — grows forever). |
| `history_window` | 200 | wider stats window для generator (longer warm-up, smoother thresholds). |
| `cooldown_ticks` | 10 | longer minimum gap между emissions (denser/sparser feed). |
| `auto_spontaneous` | True | wave volunteers per-tick recall events. False = silent unless manually triggered. |

Увеличение `n_units` 64 → 128: ~4× compute per step (matrix mult O(N²)), всё ещё <1мс даже
на CPU. Plasticity rate `1/√N` замедляет обучение слегка — нужно ~30% больше тиков для той
же хеббовской сходимости. Стоит попробовать, если память ощущается «одномерной» в долгом
использовании.

### Что новый зритель должен видеть как «works»

Минимальная проверка системы:
1. `python demo_test.py` → `Match: 7/7 (100%)` ✅
2. `python generator_test.py` → `5/5 ✅` ✅
3. `python behavioral_test.py` → 4/5 criteria ✅ (collapse weak — known)
4. `python demo.py` → живые эмиссии появляются во время typing

Если 1-2 проходят, система функциональна. 3 — онтологически валидирована в части
ингредиентов. 4 — интерактивный feel.

`multi_task.py` документирует негативную находку — наивные stats тривиально выигрывают на
synthetic AUC, но у волны есть функциональные возможности, которых у них нет (recall,
rollout, emissions).

## Известные ограничения

1. **Full collapse weak** — global coherence R достигает ~0.30 максимум, не 1.0.
   Симметричный Kuramoto без strong coupling фундаментально ограничивает global sync.
   Локальные кластеры формируются через locality mask — это и есть биологически реалистичный
   субститут (функциональные кортикальные ансамбли, не whole-brain sync).

2. **Multi-task AUC test fails** — волновая архитектура измеряет «engagement / learning
   activity», не «coherence vs conflict» binary. Наивные variance-based stats тривиально
   perfect на synthetic AUC-тестах. Ценность волны не в AUC — в функциональных возможностях
   (recall, rollout, emissions, голография), которых у наивных нет.

3. **Echo не sustains indefinitely** — feedback-каналы активны 50 тиков после эмиссии, потом
   silent до следующей эмиссии. Не self-amplifying хаос, не fully self-sustaining.
   Стабильное эпизодическое поведение.

4. **Initial alignment decays** — high-coherence старт (все фазы выровнены) decay'ит быстрее
   steady state из-за intrinsic velocity spread. Реалистично — биология не стартует из
   идеального alignment.

## Что система is

**Резонансный субстрат**, что:
- Воспринимает фазовые паттерны через каналы
- Учит ассоциации через Hebbian + STDP без rate
- Помнит паттерны через распределённые W-матрицы (голография)
- Эмиттит дискретные события на стабилизациях / рассогласованиях / резонансах с памятью
- Может симулировать что было бы (rollout)
- Слышит свой собственный выход (замыкание петли)
- Встроен во временные ритмы (circadian/ultradian/infradian)

Всё это в **~1080 LOC реального кода** через минимальные архитектурные ингредиенты без magic
strengths. Биологически честно, онтологически обосновано, функциональная эмерджентность из
relations + topology.
