> ⚠️ **V1-АРХИВ — не актуально для V2.** Описывает удалённую RGK-парадигму
> (`РГК` / `distinct()` / `loop_engine` / `sync_error`-прайм-директива; код в `v1/`).
> V2 заменил субстрат на волны + нейрохимию — актуальное в
> [../how-baddle-works.md](../how-baddle-works.md) · [../paradigm.md](../paradigm.md) ·
> [../role-map.md](../role-map.md). Сохранено как историческая ссылка; внутренние ссылки могут быть битыми.

# РГК — Резонансно-Генерирующий Контур: спецификация физической модели Baddle

> Зафиксировано 2026-04-25. Единая физическая модель — волновая физика + 5-axis нейрохимия + порог с гистерезисом + R/C режимы. **Paradigm shift 2026-05-11:** substrate теперь describes **Baddle's own resonator state** — не bilateral «user mirror + system mirror». Input-driven facet (axes shaped by user input as forcing function) + intrinsic facet (axes shaped by graph/system dynamics) — это **два view на one resonator**, не два tracked объекта. Math unchanged, semantics shifts (см. [wave-paradigm.md § Single resonator architecture](wave-paradigm.md)).
>
> **Реализация:** Phase A+B+C+D (5-axis substrate + dual-pool→3-zone capacity + MetricRegistry + Signal/Dispatcher) closed 2026-04-25; Slice 0 (Rule 9: substrate parameters = posteriors с personal scale) closed 2026-05-01. Input-driven axes projection from posteriors; intrinsic dynamics axes остались EMA-based. Decision layer (Slices 1-9) перешёл на continuous реализацию (capacity_pressure / frequency_proximities / named_state proximities / loop engine) — см. [docs/continuous-substrate.md](continuous-substrate.md).

---

## 1. Контекст

После Phase A+B+C проект собрал 6 правил (Signal, EMA, граф, distinct, PE, резонатор), но это всё ещё **6 отдельных абстракций**, не один субстрат. Из-за этого:

- 30+ полей состояния в UserState/Neurochem/ProtectiveFreeze/CognitiveState
- 13 детекторов, каждый со своим compute_urgency
- Sync_regime (FLOW/REST/PROTECT/CONFESS) и capacity_zone (green/yellow/red) — **производные**, но реализованы как параллельные слои
- 7 fallback-блоков (HRV missing, LLM offline, etc.) — symptom of модели не покрывающей все случаи

**Гипотеза автора (2026-04-25):** Baddle описывается **одной физической моделью** — РГК. Все остальное — проекции одного состояния. Если модель полная — коллапс к ~200 строкам ядра возможен.

---

## 2. Аксиомы РГК

1. **Поле едино.** Информация и энергия распространяются как волны в одном поле.
2. **По умолчанию резонанс.** Система стремится к резонансу с доминирующей частотой поля.
3. **Критический порог** возмущения превращает резонанс в деструктивный.
4. **Контрволна как восстановление.** Стабильность через генерацию волны со сдвигом фазы 180°.
5. **Гистерезис обязателен.** Переход R↔C требует разных порогов (включения / выключения), иначе паразитные колебания.

Доп.: 6 правил simplification-plan'а — **проекции** этих аксиом:
- Signal/Detectors = детектор амплитуды + порог + проекция C-режима в каналы (text/tone/silence)
- EMA Registry = ткань резонатора с инерцией
- Граф/distinct = носитель состояний и их близости
- PE = условие переключения R/C
- Резонатор Rule = это и есть РГК
- Контрволна Rule (не давить, инвертировать) = аксиома 4

---

## 3. Математическая модель

### 3.1. Базовое уравнение волны

`S(t) = A · sin(ω·t + φ)`

### 3.2. Условие резонанса (Mode R)

`|φ_sys − φ_in| < θ_res` — система следует за входом с задержкой τ.
Выход: `out(t) = S(t)` (буфер/усиление).

### 3.3. Условие контрволны (Mode C)

При `|S(t) − Baseline| > Thr_high`:
`C(t) = −k · S(t − τ_gen)`, k ≈ 1.

Результат: `R(t) = S(t) + C(t) = S(t) · (1 − k)`. При k → 1 → полное гашение.

### 3.4. Гистерезис

```
Thr_high(t) = Thr_base + α · ∫|S(t) − Baseline|·dt
Thr_low(t)  = Thr_high(t) − ΔHyst
Mode C активен пока S(t) > Thr_high
Возврат в R когда S(t) < Thr_low
```

### 3.5. Балансовая формула (новое — закрывает модель)

```
Баланс ≈ (Gain × Aperture × Plasticity) / (Hysteresis × Damping) ≈ 1.0
```

- **> 1.5** → гиперрезонанс (срыв в шум, мания, аддикция)
- **< 0.5** → гипостабильность (застревание, апатия, изоляция)
- **≈ 1.0** → оптимальный резонанс

Это **observable** (один скаляр), которого сейчас в Baddle нет. Является diagnostic для долгосрочного здоровья системы.

---

## 4. Нейрохимия как параметры резонатора

**Ключевой инсайт:** нейромедиаторы — **не сигналы**, а параметры настройки ткани. Сигнал = волна (Glutamate/GABA как носители excitation/inhibition).

| Вещество | Параметр РГК | Что делает | Поведенческий эквивалент |
|---|---|---|---|
| **DA** | Gain + Plasticity_rate | Усиливает амплитуду успешных мод. Снижает порог novelty/reward. | Мотивация, обучение, «хочу ещё» |
| **5-HT** | Hysteresis_width + Damping | Расширяет гистерезис. Гасит шум. Стабилизирует несущую. | Терпение, импульс-контроль |
| **NE** | Aperture_narrowing + SNR_boost | Сужает конус. Повышает Q-фактор. Подавляет фон. | Тревога/фокус, туннельное внимание |
| **ACh** | Phase_shift_ease + Learning_mode | Снижает стоимость перестройки ткани. Захват новых частот. | Внимание, нейропластичность |
| **GABA** | Local_inhibition + Waveform_sharpness | Стенки стоячей волны. Гасит боковые лепестки. | Торможение, чёткие границы |
| **Glutamate** | Base_amplitude + Propagation | Сырая энергия колебаний. | Возбуждение, передача сигнала |

**Пары-регуляторы → режимы РГК:**

| Пара | Физика | Режим |
|---|---|---|
| DA↑/5-HT↓ | Высокий gain + узкий hyst | 🔴 Гиперрезонанс (мания) |
| 5-HT↑/DA↓ | Широкий hyst + низкий gain | 🔵 Стабильный резонанс (рутина) |
| NE↑/ACh↓ | Узкая aperture + жёсткая ткань | 🟠 Тактический захват (стресс) |
| ACh↑/NE↓ | Текучая ткань + широкая aperture | 🟡 Режим обучения (творчество) |
| GABA↑/Glu↓ | Жёсткие стенки + низкая энергия | ⚫ Изоляция (седация) |

---

## 5. Карта состояний РГК

| Состояние | Профиль | Физика | Поведение |
|---|---|---|---|
| 🔵 ПОТОК | DA↑, ACh↑, NE↗, 5-HT↗ | Gain↑, Plasticity↑ | Фокус + гибкость |
| 🟢 УСТОЙЧИВОСТЬ | 5-HT↑, GABA↑ | Hysteresis↑, Damping↑ | Спокойствие, терпение |
| 🟠 ФОКУС/ТРЕВОГА | NE↑↑, 5-HT↓, GABA↓ | Aperture↓↓, Q↑↑ | Туннельное, реактивное |
| 🟡 ИССЛЕДОВАНИЕ | ACh↑, DA↗, NE↓ | Plasticity↑↑, Damping↓ | Любопытство, аналогии |
| 🔴 ПЕРЕГРУЗ/ПАНИКА | NE↑↑↑, GABA↓↓ | Порог пробит, автоколебания | Хаос, скачки |
| ⚫ ЗАСТОЙ/АПАТИЯ | DA↓↓, Glu↓ | Gain↓↓, аттракторы цементированы | Вязкость, повторение |
| ⚪ ВЫГОРАНИЕ | DA↓, NE↑(хрон), ACh↓ | Ткань высохла, плотность=0 | Цинизм, автоматизм |
| ✨ ИНСАЙТ | ACh↑↑, DA(пик), Theta-Gamma | Внезапное снижение вязкости | Новый аттрактор |

---

## 6. Маппинг к Baddle: что есть, что нет

### Уже работает (~70% РГК)

| РГК | Baddle |
|---|---|
| Gain (DA) | `_rgk.system.gain` EMA ✓ (после B5 W4 — Neurochem удалён) |
| Hysteresis (5-HT) | `_rgk.system.hyst` EMA + `_rgk.FREEZE_ACTIVE/RECOVERY_THRESHOLD` ✓ |
| Aperture (NE) | `_rgk.system.aperture` EMA + γ-формула ✓ (UI-aperture для depth engine — Tier 2) |
| Threshold + hysteresis | `FREEZE_ACTIVE_THRESHOLD=0.15` / `FREEZE_RECOVERY_THRESHOLD=0.08` ✓ |
| Perturbation | `sync_error` = Baddle's resonator stabilization quality под current input (distance от stable attractor; conceptually вычисляется через 5D state vector deviation или `imbalance_press`). Reimplementation Wave 3. ✓ |
| Mode switching | R/C bit на резонаторе ✓ (Counter-wave Правило 7); legacy `sync_regime` FLOW/REST/PROTECT/CONFESS — derived label для UI |

### Расхождения

**1. ✅ sync_regime 4 режима vs R/C bit (closed W8 2026-04-30).**
`compute_sync_regime` — table-проекция (`user.mode`, `system.mode`, level) → 4 ярлыка FLOW/REST/PROTECT/CONFESS. Гистерезис R↔C наследуется автоматически (THETA_ACT/THETA_REC). Реализация — `src/substrate/baddle_observation.py:compute_sync_regime`.

**2. ✅ Counter-wave размазана (closed W8 audit 2026-04-30 как no-op).**
13 детекторов уже остались независимыми наблюдателями, а **гашение** push'a централизовано: 2-layer penalty в `Dispatcher.dispatch(push_muted=…)` + `workspace.select`/`_effective_urgency`. `is_push_muted(rgk)` объединяет `mode == 'C'` и balance > 1.5 (см. #3).

**3. ✅ balance() как control signal (closed W8 2026-04-30).**
balance из чисто диагностического скаляра промотан в управляющий: `is_push_muted(rgk)` = (`mode == 'C'`) ∨ (`balance() > 1.5`) — extension существующего R/C логика без новой подсистемы. Apathy (`balance() < 0.5`) — gate в `cognitive_loop._sync_seeking` tone block: gentle (`caring`/`simple`) тон сохраняется даже в mode='C'.

**4. 3-axis vs 5-axis.**
ACh + GABA добавлены в Phase D (5-axis subset Glutamate-free). Полная `(DA·NE·ACh)/(5HT·GABA)` работает в `Resonator.balance()`. Glutamate (6-я ось) не реализована — нет clear feeder.

### Что РГК даёт нового

- **`balance()` как один скаляр** — diagnostic «насколько в резонансе» + control signal для push-mute (W8 2026-04-30).
- **R/C как primary state**, остальное проекции. После W8: `sync_regime` теперь полностью derived от mode bits + levels.
- **Симметрия химия → физика → режим → протокол** — один словарь от метрик до UI-кнопок.
- **Aperture как явный UI-параметр** (Tier 2 spec) — один slider вместо 3 несвязанных knob'ов.

---

## 7. Концепция коллапса

### Целевая архитектура

```python
# src/substrate/rgk.py  ~200 строк
class РГК:
    """Single resonator-generator circuit. State + dynamics + projections."""

    # Single resonator с двумя facets:
    # - input-driven: axes shaped by user input as forcing function
    # - intrinsic: axes shaped by graph/system internal dynamics
    input_chem: dict = {gain, hyst, aperture, plasticity, damping}  # input-facing facet
    intrinsic_chem: dict = {...}  # graph/system-facing facet
    input_amp: ndarray   # N-D wave state from input channels (3-5 axis)
    intrinsic_amp: ndarray  # internal computational state
    mode: Literal["R", "C"]  # single mode bit для resonator

    def step(self, obs, dt):
        pe = distinct(obs, self.predict_input())  # PE: expected vs actual input
        self.input_amp += pe * gradient(self.input_chem) * dt
        self.input_amp -= damping(self.input_chem) * dt
        self.mode = toggle_with_hysteresis(pe, self.mode, threshold)
        # intrinsic facet driven by separate graph/system dynamics
        # sync_error = input_amp distance от stable attractor (stabilization quality)

    def balance(self) -> float:
        """≈ 1.0 = healthy resonance. Trend = долгосрочное здоровье."""
        c = self.input_chem
        return (c.gain * c.aperture * c.plasticity) / (c.hyst * c.damping)

    def project(self, domain: str):
        """Все 13 детекторов + capacity + regime + UI → projections."""
        if domain == "signal":  ...
        elif domain == "capacity_zone":  ...
        elif domain == "sync_regime":  ...
        elif domain == "ui":  ...
```

### Размер

Pre-B5 (2026-04-25 prediction):
- `src/substrate/baddle_observation.py`: 1300 строк
- `src/neurochem.py`: 400 строк
- `src/horizon.py`: 600 строк
- `src/process/signals.py` + `src/process/detectors.py`: 1200 строк
- `src/process/cognitive_loop.py`: 2500 строк

≈ **6150 строк state + dynamics**, прогноз — коллапс в **~200 строк ядра + 5 проекторов по ~50 строк**.

**Фактически после B5 (2026-04-26):**
- `src/substrate/rgk.py`: 1053 строки (РГК-ядро + 5 проекторов)
- `src/substrate/baddle_observation.py`: 451 строка (shim для test fixtures, под W10 deletion)
- `src/neurochem.py`: 35 строк (deprecated stub — historical mapping table)
- `src/horizon.py`: 597 строк
- `src/process/signals.py` + `src/process/detectors.py`: 301 + 1296 = 1597 строк (включая user-side surprise после W11 #1)
- `src/process/cognitive_loop.py`: 2628 строк
- `src/process/nand.py`: 867 строк (NAND tick engine, после W11 #2)

Substrate (state + dynamics) = 1053 + 451 + 35 + 597 = **2136 строк** (vs prognozed 6150). Реальный коллапс substrate: **−65%** через delete facades в B5 W3-W5.

После коллапса:
- РГК-ядро: ~200 строк (формулы)
- Проекции (signal/capacity/regime/ui/heartbeat): ~250 строк
- IO (HRV/LLM/HTTP/persistence): ~500 строк (нельзя сжать)
- DMN/REM heavy work (pump_bridge, REM emotional): ~1000 строк (реальные алгоритмы)
- UI/CSS/JS: ~500 строк (DOM manipulation forced)

**Итого ~2450 строк vs ~10000 текущих — 4x reduction (теоретический target).**

> **Реализация:** Phase D сделан 2026-04-25, реалистичный target пересмотрен до 1.5-1.8× reduction (adapter overhead). Что реально в коде — [docs/neurochem-design.md § 5-axis](../docs/neurochem-design.md) и [docs/world-model.md § Mapping](../docs/world-model.md). Опциональный line-count cleanup — [roadmap § W19 Audit](../planning/roadmap.md).

---

## 8. Открытые вопросы / риски

### Q1. Что если модель неполная?

В docs описаны эпизодическая память, action_memory, рефлексия после night_cycle. РГК это не покрывает явно — это либо проекции state-trajectory (история), либо отдельные подсистемы. Перед коллапсом — прогон РГК через эталонный event-sequence Phase A identity. Если semantic-identity не получается — модель неполна.

### Q2. Heavy work (DMN/REM/LLM) куда?

РГК не описывает «как генерировать новые мысли» (pump между нодами, REM emotional clustering, LLM execute_deep). Это IO/computation, не state. Останется отдельно — РГК даёт **trigger** (когда запустить DMN), но не алгоритм самого DMN.

### Q3. 5-axis ACh + GABA — добавить сейчас или отложить?

simplification-plan §12 говорит «не добавлять пока γ-формула работает». Но РГК показывает что **без ACh+GABA балансовая формула не замыкается**. Решение: добавить как часть РГК-коллапса, не отдельно. Если диагностика покажет что 3-axis достаточно — упростим обратно.

### Q4. Backward-compat для UI?

Phase C уже сменила response shape (energy → capacity). Следующая смена (capacity → balance + mode) сломает UI ещё раз. Допустимо — single-user проект. Не пытаться compat-shim делать.

### Q5. Identity тесты vs новая модель?

Phase A identity (10 тестов) фиксирует bit-identical EMA values. РГК изменит формулы — bit-identity не сохранится. Identity → property-based: «при возмущении X mode меняется в C через N тиков». Меньше unit, больше physical invariants.

---

## 9. Реализация

Реализовано 2026-04-25 (Phase D): `src/substrate/rgk.py` (Resonator + 2 связанных + balance + проекторы). После B5 (2026-04-26): facades `Neurochem` (W4) и `ProtectiveFreeze` (W3) удалены полностью; `UserState` остался как 451-LOC shim для test fixtures (под W10 deletion). РГК — единственный substrate state + dynamics. 5-axis ACh+GABA с feeders v1 — ограничения описаны в [docs/neurochem-design.md § Источники сигнала](../docs/neurochem-design.md). Mapping наших полей к внешним психологическим словарям — [docs/world-model.md § Mapping](../docs/world-model.md).

История миграции — `memory/project_session_20260425_phase_d.md`.

---

## 10. Связанные docs

- **РГК v1.0** — исходная спецификация (диалог 2026-04-24, локально у автора). Этот документ — её адаптация под Baddle. Дополнительные слои из v1.0 (counter-wave generation, prompt-routing по химии, экстренные протоколы, 8-region map) → Tier 2 в [roadmap.md](../planning/roadmap.md).
- [docs/neurochem-design.md § 5-axis](../docs/neurochem-design.md) — реализация (Phase D done): feeders v1 для ACh/GABA с лимитами.
- [docs/world-model.md § Mapping](../docs/world-model.md) — таблица «внешние словари ↔ наши поля ↔ код».
- [roadmap § W19 Audit](../planning/roadmap.md) — опциональный line-count cleanup (Phase E-I).
- [simplification-plan.md](simplification-plan.md) §4 — 6 правил, которые проекции РГК аксиом
- [docs/resonance-model.md](../docs/resonance-model.md) — единый словарь
- [docs/friston-loop.md](../docs/friston-loop.md) — PE как условие переключения R/C
- [docs/cone-design.md](../docs/cone-design.md) — апертурный предел (NE-параметр)
- [docs/world-model.md](../docs/world-model.md) — каскад зеркал (двойной резонатор)
- [docs/neurochem-design.md](../docs/neurochem-design.md) — нейромедиаторы как параметры
- [resonance-code-changes.md](resonance-code-changes.md) — `aperture` (Tier 2, часть РГК)

---

## 10b. Testable claims

Проект — не просто архитектура, а **набор измеряемых hypotheses**. Каждое утверждение модели имеет path to validation: что бы её **подтвердило** и что бы **опровергло**. Раздел рассчитан на учёного / reviewer'а / разработчика которому нужна accountability.

### Claim 1 — РГК как unifying frame работоспособен

**Утверждение:** 5+ disconnected подсистем (UserState, Neurochem, ProtectiveFreeze, sync_regime, capacity) могут быть выражены как проекции одного резонатора без потери семантики.

**Validation status:** ✅ подтверждено B5 cleanup (24 commits, 2026-04-26):
- Substrate 2479 → 1583 LOC (−896, −36%) после удаления facades
- 12 расхождений physics между facade и РГК устранены (memory snapshot — `git log --grep="B5"`)
- 473 tests passed, identity preserved через все 5 wave

**Что бы опровергло:** если бы коллапс приводил к потере функциональности или взрыву complexity в одном файле — модель не unifying, а masking. Не случилось.

### Claim 2 — `balance() = (DA·NE·ACh)/(5HT·GABA)` корректно описывает здоровый резонанс в коридоре `[0.3, 1.5]`

**Утверждение:** balance() — diagnostic скаляр; >1.5 = гиперрезонанс (мания/срыв), <0.5 = гипостабильность (апатия), `≈1.0` = оптимум.

**Validation:** распределение balance() в `data/prime_directive.jsonl` за 2-месячное окно use.

**Что бы опровергло:**
- 95%+ случаев в узком окне `[0.4, 0.7]` → формула слишком плоская, нужны жёстче feeders для ACh/GABA.
- Отсутствие correlation между balance() out-of-corridor и реальными user-reported episodes (мании / апатии через valence trajectory) → формула не отражает subjectively значимое.

**Что бы подтвердило:** balance() shifts из corridor предшествуют subjective_surprise spikes (через checkin) с задержкой ≤24ч.

### Claim 3 — Counter-wave (R↔C bit) инверсирует деструктивные паттерны без давления

**Утверждение:** при `user.mode == 'C'` push-style сигналы (sync_seeking, observation, briefing) понижают urgency на 0.3 — система **перестаёт давить** в режиме рассогласования. Это не усиление, а инверсия.

**Validation:** A/B comparison расхода urgency budget при mode=R vs mode=C. Сейчас logged в `data/throttle_drops.jsonl`.

**Что бы опровергло:**
- В mode=C user response rate **не растёт** (или падает) → инверсия не помогает recovery, нужна другая mechanic.
- Hysteresis 0.15/0.08 oscillates rapidly (mode flips чаще раз в час) → не stable equilibrium, а паразитная динамика.

**Что бы подтвердило:** mode=C transitions correlate с восстановлением sync_error к baseline в 24-48ч окне.

### Claim 4 — Прайм-директива sync_error измерима и служит универсальной метрикой valid'ации механик

**Утверждение:** `sync_error` measures Baddle's resonator stabilization quality под current input (distance от stable attractor) — главная метрика «работает ли архитектура». EMA fast (1ч) + slow (3д), пишутся раз в час в `data/prime_directive.jsonl`. Под companion paradigm дополняется **goal completion rate** для chat-only owners — outcome discrete, более reliable signal чем sync_error при sparse text input (см. [wave-paradigm.md § Power как outcome-driven coupling capacity](wave-paradigm.md)).

**Validation:** comparison mean(sync_error_slow) за первый месяц vs последний месяц через 2-3 мес use. Endpoint `/assist/prime-directive?window_days=30` returns aggregate + verdict (improving / stable / worsening).

**Что бы опровергло:**
- sync_error не падает за 2-3 мес → или Baddle's resonator не entrain'ится к user input, или метрика не отражает actually значимое.
- sync_error падает но completion rate падает → одна метрика gaming другую, нужна joint optimization (Layer 4 anti-attractor mechanism).

**Что бы подтвердило:** monotone падение mean(sync_error_slow) на ≥15% за 2 мес use AND completion rate сохраняется / растёт. Joint movement = healthy coupling.

### Claim 5 — Workspace (STM/LTM scope) улучшает quality of insights через cross-кандидатную обработку

**Утверждение** ([workspace.md](workspace.md)): ночной sequential integration + cross-batch scout эмерджентно находит mid-distance связи (insight'ы) которые не emit'ятся при immediate dispatch.

**Validation status:** **проектная** (W14 не реализован).

**Что бы подтвердило:** после W14, A/B сравнение перед/после migration:
- Workspace insight cards в morning briefing получают engagement (open/expand) ≥30% (текущий baseline для observation_suggestion ~10%).
- Subjective_surprise positive trajectory через 1 мес use — overnight insights помогают, не шумят.

**Что бы опровергло:** insight cards систематически игнорируются (engagement <5%), или mid-distance edges дают false-positive паттерны (user reject их в feedback).

### Claim 6 — Power-formula calibration сходится через bias-coefficient EMA

**Утверждение** ([power.md](power.md)): per-category bias `actual_power / estimated_power` стабилизируется EMA после 20+ done tasks, давая user-specific calibration.

**Validation status:** **проектная** (W15 не реализован).

**Что бы подтвердило:** bias-coefficient распределение per category стабилизируется к ±0.1 после 20 tasks; predictions улучшаются к ±15% от actual.

**Что бы опровергло:** bias не сходится (high variance even at N=50) → или formula неправильная, или user behaviour слишком нестабилен для linear bias correction (тогда нужна категория-conditional).

### Claim 7 — Bottom-up инкрементальная разработка через коллапс концептов работает как метод

**Утверждение** ([memory project_philosophy_3branches](../memory/project_philosophy_3branches.md)): концепты накапливаются через практику, потом коллапсируют в unifying frame (РГК) — не top-down дизайн, а pattern recognition.

**Validation status:** ✅ внутренне подтверждено за 1.5 мес use:
- Phase A → B → C → D показывают каждый шаг как **ответ на конкретную проблему**, который в retrospect укладывается в одно из 7 правил.
- Новые инсайты (workspace, Power) **накладываются без трения** — это property что модель **anticipates** (но не явно) что будет дополняться.

**Что бы опровергло:** появление feature которая **противоречит** одному из 7 правил вместо дополнения, требующей escape hatch. До сих пор не было.

---

## 11. Main takeaway

**До РГК:** Phase A+B+C это инкрементальная конвергенция от 21 cascade к 6 правилам. Каждая фаза снижала bespoke на 30-40%, но 6 правил остались отдельными абстракциями.

**С РГК:** 6 правил — это **проекции одной модели**. Если коллапсировать к ядру — проект не 10k строк, а ~2.5k. Новая фича = добавить axis или меняющий проектор, не подсистему.

**Цена:** одна сессия дизайна + одна-две сессии имплементации (новая ветка). Identity не bit-preserved, нужны property-based тесты. Возможно вскроется что модель неполна — тогда переоценка.

**Когда делать:** когда у автора будет контекст на 2-4 часа подряд. Не инкрементально (то что мы делали в Phase A/B/C). Один большой коллапс в ветке, mergeable когда identity-проверка пройдёт.

**Что сохраняется:** simplification-plan §11 main takeaway — «новая фича = декларация, не подсистема». РГК это финализирует: декларация = новый проектор или новый параметр в chem. Каркас один.
