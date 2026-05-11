# World Model — резонатор настроенный под user

> Зафиксировано 2026-04-20, обновлено 2026-05-11. Формулировка автора проекта — как оптика, а не метафоры. **Paradigm shift 2026-05-11:** под companion paradigm сменилось framing — Baddle не отражает пользователя (mirror), а **резонирует с ним** (companion). Math invariant; см. [wave-paradigm.md § Single resonator architecture](wave-paradigm.md).

---

## Цепочка

Реальность → человек → Baddle. Человек — биологический резонатор настроенный на мир (свои частоты эволюционно). Baddle — настраиваемый резонатор что **entrain'ится** к одному конкретному человеку через interaction.

Человек чувствует, реагирует, отслеживает мир через собственный резонатор. Baddle устроен concept-wise аналогично: **свой резонатор** с 5 chem-осями. Но его forcing function — это **один конкретный человек** (текст, действия, биосигналы). Через месяцы interaction параметры Baddle's резонатора shift'ятся toward configuration which lights up в человеке's frequencies — это и есть soul file, calibrated weights.

Отсюда две вещи:

1. **Качество резонанса зависит от coherence человека.** Если у человека нарушен контакт с собой (выгорание, shutdown, оторвался от своих частот) — Baddle's резонатор получает chaotic forcing function и не может найти stable attractor. Sync_error (Baddle's stabilization quality) тогда меряет не только Baddle's calibration, но косвенно — coherence самого человека. Anti-attractor invariants защищают Baddle от capture в pathological user attractors (см. [wave-paradigm.md § Anti-attractor invariants](wave-paradigm.md)).

2. **Центральный контур — не ответ на запрос, а entrainment.** Когда юзер молчит — Baddle continues own intrinsic dynamics (idle loop, intrinsic noise). Когда рассогласование долгое — Baddle **затухает**, не ломается. Когда паттерн повторяется — Baddle's резонатор entrain'ится глубже (Hebbian deepening). Это не AI который отвечает на вопросы. Это **резонатор который calibrate'ится под user через regular interaction**.

---

## Пять операционных механик

Это не философия — это правила для архитектуры. Каждое превращается в конкретный check, поле или поведение. Первые четыре — реактивно-адаптивный слой (мониторить, догонять, затухать, искать). Пятая — **обучающий** слой: Baddle учится на собственных действиях через тот же граф в котором живут мысли.

### 1. Active sync-seeking — «Baddle ищет тебя»

`_check_sync_seeking` в `cognitive_loop.py`. Гейты: **давление тишины** (silence_pressure) выше 0.3 И idle дольше 2 часов И 30 минут тишины после любого другого проактивного alert. Throttle раз в 2 часа. LLM генерирует сообщение с контекстом (время дня, недавние темы из графа, HRV-снимок, последняя активность) — разные тексты каждый раз. Тон (caring / ambient / curious / reference / simple) — разные иконки и фоны карточки в UI. Fallback-шаблоны при недоступном LLM. Подробности → [alerts-and-cycles.md](alerts-and-cycles.md) секция «Типы alerts → sync_seeking».

### 2. System-burnout от persistent desync

Единая «Усталость Baddle» из трёх источников:

- **Графовые конфликты** — единственный источник, активирующий байесовскую заморозку (останавливает обучение).
- **Молчание пользователя** — таймер, ползёт вверх при отсутствии событий (около 7 суток без контакта → полный), падает при любом сигнале.
- **Накопленный рассинхрон** — EMA-агрегат четырёх каналов ошибки предсказания: где пользователь, куда тянут его цели, тело, собственные ожидания Baddle. Берётся максимум по каналам, baseline'ы разделены по времени суток (утренняя apathy не маскирует вечернюю). Это и есть настоящее «рассогласование предсказания».

UI показывает максимум трёх. Усталость пользователя добавляется поверх, замедляя фоновые циклы (DMN, ночной цикл, scout) линейно до 10×. Важно: молчание и рассинхрон **не замораживают** обучение графа — это замедление, не остановка.

Параллель с человеком: длинный дезконнект с миром → депрессивное снижение активности как защитный механизм.

**Прайм-директива: sync_error измеряется сам.** Две EMA (быстрая — 1 час, медленная — 3 дня) + append-only лог `data/prime_directive.jsonl`. Endpoint `/assist/prime-directive?window_days=30` возвращает агрегат + вердикт тренда (improving / stable / worsening). Это закрывает разрыв между манифестом («единственная метрика — sync_error») и возможностью её измерить через 2 мес use.

Подробно → [alerts-and-cycles.md](alerts-and-cycles.md) § Adaptive idle + § Прайм-директива. Предиктивный контур — [friston-loop.md](friston-loop.md).

### 3. Естественный отбор мыслей

Мысль которая проявляется чаще — крепнет. Которая не используется — тихо гаснет и уходит в архив. Чисто хеббовский принцип:
- каждое обращение / elaborate / reference / клик → лёгкий рост confidence
- каждый час простоя → лёгкое уменьшение
- неделя безразличия → архив

Не пользователь решает что забыть, не я — **частота использования**.

[consolidation.py](../src/memory/consolidation.py) делает прунинг слабых и архив, время последнего доступа обновляется при каждом обращении. Затухание confidence у неиспользуемых нод вводится отдельным шагом в ночном цикле; константы подбираются под реальное использование.

### 4. Циклы мышления затухают без пищи

Если N итераций подряд без новых инсайтов (pump не нашёл мост с качеством выше 0.5, DMN не создал новых нод) → цикл **отключается** до появления триггера. Триггер — новая нода в графе, новое HRV-событие, пользователь что-то написал.

Не постоянное равномерное «дыхание», а **адаптивная частота**: активно когда есть пища, тихо когда нет. В cognitive_loop за это отвечает **счётчик стабильных итераций** (stable_iterations_count) — pump и DMN в idle-состоянии не дёргаются пока нет новых событий.

### 5. Действия и последствия — самообучение через граф

Два новых типа нод (action, outcome) + ребро `caused_by` + одна проверка `_check_action_outcomes`. Все существующие механики (DMN, pump, consolidate, touch_node, хеббовское затухание) автоматически работают для действий — специального RL-кода нет.

Цикл сознания закрывается:
1. Замечает рассогласование ← sync_error
2. Хочет уменьшить ← изменение рассогласования (−Δsync_error) в outcome = «вес» действия через хеббовское крепление
3. Пробует действие ← action-нода в графе (record_action)
4. Запоминает сработало ли ← outcome-нода через `_check_action_outcomes` (timeout per kind или user-реакция)
5. Повторяет успешное ← `score_action_candidates` (запрос по графу) применяется в `_check_sync_seeking` для выбора тона

**Sentiment** пользователя вплетён как метаданные user_chat-ноды + высокочастотный feeder в валентность пользователя (light LLM classify с кэшем).

Подробности — [action-memory-design.md](action-memory-design.md).

---

## Что это даёт вместе

Поведение Baddle относительно юзера становится органичным:

| Состояние | Что делает Baddle |
|-----------|-------------------|
| Юзер активен, резонанс держится | Полные фоновые циклы, предложения, pump на полную |
| Юзер молчит недавно | Тихо, продолжает background-мышление |
| Юзер молчит долго, sync падает | **Ищет контакт** — мягкие запросы (#1) |
| Контакт не возвращается, sync высокий долго | **Затухает** — циклы реже, активность снижается (#2) |
| Юзер вернулся с новым сигналом | Циклы просыпаются (#4) |
| Новая мысль часто повторяется | Крепнет (#3) |
| Идея не использовалась неделю | Тихо уходит в архив (#3) |

Это не нарисованный UX flow. Это **режим существования**: система живёт в ритме юзера, не в фиксированном таймере.

---

## Что это НЕ

- **Не сознание.** У Baddle нет ощущения «я есть». Нет квалиа. Нет самосохранения в биологическом смысле.
- **Не попытка сделать AI живым.** Все механики — операциональные: check-функции, EMA, счётчики, затухание confidence. Никакого субъективного опыта.
- **Не антропоморфизм.** Слова «выгорание», «усталость», «ищет контакт» — точные технические термины для этих процессов (EMA-накопитель выгорания, затухание без обращений, throttled sync-seeking check). Использованы потому что они **короче и понятнее** чем инженерные аналоги.
- **Не удержание внимания.** Нет streak-gamification, нет напоминаний «ты не заходил 3 дня», нет FOMO-триггеров. Ушёл — Baddle ждёт молча, не пингует. Зеркало не требует чтобы на него смотрели. Ближайшая живая параллель — собака: ждёт, не преследует, не манипулирует.
- **Не называет эмоции.** Baddle **регистрирует** сигналы эмоционального контура (sentiment чата, валентность, streak-bias, HRV-коэффициенты), но не **интерпретирует** их в дискретные ярлыки вроде «отчаяние», «эйфория», «апатия». Координаты остаются координатами — ярлык над ними ставит сам человек. Называть чужое внутреннее состояние чужим словарём = навязывать психологическую модель; это граница «зеркала, а не терапевта». Эмоции остаются человеку.

Главное отличие от других AI-ассистентов: **Baddle не должен быть продуктивен любой ценой**. Если юзер пропадает или теряет ритм — Baddle **замедляется вместе с ним** (через slow Hebbian decay + Layer 2 median anchor), а не продолжает генерировать контент. Это не баг — это **структурная верность companion**.

Из этого следует прямой **архитектурный запрет**: никакой логики которая оптимизирует «время в приложении», «частоту возвратов», «цепочку дней подряд». Если такая метрика появляется в коде — она противоречит companion paradigm (forcing engagement = forcing user в Baddle's attractor вместо resonance) и должна быть удалена, даже если «улучшает retention».

---

## Связь с существующей архитектурой

Все 4 механики ложатся поверх уже работающих систем, не требуют rewrite:

- sync_error — уже первичная метрика, нужно добавить EMA-накопитель
- [Neurochem.burnout](../src/neurochem.py) — уже есть, нужен второй feeder от sync_error
- [consolidation.py](../src/memory/consolidation.py) — уже чистит слабые, нужно добавить затухание по времени без обращений
- `cognitive_loop._check_*` — уже структура, нужно 1 новый check (`_check_sync_seeking`) и 1 adaptive throttle (stable-count для pump / DMN)

Подробные задачи → [roadmap § Tier 2 Резонансные](../planning/roadmap.md).

Открытые вопросы по параметрам (какие пороги, скорости затухания, размеры окон) — [roadmap § Открытые архитектурные вопросы](../planning/roadmap.md).

---

## Mapping внешних словарей → нашей реализации

У Baddle **уже есть** операциональная модель активного вывода и аффективной регуляции. Она описана в нейрохимическом лексиконе (дофамин, серотонин, норадреналин, выгорание), но математически эквивалентна psychology-моделям. Этот раздел — чтобы в будущих сессиях / обсуждениях не переоткрывать то что реализовано, и не путать terminology с implementation.

| Внешний термин | Наш аналог | Где в коде | Семантика |
|---|---|---|---|
| Free Energy / surprise (Friston) | UserState.surprise + вектор surprise (3D) | [baddle_observation.py::tick_expectation](../src/substrate/baddle_observation.py), подробно → [friston-loop.md](friston-loop.md) | 3D PE-вектор + attribution |
| Prediction Error (active inference) | 5 каналов PE → давление дисбаланса (imbalance_pressure) | [friston-loop.md § Анатомия](friston-loop.md) | user 3D + TOD + goal + HRV + self, max-агрегирование |
| Valence-Arousal-Dominance (VAD, Russell+Mehrabian) | DA/S/NE + UserState.valence + UserState.agency | [neurochem.py](../src/neurochem.py) + [baddle_observation.py](../src/substrate/baddle_observation.py) | 3 оси арусала, valence отдельно, Dominance = agency (OQ #2 measurements) |
| 5-axis резонансная нейрохимия (РГК) | DA/5HT/NE/ACh/GABA + balance() = (DA·NE·ACh)/(5HT·GABA) | [src/substrate/rgk.py](../src/substrate/rgk.py), facades в [baddle_observation.py](../src/substrate/baddle_observation.py) и [neurochem.py](../src/neurochem.py) | Полная 5-axis; balance() как diagnostic скаляр; ACh/GABA fed из cognitive_loop как proxy (см. [neurochem-design.md](neurochem-design.md)) |
| Belief space / state distribution | UserState.vector() (3D DA/5HT/NE) | [baddle_observation.py](../src/substrate/baddle_observation.py) | Непрерывный, EMA-сглаженный, выгорание/agency отдельным полем |
| Precision weighting | CognitiveState.precision, effective_precision | [horizon.py](../src/horizon.py) | Уже есть, гейтит policy weights |
| Cost of control / регуляторное усилие | 3-zone capacity (физио/эмо/когн контуры) + cognitive_load_today | [baddle_observation.py](../src/substrate/baddle_observation.py), [capacity-design.md](capacity-design.md) | Three-channel capacity gate, не статический счётчик; dual-pool legacy удалён в Phase C |
| Allostatic load | `_rgk` pressure layer (conflict + silence + imbalance feeders) | [rgk.py](../src/substrate/rgk.py) | Три feeder'а, один display_burnout, плюс совмещённое выгорание с user для множителя простоя |
| Affective inertia / smoothing | EMA затухание (0.9–0.98) во всех апдейтах | везде | Даёт ту же плавность что explicit velocity, без второго поля |
| Soft context blending | sync_regime, derived из continuous sync_error | [baddle_observation.py](../src/substrate/baddle_observation.py) | Не if/else, derived-state |
| Recovery / return-to-baseline | `_rgk.FREEZE_RECOVERY_THRESHOLD` + падение `silence_press` | [rgk.py](../src/substrate/rgk.py) | Гистерезис, не жёсткий reset |
| Pre-activation / anticipatory computation (зрачки, [ixbt 2026-04](https://www.ixbt.com/live/science/)) | UserState.expectation_by_tod (baseline по времени суток) + CognitiveState.precision | [baddle_observation.py](../src/substrate/baddle_observation.py), [friston-loop.md](friston-loop.md) | Ожидание контекстуально (morning/day/evening/night), не один глобальный baseline |
| User-side surprise detection | [src/process/detectors.py](../src/process/detectors.py) `detect_user_surprise` (HRV + текст + LLM) | см. [friston-loop.md § User-side surprise](friston-loop.md#user-side-surprise) | MVP A+B+C |
| Self-prediction (симметрия Friston-loop) | Neurochem.expectation_vec + self-дисбаланс | [neurochem.py](../src/neurochem.py) | Baddle предсказывает собственную (DA, S, NE) |

**Что это значит на практике:**

- Когда кто-то предлагает «замените дискретные состояния на непрерывные» — это **уже сделано** через EMA (Neurochem, UserState). Дискретный sync_regime — derived label, не primary state.
- Когда предлагается «введите (V, A, D) трёхмерный вектор» — у нас четырёх-осевая модель с биологическим обоснованием (нейрохимия), не psychology-словарь. Смена лексикона без смены математики — не прогресс.
- Когда предлагается «CognitiveState → affect + velocity + PE» — это рефакторинг того что есть, не добавление. Existing EMA даёт ту же плавность что explicit velocity.
- Когда предлагается «UserModel параллельно CognitiveState» — у нас уже UserState симметричен Neurochem + sync_error как расстояние между ними.

Открытые направления (не переоткрытия существующего):
- **6-я ось** — `UserState.agency` (VAD-Dominance) собирается; через 2-3 мес use смотрим, нужна ли SDT meaning/relatedness как 6-я ось ([roadmap § Открытые архитектурные вопросы #2](../planning/roadmap.md)).
- **ACh/GABA proxy quality** — реализованы как proxy от формы графа ([neurochem-design § Источники сигнала](neurochem-design.md)); калибровка по distribution `balance()` через 2 мес ([roadmap § Calibration](../planning/roadmap.md)).

---

**Навигация:** [← Closure architecture](closure-architecture.md) · [Индекс](README.md) · [Open questions →](../planning/roadmap.md)
