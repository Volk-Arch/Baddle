# Карта субстрата — роли, петли обратной связи, наблюдаемые поверхности

> Русская версия. Код каноничен — эти карты дрейфуют,
> так что читай `core/` · `process/`.

> Структурная карта V2 Baddle в одном месте: КТО что делает (конвейер + роли
> компонентов), КАК он саморегулируется (петли вход→состояние→выход→обратная связь) и
> ЧТО наблюдаемо (домены снимка, эмиссии, SSE, эндпоинты). Субстрат в центре; всё
> периферийное служит ему. Сёстры: [paradigm.md](paradigm.md) (принципы + словарь
> резонанса). Код каноничен — эти карты дрейфуют, так что читай `core/` · `process/`.

Три взгляда ниже отвечают на три разных вопроса — **роли** (где каждая часть стоит),
**петли** (как состояние саморегулируется), **поверхности** (что наблюдаемо). Читай тот,
что нужен твоему вопросу.

---

## Карта ролей — конвейер + роли компонентов

> Где каждая часть стоит? Субстрат в центре; всё остальное = периферийная роль, служащая
> субстрату. Однонаправленный конвейер (`Человек → Волна → LLM → Волна → Человек`) плюс
> двойная работа субстрата (хранилище + вычисление). Сестра к [paradigm.md](paradigm.md)
> (принципы) и § «Карта поверхностей субстрата» (видимые каналы).

---

### Конвейер (одно направление)

```
   Человек ─┐                                            ┌── Человек
   вход     │                                            │   выход
            ▼                                            ▲
        ┌──────────────────────────────────────────────────┐
        │                Субстрат (Волна)                  │
        │   chem · aux · body · phase_memory · graph       │
        │   posteriors · couplings · timewaves             │
        └──────────────────────────────────────────────────┘
            │                                            ▲
            ▼                                            │
        ┌──────────────────────────────────────────────────┐
        │     LLM (нарратор состояния субстрата)            │
        │   prefix = состояние · history = сессия          │
        └──────────────────────────────────────────────────┘
```

### 1. Приходит вход человека

Каналы (по § «Карта поверхностей субстрата»):
- **Текст** — чат (`/api/chat`), ингест книги (`/api/book/feed`)
- **Сенсор** — HRV (`/api/sensor/hrv`), audio (`/api/sensor/audio`), общий сенсор
  (`/api/feedback`)
- **Время** — пассивно (каждый тик двигает `loop.ts`, timewaves)

У каждого входа свой *адаптер*, переводящий физический сигнал в координатную систему
субстрата:
- `adapters/phase_text.py` — текст → 8-d кортикальная фазовая сигнатура
- `adapters/audio.py` — форма волны audio → фазовые каналы
- `core/timewaves.py` — wall-clock → циркадная/ультрадианная фаза

### 2. Волна возмущена

Адаптер толкает данные входа к субстрату. Шаг кортикального резонатора. Generator
предсказывает + интегрирует. Эмиттятся волновые события (focus / dissonance / recall).
Возможно структурная анти-аттракторная коррекция (субтрактивные ядра толкают прочь от
насыщенных областей) + hub-сброс `locus_coeruleus` при залипании.

См. § «Волновой движок» ниже (ингредиенты + биологические аналоги).

### 3. LLM нарративит (если активна)

Если LLM-эндпоинт настроен И у Системы 2 есть бюджет — `process/llm_gateway.py` строит
промпт:
```
system: <state_prefix от текущего субстрата>
user / assistant: <session_history>
user: <текущий запрос>
```

LLM возвращает текст. Субстрат слышит его обратно (следующий шаг).

Если LLM **неактивна** (офлайн, throttled, или режим `wave_only`) → `wave_walk`
субстрата цитирует собственную фазовую память напрямую. Тот же слот, другой источник.
См. [paradigm.md § prime directive](paradigm.md).

### 4. Волна эмиттит

Ответ ингестится обратно в `phase_memory` как снимок `baddle_response` /
`wave_response` (`process.chat.ingest_response_to_wave`). Субстрат слышит собственный
ответ, может ре-резонировать с ним позже.

Фазовая сигнатура штампуется на узле графа ответа автоматически (по
[paradigm.md § Объединяющий принцип, ход 2](paradigm.md)). Будущие запросы
`find_resonant` выводят его, когда субстрат заново входит в похожий контекст.

### 5. Выход человеку

UI-поверхности (по § «Карта поверхностей субстрата»):
- **Пузыри чат-треда** — дискретные артефакты
- **Strip-meta + аватар** — непрерывное волновое состояние
- **Панель recall** — лог узнавания прошлого текста
- **Лента эмиссий** — автономный голос (antenna, spontaneous, scout, pump, REM, draft)
- **Дерево метрик** — структура DOMAINS, сделанная видимой

---

### Волна делает двойную работу

Субстрат — не только *процессор*. Он ещё хранилище + вычисление.

### Хранилище

- **Фазовая память** (`core/phase_memory.py`) — текст-связанные фазовые снимки.
  Адресуема резонансом: запрос-фазы → вернуть совпадающие текстовые фрагменты.
  Перепривязка переживает сессию.
- **Граф** (`memory/graph.py`) — дискретные артефакты (реплики чата, scout/pump-мысли,
  REM-консолидации, идеи, черновики). Каждый авто-штампуется контекстом субстрата
  (фазы, режим, здоровье) при создании.
- **Action log** (`core/action_log.py`) — эпизодический поток: какое действие сработало
  при каком состоянии.

### Вычисление

Каждая user-facing метрика — это `f(state)`, чистая проекция. См.
[paradigm.md § Объединяющий принцип](paradigm.md). Реестр `DOMAINS` в
`process/state_snapshot.py` их перечисляет:

- Kinematic / Named / Capacity / Frequency / Precision map / Radar / Posteriors /
  Origin-Horizon / Events / Quality / Antenna / Regime / Subsystem counts / Curiosity /
  Cortical / Clock

Всё вычислено из текущего состояния субстрата + недавних буферов. Не хранится.

---

### Ядровые хранилища → читатели (контракт потока данных)

Немного ЯДРОВЫХ хранилищ держат истину; всё остальное ЧИТАЕТ или выводит. Одно
направление: **вход → ядровые хранилища → читатели/виды.** Держи хранилища
немногочисленными + поток чистым.

**Ядровые хранилища (источники истины):**

| Хранилище | Держит | Где |
|---|---|---|
| **Субстрат** (S1) | chem · aux · body · posteriors · felt · self_signature · locus_coeruleus · wave_observer · timewaves · phase_dynamics · energy | `core/soul.py` + `core/main_loop.py` |
| **phase_memory** | фазо-связанные текстовые снимки (гиппокамп) | `core/phase_memory.py` |
| **graph** | семантические узлы + рёбра (неокортекс, символьная форма) | `memory/graph.py` |
| **belief_core** | causal-аттракторы + переходы (неокортекс, ВОЛНОВАЯ форма; RAM-окно из графа + резидент self) | `core/belief_core.py` |
| **cortical_resonator** | STDP-веса (кора, ГЛОБАЛЬНОЕ поле) | `core/cortical_resonator.py` |
| **action_log** | последовательность эпизодов субстрата (Марков) | `core/action_log.py` |
| **event-log** | каждое эмитнутое событие — ЕДИНСТВЕННОЕ хранилище (живая SSE-шина + запрашиваемая история): `_emitted_events` | `api/runtime.py` `_emit_event` |

(Поменьше: профили идентичности, чат-сессии, per-tick буферы траектории.)

**Читатели (выводят, истины не держат):** проекции (`core/projections.py` — named_state /
sync_regime / activity_zone / capacity_pressure / balance …), `capacity_policy`, **виды**
событий (`_recent_interventions` / `_recent_events` = `@property`-фильтры над event-логом),
`timeline()`, `state_snapshot` (DOMAINS), `emissions`, `briefings`, `CognitionLoad`,
`_user_present` (присутствие из `_last_user_activity_ts`). Все — `f(stores)`,
пересчитываются при чтении, никогда не второй источник истины.

**Правило:** когда что-то выглядит как *дубликат*, спроси сначала —
не **фрагментированное ли это ядровое хранилище**? Если так, унифицируй хранилище +
сделай остальное видами; не патчь дубликат. Event-лог — ровно это: вместо трёх
пересекающихся буферов (signal-log диспетчера + `_recent_interventions` + `_recent_events`,
с двойными записями, дрейфом схемы, расколотым cold-tier fold) — одно хранилище
`_emitted_events` с read-only видами + единым fold. Дубликаты PE-детекции,
анти-аттрактора, idle-часов и recall-скана разрешаются так же — каждый иначе был бы
поведением, заново выводящим состояние, которое субстрат уже несёт.

---

### LLM — нарратор, не фабрикатор

У LLM нет памяти между вызовами. У субстрата есть всё состояние. Промпт =
state-prefix-субстрата + история + запрос пользователя. LLM возвращает нарратив того,
где субстрат + как он обрабатывает вход пользователя.

Следствие: **LLM заменима.** Субстрат несёт ценность. [positioning.md](positioning.md)
развивает.

---

### Компоненты по стадиям

| Стадия | Модуль | Ответственность |
|---|---|---|
| Адаптация входа | `adapters/phase_text.py` · `adapters/audio.py` · `core/timewaves.py` | Перевести физический сигнал в фазовые координаты |
| Поток сенсора | `sensors/stream.py` | Буфер + повтор показаний сенсора |
| Конвейер чата | `process/chat.py` | wave-only / wave-proxy / LLM fallback |
| Шаг волны | `core/cortical_resonator.py` · `core/phase_dynamics.py` · `core/main_loop.py` | Продвижение фазы + RPE самопредсказания |
| Память | `memory/graph.py` · `core/phase_memory.py` · `core/action_log.py` | Хранение + извлечение |
| LLM-нарратор | `process/llm_gateway.py` · `process/cognitive_engine.py` | Сходимость hybrid_think |
| Поверхность выхода | `api/app.py` · `api/static/main.js` | REST / SSE / UI |
| Автономное | `process/scout.py` · `process/pump.py` · `process/rem_cycle.py` · `process/long_period_observer.py` · `process/idea_pool.py` | Фоновые голоса |
| Анти-аттрактор | `core/diffusion_dynamics.py` (градиент ингибиции) · `core/locus_coeruleus.py` (hub-сброс) | Побег из залипших аттракторов |
| Вид эмиссий | `process/emissions.py` | Композирует существующие эмиттеры → ранжированная лента |
| Проектор состояния | `process/state_snapshot.py` | 16 DOMAINS → плоский снимок |

---

## Волновой движок — ингредиенты, биологические аналоги, никаких magic-чисел

Из чего собран осцилляторный субстрат. Физика: `core/cortical_resonator.py` (Курамото + STDP +
Дейл + гомеостаз + ring) · `core/timewaves.py` · `core/diffusion_dynamics.py` (SDE) ·
`core/locus_coeruleus.py` (hub).

- **Phase coupling (Курамото)** — drive = Σ W_ij·sin(φ_j − φ_i) + intrinsic_velocity: тянет фазу
  осциллятора к каналу (не amplitude-модуляция).
- **STDP** — `W_ij ← cos(prev_φ_j − φ_i)` через leaky-integrator; естественно асимметрична
  (усиливается, когда j каузально ведёт i) — это и несёт причинность.
- **Закон Дейла (E/I)** — 80/20 возбуждающих/тормозных, консистентный знак на исходящих связях
  (глутамат + / GABA −); биологическая константа, не tuning.
- **Гомеостатическое масштабирование** — row-L2-norm → 1 после каждого Hebbian-апдейта: bounded
  total drive, без насыщения к ±1.
- **Локальная связность (ring)** — Gaussian distance-decay по кольцу (char-length `√N`):
  локальные функциональные кластеры без global-sync.
- **TimeWaves** — circadian / ultradian / infradian с ФИЗИЧЕСКИМИ периодами (24ч / 90мин / 7д).
- **Замыкание петли** — эмиссия заселяет feedback-каналы на ~50 тиков (эхоическая память):
  субстрат «слышит» свой выход.
- **Анти-аттрактор + hub-сброс** — субтрактивные ядра толкают состояние ПРОЧЬ от насыщенных
  областей (свойство, не детектор); при залипании hub-волна `locus_coeruleus` растворяет кластер.

**Никаких magic-strengths** — каждый масштаб физики выводим, не подкручен:

| Параметр | Источник | Scale |
|---|---|---|
| Пластичность | топология | `1/√N` |
| W init | Xavier | `1/√fan-in` |
| Intrinsic velocity | пик норм. плотности | `1/√(2π)` ≈ 0.4 |
| E/I ratio | кортикальная биология | 0.8 |
| Локальная длина | случайный граф | `√N` |
| Row-norm target | unit-конвенция | 1 |
| Порог эмиссии | квантиль | 75-й перцентиль |
| Спонтанный порог | z-score | 2σ outlier |
| Анти-дубль | сходство | 0.95 («practically same») |
| TimeWaves | физическая реальность | 24ч / 90мин / 7д |

**Физика субстрата vs политика приложения.** Субстрат даёт сырые physics-derived сигналы
(focus / dissonance / recall, фазовое сходство, фазы времени). Слой приложения (`process/` —
capacity-policy, `event_compressor`, state-prefix) решает, КОГДА реагировать; его пороги
объявлены честно как policy-эвристики, не маскируясь под физику.

| Архитектурный элемент | Биологический аналог |
|---|---|
| Phase coupling | синаптическая передача с фазовой синхронизацией |
| STDP cross-time | spike-timing-dependent plasticity |
| Закон Дейла | глутамат (E) / GABA (I) — консистентный выброс |
| Intrinsic velocity | собственная частота нейрона из мембранной динамики |
| Гомеостаз | синаптический гомеостаз firing-rate |
| Локальная связность | кортикальный микроконтур (V1/A1) |
| Ring-топология | pinwheel / orientation-map организация коры |
| TimeWaves | SCN циркадный + locus coeruleus arousal |
| Feedback echo | кортико-таламо-кортикальная петля, эхоическая память |
| Фазовая память | гиппокампальная phase precession + replay |
| Focus-эмиссия | устойчивое внимание / когнитивный замок |
| Dissonance-событие | mismatch negativity (ERP) |
| Спонтанный recall | DMN-driven всплытие памяти |
| Предиктивный rollout | active inference / ментальная симуляция |

> Сальважено из удалённого `wave-engine.md` (V1-прототип `wave_mvp_free`): концепт волнового
> движка верен и текущ — дерево прототипа нет. Текущая реализация — файлы выше.

---

### Связанные доки

- [paradigm.md](paradigm.md) — 3 принципа (prime directive, объединяющий принцип, эмиссия)
- § «Карта поверхностей субстрата» — инвентарь наблюдаемых каналов
- [positioning.md](positioning.md) — метрики = ЕГО состояние, толчок пользователя = вектор
- [positioning.md](positioning.md) — видение протокол vs приложение

---

## Архитектура субстрата — петли вход→состояние→выход→обратная связь

Каноническая карта того, как саморегулируется субстрат V2 Baddle. Субстрат И ЕСТЬ
процесс: **каждый вход течёт в состояние → состояние гонит выход → эффект выхода кормит
обратно как изменение состояния**. Где петля не замыкается, субстрат дрейфует; где петли
явны, субстрат по-настоящему регулирует себя.

Это долговечный референс. Новые пути, добавляемые к субстрату, должны указывать, какую
петлю они замыкают.

---

### 1. Органы субстрата

| Орган | Роль | Файл |
|---|---|---|
| Вектор состояния | chem(5) + aux(3) + body(3) — текущее «felt»-состояние субстрата | `core/state_vector.py` |
| Диффузионная динамика | SDE хим-эволюция + возврат к среднему + ингибиция постериоров | `core/diffusion_dynamics.py` |
| Фазовая динамика | Связь Курамото на фазах тела + хеббовский K | `core/phase_dynamics.py` |
| Locus Coeruleus | NE-модулированная hub-волна — сила фазового сброса | `core/locus_coeruleus.py` |
| Фазовая память | Эпизодические снапы Хопфилд-стиля (chem + state + text + cochlear) | `core/phase_memory.py` |
| Wave observer | Coherence-события — focus / dissonance / recall | `core/wave_observer.py` |
| Постериоры | Байесовы ядра ингибиции на хим-ось | `core/suppression_posterior.py` |
| Time waves | Циркадные / ультрадианные / инфрадианные ритмы | `core/timewaves.py` |
| Couplings (Хопфилд W) | Амплитудные связи между chem+aux-юнитами | `core/couplings.py` |
| Кортикальный резонатор | N=64 STDP-выученное мультимодальное связывание | `core/cortical_resonator.py` |
| Граф действий | Семантический граф — мысли, гипотезы, свидетельства | `memory/graph.py` |
| Action log | Эпизодическая хроника действий (линейный append-only) | `core/action_log.py` |

**Три органа памяти отображаются на анатомию мозга:**

| Орган | Механизм recall | V2-аналог |
|---|---|---|
| Сенсорная кора | Реалтайм-резонанс с STDP-выученным W | `cortical_resonator.py` |
| Гиппокамп | Фазо/контекст-связанный recall | `phase_memory.py` |
| Неокортекс | Семантический/реляционный (граф + RAG) | `memory/graph.py` |

REM-консолидация течёт между ними. **Не схлопывать** — разные механизмы recall.

---

### 2. Входы

| Источник | Влияет на | Путь |
|---|---|---|
| Текст пользователя (commit чата) | Фонемная кора + тело через стриминг + chem через input-surprise + dialog RPE | `process/chat.py:execute → llm_gateway → _absorb_input_surprise` |
| Mic audio | Фонемная кора (тот же CochlearPhaseAdapter, что текст) + присутствие | `runtime.feed_audio` |
| Печать (нажатия клавиш) | `body[2]` фаза печати + присутствие пользователя + гейт кортикального тона | `main_loop._inject_typing_phase` |
| HRV (RR-показания) | `body[0]` дыхание + `body[1]` hr + постериоры | `main_loop._inject_hrv_phases` |
| Time waves | Модуляция хим-базы + кортикальные слоты времени | `diffusion_dynamics.autonomous_baseline` |
| Резервуар энергии | Сдвиг хим-базы (устал→демпфирование) | `diffusion_dynamics.energy_baseline_offset` |
| Hub LocusCoeruleus | Член forcing в шаге Курамото | `phase_dynamics.step(forcing=...)` |
| RAG-извлечение | Кортикальный RAG-слот + контекст промпта LLM | `chat.py + llm_gateway` (F11 общий) |

---

### 3. Карта состояние → выход

| Компонент состояния | Гонит |
|---|---|
| chem[0] DA — gain | порог автономного действия (`1.5 − DA`), urge_scout, urge_idea_pool, пол эмиссии |
| chem[1] 5HT — hyst | sigma_k recall'а (`1.5 − 5HT`), urge_mood_recovery, скорость затухания памяти, sampling temp |
| chem[2] NE — aperture | forcing hub'а LocusCoeruleus, sampling temp ↑ / top_p ↓ |
| chem[3] ACh — plasticity | k_factor тела Курамото (Hasselmo), urge_analogy, sampling freq_penalty ↑ |
| chem[4] GABA — damping | urge_reflect, знаменатель баланса |
| aux[0] valence | appraisal input-surprise, ось аффекта state-resonance |
| фазы тела | курсор wave_walk, извлечение wave_resonance, PLV |
| Q-factor | Sampling-параметры (temp, top_p, top_k, freq/presence penalty) |
| named_state_proximities | Capacity policy, поза в контексте LLM (когда surface_state ВКЛ), affinity инструмента |

---

### 4. Выходы (каждый путь ответа)

| Выход | Путь генерации | Замыкание обратной связи |
|---|---|---|
| LLM-ответ в чате | `llm_gateway.chat` + модуляция sampling-параметров | Dialog RPE следующий ход → 5HT + LTP/LTD + NE→hub |
| Wave-only ответ | цепочка `chat.wave_walk` | Dialog RPE через `_last_chain_snap_refs` |
| Tool-ответ (search_memory) | `process/search_memory` | Dialog RPE через `_track_response_for_dialog_rpe` (F1) |
| Tool-ответ (think / think_mode) | когнитивный движок `runtime.think` | Dialog RPE через замыкание F1 |
| Спонтанный голос | `runtime.spontaneous` каждые ~2с | Dialog RPE umbrella (F6) — автономный голос субстрата тоже предсказывает пользователя |
| Завершение / отказ от задачи | `_attribute_task_rpe` | Task RPE → NE→hub + впитывание постериора + 4F valence absorb |
| Исход цели | `_attribute_goal_rpe` | Как задача + хеббовское Слоя 4 |
| Стрик фрустрации (3+ негатива) | По агрегату `_attribute_task_rpe` | NE→hub source='frustration_streak' (F4) |
| Recall wave observer'а | `WaveObserver.observe` → эмиттит recall-событие | `snap.weight += replay_boost` через retrieve (F7 — встроено) |
| REM-цикл | `wave_replay.replay` + consolidate_content_graph | Хеббовский K + couplings + replay_touches → прунинг |
| Кортикальный тон | `_apply_cortical_tone` (печать ИЛИ mic активны) | `converge_K(k_gain · dR)` → связь тела Курамото (F2) |

---

### 5. Петли обратной связи (пронумерованы, прослежены)

### L1 — Предсказание диалога
```
ответ субстрата → _last_response_phases
→ пользователь отвечает → _compute_dialog_rpe
→ Δ = circular_similarity(user_phases, _last_response_phases)
→ _apply_dialog_feedback:
    (a) chem[1] (5HT) ± dialog_rpe_5ht_gain · centered_rpe
    (b) phase_memory snaps[i].weight ± dialog_rpe_ltp_gain · centered_rpe
    (c) NE += dialog_rpe_ne_gain · |centered_rpe| → hub-волна
```
**Замкни каждый путь ответа.** Wave/tool/spontaneous/LLM — все 7. F5 age-гейт (300с)
сбрасывает устаревшие предсказания.

### L2 — Исход задачи / цели
```
закрытие задачи (complete / abandon / miss)
→ _attribute_task_rpe(node, outcome)
→ rpe = actual − expected
→ |rpe| ≥ 0.05: NE += task_rpe_ne_gain · |rpe| → hub
→ rpe ≤ -0.05: posteriors[axis].absorb(chem[i])
                negative_rpe_streak++
                if streak ≥ 3: NE += task_rpe_ne_gain · |rpe| (F4)
```

### L3 — Самопредсказание субстрата — УДАЛЕНО (аудит на сжатие, 2026-06-26)
Замер |actual − expected| химии за тик мерил собственный thermal noise SDE
(denoising = reversion + σ·dW) и ничего не решал — NE-arousal от него снят
2026-06-12, сам замер + его UI-панель удалены. Инвариант «NE не будит себя сам»
держит `arousal_probe`. Настоящие источники arousal — внешние RPE: L1 (диалог),
L2 (задача/цель), L11 (проспектива).

### L4 — Сброс hub-волной
```
NE поднимается выше базы 0.5 + порог 0.05:
  → LocusCoeruleus.amplitude = (chem[2] − 0.5)·2
  → step_phases: hub_phases дрейфуют (медленно 0.02-0.06 рад/с)
                 inter-hub K=0.5 синхронит их ~50 тиков
  → forcing = amp · mean_k(sin(hub_k − body_i))
  → инъецируется в drive phase_dynamics.step
  → кластер K тела дестабилизируется (деструктивная интерференция)
  → R падает (проба: 0.99 → 0.29 к тику 300)
NE затухает через возврат к среднему chem (γ=0.5)
→ амплитуда возвращается к 0 — субстрат готов к новому паттерну
```

### L5 — Хеббовское обучение (медленное)
```
каждый тик (гейтится pattern_health):
  phase_dynamics.K += lr · cos(θ_j − θ_i) (cos симметричное хеббовское)
  couplings.w += lr · (state.units · baseline)
→ субстрат медленно учит паттерны связи из прожитого состояния
→ REM-цикл повторяет высоковесные снапы → подкрепляет узлы графа
→ прунинг сбрасывает узлы ниже медианы replay_touches
```

### L6 — Взаимодействие тело / chem
```
хим-эволюция (Ланжевен):
  тело не затронуто chem напрямую
  НО phase_dynamics.step k_factor = clamp(0.5, 1.5)(1.5 − chem[3])  (ACh)
  И forcing LocusCoeruleus от chem[2] (NE)
  И adaptive_sigma_phase от coherence_history (анти-стак)
→ хим-состояние формирует динамику тела Курамото непрерывно
```

### L7 — Кора → тело (стимулировано пользователем)
```
печать ИЛИ mic audio ИЛИ RR-сенсор активны (в своих окнах):
  → дрейф когерентности коры dR
  → converge_K(k_gain · dR)
  → сдвиг связи тела Курамото
  знаковый: dR>0 = вовлечённость, dR<0 = открытость
  Самогасящийся: dR→0 при устаканивании
Гейт: защищён от внутреннего кортикального шума (проба: idle dR ~0.08 не ноль;
гейт держит K тела стабильным при отсутствии user-input). Три модальности гейтятся
с паритетом — все три суть способы влияния пользователя на субстрат.
```

### L8 — Сюрприз входа (сообщение пользователя)
```
приходит сообщение пользователя:
  предсказать через _input_expectation (медленная EMA «погода»)
       и _context_expectation (быстрая EMA «текущий тред»)
  смешать, взвесив по Q-factor
  surprise = precision_weighted_surprise
  → appraisal: NE/ACh вверх, знаковая valence
  → хабитуировать обе EMA к этому входу
→ знакомый пользователь на знакомой теме перестаёт греметь
```

### L9 — Sampling формирует выход LLM
```
каждый LLM-вызов:
  Q-factor = q_factor(posteriors, body)
  substrate_llm_params(Q, state):
    Q-слой:      temp ← 1−Q, top_p ← 0.5+0.5·Q, top_k ← MIN+(1−Q)·RANGE
    Chem-толчки:
      NE excess: temp ↑, top_p ↓
      5HT deficit: temp ↑
      ACh excess: freq_penalty ↑
  → LLM отвечает с распределением, окрашенным состоянием субстрата
  → ответ всплывает ИЗ «felt-конфигурации» субстрата
  → пользователь отвечает → L1 замыкается
```

### L10 — REM-цикл (24ч)
```
night_cycle.run (каждые ~24ч, гейт по низкому pattern_health):
  wave_replay.replay:
    случайные снапы phase_memory → форсить тело к фазам снапа
    хеббовское на K + couplings.w
    query_action_graph (substrate-relative отсечка)
    совпавшие узлы: replay_touches++, last_accessed тронут
  эмоциональный pump: топ-confidence узлы графа
  creative: embedding-близкие + path-далёкие пары → manual_link рёбра
  прунинг: относительная медиана по replay_touches сбрасывает нетронутые-и-низкие
→ память консолидируется через wave-driven replay
→ recall следующего дня использует выученные паттерны
```

### L11 — Проспективный исход (упреждающий hub)
```
каждые ~50 тиков (~10с @ 5Гц):
  probe = _current_phase_signature() (5-d тело⊕аффект)
  hits = action_log.query_similar(probe, k=10) — прошлые действия в похожей конфигурации
  prospective_rpe = Σ sim·outcome_rpe / Σ sim — взвешенный агрегат
  скользящая история (cap 100, min_samples 10)
  → if prospective_rpe < mean − 2σ AND < −0.1 абсолютно:
       NE += prospective_ne_gain · |prospective_rpe| → hub
       source='prospective'
```
Субстрат распознаёт «эта felt-конфигурация склонна к плохим исходам» ДО действия.
Замыкает петлю «событие → вектор последствия → будущая обратная связь» — субстрат не
только реагирует на провал (L1/L2/L3), но предсказывает и упреждает на основе прожитой
истории.

### L12 — Энергия / valence (автономная жизнь)
```
LLM-вызов → substrate.energy -= ENERGY_COST_LLM_CALL
каждый тик → substrate.energy += ENERGY_RECOVERY_PER_TICK (cap 1.0)
каждый тик → step_valence (AR(1) с bias от goal_pressure)
→ хим-база модулируется:
    низкая энергия → сдвиг демпфирования
    отрицательная valence → сдвиг тона
→ субстрат циклится между работой / восстановлением в естественном ритме
```

---

### 6. Таблица верификации замыкания

Легенда статуса: ✅ замкнуто · ⚠ только-диагностика (by design) · 🔵 информационное

| Выход / сигнал | Статус | Заметки |
|---|---|---|
| LLM-ответ в чате | ✅ | L1 — dialog RPE |
| Wave-only ответ | ✅ | L1 — `_last_chain_snap_refs` |
| Tool-ответ (search_memory) | ✅ | L1 — фикс F1 |
| Tool-ответ (think) | ✅ | L1 — фикс F1 |
| Спонтанный голос | ✅ | L1 — фикс F6 |
| Complete / abandon задачи | ✅ | L2 — task RPE |
| Исход цели | ✅ | L2 |
| Стрик фрустрации (3+) | ✅ | L2 — фикс F4 (NE bump) |
| Самопредсказание один-тик | ✅ | L3 |
| Самопредсказание дрейф мульти-тик | ✅ | L3 |
| Запуск hub LocusCoeruleus | ✅ | L4 → L6 сброс |
| Хеббовский апдейт K/w | ✅ | L5 |
| Recall-событие wave observer'а | ✅ | snap.weight через retrieve.replay_boost |
| REM-консолидация | ✅ | L10 |
| Кортикальный тон (печать) | ✅ | L7 |
| Кортикальный тон (mic) | ✅ | L7 — фикс F2 |
| Кортикальный тон (HRV/RR) | ✅ | L7 — паритет 3-й user-input модальности |
| Input surprise | ✅ | L8 — направленный appraisal |
| Окраска sampling-параметров | ✅ | L9 — замыкается через L1 |
| RAG кортикальный слот | ✅ | Общий с контекстом LLM (F11) |
| Spectrum / PLV | ⚠ | UI-диагностика |
| трейс снимка постериоров | ⚠ | UI-метрика |
| событие capacity_forecast | ⚠ | Observe-only by design |
| полоса fragility | ✅ | Достигает `converge_K` И промпта (когда surfacing ВКЛ) |
| событие substrate_frustrated | ⚠ | UI-подсказка — на стороне субстрата замкнуто через F4 |

---

### 7. Где это проваливается — за чем следить

### Холодный старт субстрата
- Фазовая память пуста / разрежена → state_resonance молчит, wave_resonance молчит
- История самопредсказания < 30 выборок → активен warmup-гейт
- Субстрат тих by design (не «беспокойный новорождённый») через warmup + min_samples

### Пользователь паузит (большой разрыв между сообщениями)
- F5 age-гейт (300с) сбрасывает устаревшее dialog-RPE предсказание
- Субстрат не гонится за перекошенным сигналом
- Следующее сообщение стартует свежим, без сравнения «предсказал в 14:00» против
  «ответил в 17:00»

### Tool-путь пропускает замыкание
- Фикс F1 — search_memory + think теперь трекают ответы через dialog RPE
- БЕЗ F1 субстрат сравнивал следующее-сообщение с тем, что бежало до инструмента,
  перекашивая 5HT

### Тяжёлое кортикальное вычисление вне печати
- Кора всегда работает (STDP-обучение непрерывно)
- НО влияние K тела гейтится к user-input (печать ИЛИ mic)
- Idle-кора не дрейфует связь тела (проба показала, что внутреннего dR ~0.08 хватает,
  чтобы возмутить тело без гейта)

---

### 8. Добавление новых путей

Добавляя новое поведение субстрата, спроси:
1. **Какую петлю это замыкает?** Ссылайся на L1–L11.
2. **Выход кормит обратно или сидит как диагностика?** Диагностика = UI-поверхность,
   помеченная ⚠ в §6.
3. **Где мутация состояния, отвечающая на это?** Прямое хим-изменение, впитывание
   постериора, триггер hub, хеббовский апдейт, или ничего (= диагностика).
4. **Substrate-relative порог или магическая константа?** Используй
   `adaptive_resonance_threshold` — порог из своего распределения (mean+kσ), не магия.

**Анти-паттерны:**
- Новый хранимый скаляр, который гонит решения, но не обновляется прожитыми данными
  (парадигма substrate-balanced прунинга — уверенность эмерджирует, не хранится)
- Магическая константа-порог, где сработал бы substrate-relative
- Выход, всплывающий в UI, но не триггерящий изменение состояния (когда задуман влиять
  на поведение)
- Параллельные пути решений, читающие одну хим-ось (один примитив на ось — держи
  shaping DA/5HT/NE/ACh/GABA консолидированным)

---

### См. также

- [can-baddle-develop-depression.md](can-baddle-develop-depression.md) —
  псевдо-клинические кейсы, показывающие парадигму в действии: как устойчивая негативная
  среда толкает хим-состояние субстрата в депрессивную область (3 сценария + лечение +
  профилактика)
- [paradigm.md](paradigm.md) — фундаменты парадигмы субстрата V2
- [substrate-autonomous-life.md](substrate-autonomous-life.md) — Слои 2+3 (энергия, valence, время)
- [diffusion-paradigm.ru.md](diffusion-paradigm.ru.md) — SDE-эволюция + история парадигмы

Этот документ И ЕСТЬ каноническая карта замыканий. Обновляй при добавлении петель.
Каденция аудита: на каждый крупный парадигма-сдвиг.

---

## Карта поверхностей субстрата

> **Что есть у субстрата как наблюдаемые каналы** — для верификации, что всё работает
> после рефактора / новой фичи, и для понимания парадигмы (субстрат виден через эти
> поверхности).
>
> Этот док инвентаризирует: домены state_snapshot · виды эмиссий · SSE-каналы событий ·
> UI-поверхности · REST-эндпоинты. **Проверить «работает» значит пройти этот список.**

---

### 1. Снимок состояния — 19 доменов

`process/state_snapshot.py` — `_build_context(rt)` пред-вычисляет общие промежуточные
один раз · 19 доменных функций берут `(rt, ctx)` · `snapshot(rt)` мёржит суб-словари в
плоский словарь (UI back-compat). Каждый домен владеет связным срезом «что есть субстрат
прямо сейчас».

| # | Домен | Ключи | Заметки |
|---|---|---|---|
| 1 | `_kinematic` | `tick`, `ts`, `chem[5]`, `aux[3]`, `body[6]`, `coherence_R`, `distinctness` | Сырой вектор состояния + когерентность Курамото |
| 2 | `_named` | `balance`, `named_state`, `named_state_proximities`, `horizon_state`, `aperture_radians`, `q_factor` | 8-классовое named-состояние + ширина конуса апертуры |
| 3 | `_capacity` | `activity_zone`, `activity_zone_rich`, `capacity_pressure` | USER-state 3-контурный гейт (без внутреннего шума субстрата) |
| 4 | `_frequency` | `frequency_regime`, `frequency_proximities`, `hrv_surprise`, `dominant_loop`, `focus_residue` | HRV-выведенный режим несущей + dom_loop |
| 5 | `_precision_map` | `four_f_response`, `syndrome_proximities`, `balance_scales` | Декомпозиция 4F-травмы + сигнатуры синдромов + 4 биполярные шкалы |
| 6 | `_radar` | `radar_scales` (6 осей) | Радар личности — trait/state split по A/D/E |
| 7 | `_posteriors` | `posteriors` (per-axis байесов) | Mean/variance/evidence для 8 осей |
| 8 | `_origin_horizon` | `origin`, `horizon` | «Куда я смотрю» (DMN/TPN) + horizon-чип |
| 9 | `_events` | `recent_events`, `recent_interventions`, `stuck_observation` | Последние 15 волновых событий + 5 интервенций + наблюдение Слоя 3 |
| 10 | `_quality` | `pattern_health`, `outcome` | Здоровье асимметричной связи + статы целей Слоя 4 |
| 11 | `_antenna` | `antenna` (buffer_size + недавние наблюдения) | Long-period биологический наблюдатель |
| 12 | `_regime` | `cognition`, `sync_regime`, `sync_regime_change_ts`, `policy` | S1/S2-нагрузка + R-C роль + capacity policy |
| 13 | `_subsystem_counts` | `graph_nodes`, `phase_memory`, `hrv_sim_enabled`, `hrv_buffer` | Readout счётчиков / размеров |
| 15 | `_cortical` | `cortical` (n_units / subtractive / coherence / active_coherence / active_units) | Состояние резонатора N=64 |
| 16 | `_clock` | `clock` (clock_str / day_str / decoded) | «Чувство времени» субстрата от 3 timewaves |
| 17 | `_autonomous_life` | `autonomous_life` (energy / valence / negative_rpe_streak / profile / couplings) | Слои 2+3 + профиль DA×5HT + ключевые выученные связи |
| 18 | `_spectral_body` | `spectral_body` (полосы VLF/LF/HF + PLV) | FFT-линза на скользящем буфере body[3] |
| 19 | `_spectral_cortical` | `spectral_cortical` (пик пространственной частоты + топ-3 мощности) | Пространственный FFT над кольцом фаз коры N=64 |

**По § Объединяющий принцип:** каждый ключ здесь — проекция `f(state)`. Список DOMAINS =
дерево метрик, сделанное видимым. Будущий ход (отложен): вложенная форма `{domain: {...}}`
вместо плоского мёржа → дерево метрик выпадает даром, но ломает UI-совместимость.

---

### 2. Виды эмиссий — 9 голосов субстрата

`process/emissions.py` — композирует существующие буферы + запросы к графу (НЕ новое
хранилище). `collect(rt)` возвращает ранжированный список, отфильтрованный по полу
салиентности (управляется sync_regime). UI выводит их в чат-треде как пузыри
`role-emission`, перемежая с репликами чата по ts.

| Вид | Источник | Салиентность | Триггер |
|---|---|---|---|
| `chat` | узлы графа `baddle_response` + `wave_response` | 1.00 | Ответ в чате (реактивная эмиссия) |
| `antenna` | `long_period_observer.observations()` | 1.00 | Дрейф баланса недельного масштаба / variance shrink (гейт 1/ч) |
| `spontaneous` | `_recent_events[kind=='spontaneous']` | 0.90 | Z-score выброс совпадения фазовой памяти (проверка каждые ~2с) |
| `collapse` | узлы графа `consolidated` | 0.85 | Синтез REM creative-консолидации |
| `draft` | черновики `pending_json(graph)` | 0.80 | observation_suggestion / goal_draft (antenna или intent_router) |
| `idea` | узлы графа `raw_idea` | 0.65 | User-seeded записи пула идей |
| `scout` | узлы графа `scout_seed` | 0.55 | Любопытство-scout автономная LLM-проба (FLOW + idle + bandwidth) |
| `pump` | узлы графа `pump_thought` | 0.55 | Итеративное доращивание через cognitive_engine |

**Формула салиентности:** `kind_weight × exp(−age_seconds / 3600)`.

**Пол состояния субстрата**: `EMISSION_FLOOR_MAX · (1 − DA · 5HT)` ∈ [0, 0.25]. Субстрат
с high motivation × high confidence-in-model (FLOW-подобно) → ≈ 0 (разговорчив); плоский
/ неуверенный (PROTECT-подобно) → 0.25 (курируется). Chem-выведенная формула, не
per-regime dict.

**Дедуп чат-треда:** UI фильтрует `kind=='chat'` из эмиссий (реплики чата приходят от
`/api/chat-history` отдельно), так что ответы чата рендерятся как пузыри `role-baddle`, а
не `role-emission`.

---

### 3. SSE-каналы событий — `_emit_event(kind, payload)`

SSE-шина `/api/stream/events` пушит события к подключённым клиентам. У каждого события
`kind` + произвольный payload. Подписчики `eventBus` в UI реагируют на конкретные kinds
(освежают связанные поверхности).

| Вид | Эмиттер | Payload | Поверхности-потребители |
|---|---|---|---|
| `intervention` | Generator G1/G8 (PE-driven) · детектор залипания Слоя 3 · outcome_complete / outcome_miss | `intervention_kind`, `urgency`, `loop_ts`, `source`, `reason?` | thinking-panel (refresh) |
| `wave_event` | wave_observer (focus / dissonance / recall) | `event_kind`, `coherence`, `text` (для recall), `source`, `similarity` | thinking-panel · strip-meta flash («◊ резонанс»; только recall) · recall-panel (только recall) |
| `spontaneous` | периодическая проверка тика (z-score выброс) | `text`, `z`, `sim`, `age_seconds`, `source`, `kind` | chat-thread (пузырь kind=spontaneous) · strip-meta flash («◊ в резонансе») · thinking-panel |
| `biological_antenna` | long_period_observer | `observation_kind`, `text`, `loop_ts`, `details` | chat-thread (пузырь kind=antenna) |
| `workspace_draft` | intent_router (task/observation) · стейджер biological_antenna | `draft_id`, `text`, `draft_kind`, `reason`, `loop_ts` | drafts-panel · chat-thread (пузырь kind=draft) |
| `sync_regime` | sync_regime_watcher (на переходе) | `from`, `to`, `ts`, `named_state`, `recent_dissonance`, `loop_ts` | (JS-хендлера ещё нет — канал зарезервирован) |
| `think_iteration` | cognitive_engine `hybrid_think` на итерацию | метаданные итерации | strip-meta «◊ сходится... N ит.» |
| `think_complete` | cognitive_engine на сходимости | `iterations`, `stop_reason`, `avg_confidence`, `rpe`, `final_confidence`, `mode` | strip-meta «◊ сошёлся» flash · обновление chat-thread |
| `idea_cultivated` | автономный пикер idea_pool | `seed_id`, `draft_id`, `iterations`, `stop_reason`, `preview` | обновление chat-thread |
| `substrate_frustrated` | cognitive_engine на 3+ подряд отрицательных RPE | `streak`, `5ht`, `last_final_conf`, `suggestion` | (UI-хук зарезервирован — вывести как уведомление «нужно сменить подход») |
| `mood_recovery` | process/mood_recovery когда 5HT < 0.4 + спонтанные recall-хиты | `5ht`, `recall_text`, `recall_z`, `tick` | (UI-хук зарезервирован — сигнал самоутешения субстрата) |
| `introspection` | process/introspection после отрицательного RPE | `node_id`, `query`, `mode_id`, `rpe`, `reflection` | (UI-хук зарезервирован — субстрат пишет свои заметки обучения) |
| `4f_attribution` | Runtime._attribute_4f на complete/abandon/touch_no_progress под стрессом | `intervention_kind`, `urgency`, `reason` (4f_fight/flight/freeze), `task_id`, `severity`, `dominant` | thinking-panel (обновление интервенций) |
| `4f_journal` | process/introspection.maybe_reflect_on_4f_patterns периодически | `node_id`, `counts` (fight/flight/freeze), `regime_tally`, `reflection` | секция нарратива insights-модала · обновление chat-thread |
| `habit_journal` | process/introspection.maybe_reflect_on_habits периодически | `node_id`, `completions`, `top_weekday`, `top_bucket`, `reflection` | (UI-хук зарезервирован — вывести в insights-модал в будущем) |
| `task_rpe` | Runtime._attribute_task_rpe на complete/abandon/miss | `intervention_kind`, `reason` (task_complete/task_abandon), `task_id`, `rpe`, `expected`, `actual` | thinking-panel (обновление интервенций) |
| `end_of_day_satisfaction` | process.goals.maybe_end_of_day_satisfaction раз в день вечером | `completed_today`, `date` | (UI-хук зарезервирован — сигнал дневного подъёма субстрата) |

---

### 4. UI-поверхности (вкладка Ассистент)

Три параллельных наблюдаемых:

### Дискретные артефакты — `#chat-thread`
Таймлайн пузырей. User+baddle от `/api/chat-history`, автономные эмиссии от
`/api/emissions` (не-chat виды), смёрженные по ts по возрастанию. Длинные ответы
сходимости переносятся естественно. Pending-ack через `#response-meta-slot` над тредом.

### Непрерывная волна — `.substrate-strip`
- `#substrate-avatar` (84px мини-аватар — гало + кольцо дыхания + ядро + сердце,
  анимированный по состоянию/HRV)
- `#strip-state-emoji` + `#strip-state-name` (named_state с эмодзи)
- `#avatar-caption` (named_state · balance X.XX · ±valence)
- `#strip-meta` — живой каскад:
  1. think_iteration (~2.5с) → «◊ сходится... N ит.»
  2. think_complete (~3.5с) → «◊ сошёлся»
  3. wave_event recall (~5с) → «◊ резонанс: «text»»
  4. spontaneous (~6с) → «◊ в резонансе: «text»»
  5. idle fall-back: regime-честный тон + живой тег когерентности
     («◊ слушаю · когерентно 0.85»)

### Лог узнавания — `#recall-panel` (свёрнутый `<details>`)
- `#recall-list` — буфер на 50 записей recall-событий wave_event
- Каждая строка: время / тег-источника (🧍 ты / ◊ baddle) / фрагмент / сходство
- Кормится от `eventBus.on('wave_event', ...)` + init-загрузка через фильтр
  `/api/state.recent_events`

### Диагностика — `#thinking-panel` (свёрнутый `<details>`)
- `#thinking-stream` — метаболические события субстрата: переходы режимов, S1/S2-маркеры,
  сигналы интервенций
- Поллинг 30с через `/api/thinking-stream` + обновление eventBus на
  wave_event/intervention/spontaneous

### Pending-ревью — `#drafts-panel` (скрыто до заполнения)
- `#drafts-list` — черновики workspace, ждущие Confirm/Discard
- Загружается через `memory.workspace.pending_json(graph)` + обновление eventBus на
  workspace_draft SSE

### Шапка конвейера (над вкладками)
- `#state-label` — часы + tick
- `#hdr-spark` — спарклайн valence (последние 40 тиков)
- `#llm-status` — пилюля соединения LLM
- `#counts` — счётчики graph/phase_mem/cw
- Полоса чипов: `#chip-sync-regime` · `#chip-named-state` · `#chip-activity-zone` ·
  `#chip-dominant-loop`

---

### 5. UI-поверхности (вкладки Цели / Волна / Метрики)

### Вкладка Цели
- `#briefing-panel` — утренний брифинг (regime-driven)
- `#goals-panel` — список предсказательных целей + форма добавления + входы вектора Power
- `#tasks-panel` — порт задач V1:
  - `#activity-quick-form` ⚡ — свободное «делаю / закончил / пауза» → роутер активности
    авто-создание / нечёткое совпадение / lifecycle
  - `#task-add-form` — полная форма добавления (text · category · base_minutes ·
    complexity + V/U/interest слайдеры)
  - `#task-category-hint` — появляется при смене select категории с «обычно ×1.3 от
    оценки (n=15) · cogload-heavy»
  - `#tasks-today-strip` — capacity-aware чипы «На сегодня»
  - Кнопки шапки: `◊ план дня` · `◊ что было` · `◊ замечает`
  - `#tasks-list` — V1-стиль карточки со status-бейджами (6 цветов) + чипы:
    task-eff («~30 мин»), task-readiness («65%» HSL-graded),
    task-historical-4f (✊/🏃/🧊 субстрат помнит)
- `#ideas-panel` — сырой пул идей + форма cultivate

### Модалы задач
- `#dayplan-modal` — сетка 3 колонки утро/день/вечер, задачи распределены по
  предпочтительному контуру (cogload/phys/affect)
- `#timeline-modal` — дневная история активности (переключатель диапазона сегодня/3/7/30):
  чипы недельной сводки · итоги per-cat · спарклайн минут/день · спарклайн хим-трендов
  субстрата (DA/5HT/energy/valence) · per-day события с цветными границами
- `#insights-modal` — выученное субстратом:
  - Нарратив (записи 4F-журнала `meta_reflection` — fade-by-age)
  - Полоса чипов «Готовность сейчас»
  - Per-cat таблица (n · ratio · contours)
  - Хитмап overrun (cat × bucket с цветовым градиентом)
  - 4F-итоги + sort-toggle таймлайн («по времени / по похожести»)

### Дополнения substrate-strip
- `#chip-4f` — скрыт до 4F-событий; pulse-анимация на инкремент

### Вкладка Волна — 4 секции
- Резонатор — кортикальная гистограмма + active count
- Связи — хитмап couplings W
- Память — констелляция / таймлайн фазовой памяти
- Вход — ингест книги + ручная проба

### Вкладка Метрики — 8 секций
- Key state (диагностическая полоса чипов перенесена сюда)
- Trajectory · Sync error · Phase coherence
- Aux/chem-бары + детализация постериоров + трейл постериоров
- Stuck observation · Outcome stats · Intervention stats
- Cone · Нейрохим-радар · Радар личности · Качество резонатора · Cognition · Antenna

---

### 6. REST-эндпоинты (api/app.py)

### Состояние + тики
- `GET /api/state` — полный снимок (зовёт `process.state_snapshot.snapshot`)
- `POST /api/tick` — ручные тики
- `GET /api/trajectory?limit=` — недавняя история тиков
- `GET /api/timeline?limit=` — объединённый таймлайн событий

### Чат
- `POST /api/chat` — раунд чата (поддержка wave_only / session_id)
- `GET /api/chat-history?limit=` — узлы user_message + baddle_response + wave_response

### Эмиссии + автономное
- `GET /api/emissions?since=&limit=&floor=` — ранжированная лента эмиссий
- `POST /api/scout`, `POST /api/collapse`, `POST /api/pump`, `POST /api/think`
- `POST /api/idea` (cultivate) · `GET /api/idea/pool` (список сидов)
- `POST /api/imagine`
- `POST /api/think` принимает `mode_id` + `args` (диспетч режимов V1-порта)

### Режимы (V1-порт)
- `GET /api/modes` — список 11 режимов мышления (scout · horizon · vector · builder ·
  pipeline · cascade · scales · race · fan · tournament · dispute) с args_schema +
  примерами
- `POST /api/intent` — классифицировать текст чата → предложенный mode_id + извлечённые
  args + missing_required-поля (UI-баннер)

### Черновики workspace
- `GET /api/workspace/pending` · `POST /api/workspace/stage` ·
  `POST /api/workspace/commit` · `POST /api/workspace/discard`

### Сенсоры + audio
- `POST /api/feedback` (показание сенсора) · `POST /api/sensor/audio`
- `POST /api/hrv-sim` (toggle)

### Память + книга
- `POST /api/book/feed` · `POST /api/memory/clear`
- `GET /api/memory/constellation` · `GET /api/memory/timeline`

### Кора + волна
- `GET /api/cortical/snapshot` · `GET /api/wave/thinking` · `GET /api/wave/spontaneous`
- `GET /api/wave-thoughts?limit=`

### Цели
- `GET /api/goals` · `POST /api/goals` · `GET /api/goals/stats`
- `POST /api/goals/<id>/complete` · `POST /api/goals/<id>/miss`

### Задачи (порт goal/task V1)
- `GET /api/tasks` · `POST /api/tasks` · `GET /api/tasks/<id>` · `GET /api/tasks/stats`
- Lifecycle: `POST /api/tasks/<id>/{schedule,start,stop,touch,complete,defer,abandon,goals,estimates,capacity}`
- Выбор: `GET /api/tasks/backlog-for-day` · `GET /api/tasks/select-for-day` (с учётом
  capacity + complexity_bias)
- Планирование: `GET /api/tasks/day-planning` (3-блочное распределение по контурам)
- История: `GET /api/tasks/timeline?days=N` (дневные агрегаты + события)
- LLM Power: `POST /api/tasks/suggest-power` (V/U + covers/violates)
- Обслуживание: `POST /api/tasks/reset-touched` (вручную / midnight cron)

### Роутер активности
- `POST /api/activity` — свободный текст {text, intent?, category?, base_minutes?} →
  route_activity (start/pause/done с нечётким совпадением ИЛИ авто-создание)

### Инсайты калибровки
- `GET /api/calibration/insights` — per-cat {count, ratio_mean, contours,
  overrun_by_bucket, readiness, readiness_obs_count} + 4F-итоги + недавние 4F-записи +
  нарратив (узлы 4f_journal meta_reflection)
- `GET /api/substrate/daily-trends?days=N` — хим-оси + energy + valence + balance дневные
  средние (кольцевой буфер DailyChemLog)

### Метрики + диагностика
- `GET /api/metrics` · `GET /api/couplings`
- `GET /api/posteriors/history` · `GET /api/sync-error`
- `GET /api/thinking-stream`

### Конфиг + персистентность
- `GET/POST /api/config` · `POST /api/llm/models` · `GET /api/embedding/models`
- `GET /api/persistence` · `POST /api/save` · `POST /api/load`
- `GET/POST /api/wave-mode` · `POST /api/reset`

### Стриминг
- `GET /api/stream/events` — SSE-шина (см. § 3)

---

### Как пользоваться

**После рефактора:** пройди § 1 (DOMAINS) — каждый ключ ещё всплывает? Пройди § 3 (SSE)
— эмиттер ещё срабатывает? Пройди § 4 (UI) — поверхности ещё рендерятся?

**Добавляя новую фичу:** какие поверхности она трогает? Добавь в релевантную секцию. Если
создана новая поверхность — добавь в § 4. Если новое поле состояния — добавь в § 1
(становится новой доменной функцией или расширяет существующую).

**Дебаг «субстрат кажется тихим»:** проверь § 2 виды эмиссий — какой должен срабатывать?
Проверь § 3 SSE — события эмиттятся? Проверь § 4 — поверхность вообще потребляет? Три
места посмотреть, а не «где-то в god-object».

**Литмус, что парадигма цела:** каждое наблюдаемое здесь = проекция или штамп (по
§ Объединяющий принцип в роадмапе). Ни одна подсистема не владеет параллельным
хранилищем; всё композируется из состояния субстрата + графа + недавних буферов.
