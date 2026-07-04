# Roadmap

> ## ⊙ THE LITMUS
> **Substrate должна BE a process, не HAVE algorithms.**
> **Если делаем что-то эмерджентным — кода должно становиться меньше.**
> Litmus = emergent-vs-explicit. A change passes when (а) replaces explicit
> algorithm / magic-constant с substrate's own dynamics, AND (б) net LoC не
> grows unless the replaced concept was missing entirely. Otherwise = feature
> creep wearing эмерджентного. Each direction must specify what it REMOVES.
>
> Substrate concepts + paradigm: [../docs/](../docs/) — **how-baddle-works.md** (RU explainer) + **baddle-position-paper.md** (EN, with falsifiable claims). Все прочие docs свёрнуты в эти два; код-маппинги намеренно НЕ держим в docs (устаревают — читай код).

## Foundational frame (don't re-derive)

Substrate's three memory organs map к brain anatomy. **Different recall
mechanisms = different organs**, не overlapping schemas. Keep separate.

| Organ | Recall mechanism | V2 analog |
|---|---|---|
| Sensory/motor cortex | Realtime resonance через STDP-learned W | `core/cortical_resonator.py` |
| Hippocampus | Phase/context-bound («когда мне было так — всплывает») | `core/phase_memory.py` |
| Neocortex | Semantic/relational (cosine + graph traversal) | `memory/graph.py` |

## Architecture direction

The whole thing should resolve to ~**3–4 interacting systems**, not dozens of
modules. The shape:

| System | Role |
|---|---|
| **S1 — wave/chem substrate** | the continuous emergent PROCESS (Kuramoto body + neurochem SDE + felt-sense + self-signature + posteriors + locus_coeruleus + wave_observer). Behaviours EMERGE from its state — they are FACETS of one system, not separate engines. |
| **Memory (3 organs)** | phase_memory (hippocampus) · graph (neocortex) · cortical_resonator (cortex). |
| **S2 — LLM** | deliberate reasoning. Its tools + deep-think pipeline (`cognitive_engine`, modes, tool routing / intent selection) are **DELIBERATELY rich + explicit — the cool reasoning lives here. Do NOT "emergent-ify" S2's tooling / routing / depth; that is intentional.** |
| **Bridge** | input → S1 → (S1-confidence gates) → S2 → S2 result ingested back into S1. **Sequential.** The WEIGHT shifts toward S1 as the substrate matures (it answers from its own recall more — substrate-relative confidence, not keywords). |


## Tactical candidates
Pick by appetite. `[ ]` open · `[-]` deferred. (Сделанное живёт в git + хэндоффах, не здесь.)

- [ ] **ПОКАЗ-ПАКЕТ (Igor готовит большой показ; кода ~0)** — (1) прогрев школой: `lights=[]` чистая трасса →
  таймерные светофоры → город (curriculum доказан: шпилька 41→4); (2) СНАПШОТ прогретого субстрата (`action_log`
  персистится в бандле; показ грузит `auto_load=True`); (3) репетиция на фиксированном сиде, realtime + зритель
  (POV-волны + BEV-инсет); (4) нарратив = ДУГА обучения: холодный старт рядом с прогретым — доказательство
  системы сильнее безупречного круга. Драматургия мира (плотность светофоров/встречки) — ручки под показ.

- [ ] **Перевод → English** — термины/промпты/интерфейс на профессиональный EN; lang-детект реплики (сейчас
  `lang="ru"` хардкод в `process/chat.py`), EN-просодия/фонология синтезатора, EN self-corpus. (gateway/identity
  и голос уже двуязычны — EN-фонемы как RU-приближения, `20f25dc`.)

- [ ] **Выученный слух — слова на слух (STT-учитель отмирает)** — голос↔голос замкнут (Piper + `listen_reply`),
  Vosk транскрибирует; следующий слой: кортекс (STDP) связывает акустику↔смысл → узнавание слов ЭМЕРДЖИРУЕТ, STT
  отвыкается (тот же «вес к S1», что у LLM-учителя семантики). Дизайн: [learned-hearing.md](learned-hearing.md).

- [ ] **Выученный глаз — категория ВОЛНОЙ (учитель отмирает)** — кора УЧИТСЯ различать категорию online на видеопотоке
  (STDP связывает вид↔категорию, учитель→отмирает, вес к S1), как выученный слух с Vosk. Сетчатка (Gabor/chroma) есть,
  а ВЫУЧЕННОЙ коры (V1→IT) нет — оттого probe-NEG категории на ФИКСИРОВАННОМ Gabor (мозг кору УЧИТ, не замораживает; V1→IT =
  sparse-coding/STDP, не ручной банк). Дизайн: [learned-vision.md](learned-vision.md). Probe-first ядро: STDP-binding
  вид↔категория → узнавание на повторе БЕЗ учителя (нужен поток-датасет; на 3 кадрах не выучит). РИСК: если Gabor-вход
  фундаментально беден — сперва богаче сенсор. Большой домен (≥ моторной коры). DINO пока opt-in toggle (`use_ventral`).
  **ПЕРВАЯ КОНКРЕТНАЯ ЦЕЛЬ = дорожная сцена для ДЕМО** («это дорога / светофор + цвет / встречка / обочина»): toy-сим = бесконечный
  РАЗМЕЧЕННЫЙ поток (sim ЗНАЕТ где что → метка-учитель отмирает; DriveWorld расширяется semantic-каналом render'а), субстрат учит
  вид↔«дорога» на POV-потоке. Демо-нарратив «вижу дорогу, впереди красный светофор, встречная слева» = ПОНИМАНИЕ, не только реакция;
  это и есть контент **POV-демо** (выше) сверх looming/трекинга. **Сюда же safety-override** (сплошная = выученная опасность, тот же
  `crash_kinds`-toll что красный — выучивается ЭТИМ ключом) **и семантический слой ПОЛЯ на реальном входе** (в симе слой-учитель
  уже красится миром — асфальт/красный/пешеход; learned-vision зарабатывает тот же слой на живой камере, учитель отмирает).
  Опасности уже выучены через урон, но КАТЕГОРИИ сцены — нет; нужен этот глаз.

- [-] **Радио / live-источник** — `process/radio.py` готов (поток в `feed_audio`, `radio_probe` ✓); отложено: live
  WAV/URL + самообучение из звуковых причинных последовательностей. Дёшево, волновая алгебра закрыта.

- [ ] **POV-демо** (давний эталон) — друг + здания + велосипедист из-за угла: looming-startle + PE→фокус + grid-позиция +
  узнавание + трекинг. Механика готова; СИМУЛЯТОР даёт синтетический POV-поток (2026-07-01). Остаток: реальное POV-видео.

- [ ] **Стерео на ФИЗ. камерах — живое железо** (вся цепь `_disparity`→поле доказана на сим-«2 глазах» — референс перед
  железом; nearness/гейты substrate-relative под любую камеру). Камера = единое SIDE-BY-SIDE устройство: ЯВНО ставить
  широкий режим (`cap.set(WIDTH,1280)`, дефолт 640×480 — моно!) и сплитить L|R. Остаток: (1) РЕКТИФИКАЦИЯ+КАЛИБРОВКА
  (шахматка `cv2.stereoRectify`, или камера отдаёт ректиф. поток сама) + max_disp под реальный масштаб; (2) depth/поле на
  чистой паре живой сцены; (3) Python-захват прямо в feed_video_frame (как DriveWorld, не через браузер). Скрипт:
  scratchpad/probe_cam_modes.py (сессия eebcb6af).

- [ ] **Моторная кора — ОСТАТОК**:
  1. **Длинные прожитые прогоны + curriculum-протокол** — кода ~0: прогнать долго, оформить ступени школ, смотреть
     минус-газ прямо на входе в поворот, затухание повторных граблей и долю тиков с активным shed (политика должна
     тормозить раньше рефлекса поля).
  2. **`SpatialMap.relation`** (пространственное «что где») — ждёт стерео-камеру на живом железе.

- [ ] **ПОЛЕ В ОБЪЁМЕ — остаток: (б) воксельное поле manipulation-масштаба** — (x,y,z) от стерео-глубины, эйконал 3D,
  цель = точка досягания («рука между колонкой и монитором — щель есть»); ЖДЁТ ректифицированной стерео-камеры; первая
  сцена = стол Igor. (Срез (а) для вождения — медиум поля теперь BEV-решётка: docs/affordance-field.md.)

- [ ] **Здоровье узнавания под нестабильным восприятием** — вскрыто пробой 2026-07-05: если меняется
  СТАТИСТИКА ТЕКСТУРЫ перцепта (репро: чередование render_scale 1/2 = алиасинг↔сглаживание по тикам),
  узнавание перестаёт матчиться → каждый толстый тик рождает новый объект → beliefs без предела →
  settle-матрица квадратично душит петлю. ⊙ **СДВИГОВАЯ дрожь камеры — НЕ триггер** (лесенка ±3/6/10px:
  объекты 1-3, стоимость ровная — фовеа+Gabor+pursuit уже поглощают; VOR не нужен, Igor прав «схема
  препятствий не меняется»). Реальный риск железа = смена оптики/экспозиции/фокуса. Кандидат: substrate-
  relative гейт рождения (аномальная ЧАСТОТА новых объектов = «не верь глазам») и/или слияние близнецов на покое.

- [ ] **⊙⊙ РАЗВЯЗКА КАДЕНЦИЙ: FPS зрителя ≠ частота решений (Igor 2026-07-05, ПРИНЦИП)** — «частота
  принятия решений человека небольшая (~100мс); в симуляторе надо отдавать нормальный FPS, а мы его
  ужимаем под петлю». Замер на 5060 Ti подтверждает: инлайн-петля (рендер 25ms/тик = 75% бюджета на
  30Гц + толстый 96ms = 48%) — потолок ~16Гц ДЛЯ ВСЕГО сразу; развязка снимает сам конфликт.

  **Чанк A — «мир свободного хода» (process split, free-run):** мир в отдельном процессе: физика
  субстепами непрерывно, РЕНДЕР 30fps в shared-memory кольцо (frame_hi зрителю + retina/depth/semantic
  субстрату), исполняет ПОСЛЕДНЮЮ моторную команду (zero-order hold — как человек держит руль между
  решениями). Субстрат сэмплирует последний кадр СВОИМ темпом: thin-решение ~60-100мс, thick ~200мс.
  Зритель = 30fps всегда, независимо от петли. Честность в подарок: кадры никого не ждут (реальная
  камера), моторная латентность настоящая. LOCKSTEP-режим ОСТАЁТСЯ для проб/fast-forward (детерминизм
  сеяных A/B — не потерять!). Пробы: сеяный lockstep-паритет с сегодняшними прогонами · live-смоук
  (зритель 30fps замером + решения 10-16Гц + круги в семье). Риски: Windows spawn, ring-синхронизация.
  Бюджет после: субстрат 10Гц thin + 5Гц thick ≈ 52% ядра — мир-процессу остаётся свободно.

  **Чанк B — параллельный толстый (магно/парво как ДВА потока):** тонкий (руль, 4.4ms) никогда не
  ждёт толстого (распознавание, 96ms) — thick на воркере, held-состояние двойной буферизацией,
  атомарный своп. ⚠ Известная мина: `_select_gaze` сегодня пишут ОБА пути — развести (thin пишет,
  thick потребляет снапшот взгляда). Пробы: gaze-паритет, здоровье узнавания (hatch-rate из «здоровья
  узнавания» выше), круги. Биологически это правильная форма: быстрый/медленный зрительные пути
  параллельны и в мозге.

  **Дальше — CARLA** (готовый GPU-движок в своём процессе, тот же контракт): depth camera=наш GT-канал
  (linear-в-метрах), semantic camera=слой-учитель, collision+lane invasion=crash_kinds, sync-mode+
  apply_control=петля; адаптер CarlaWorld ~150 строк, DriveRun/зритель без изменений. Порядок:
  perf-probe железа (VRAM Unreal рядом с torch+LM) → CarlaWorld → curriculum городами. Наш numpy-мир
  ОСТАЁТСЯ probe-fixture (детерминизм, сеяные A/B, бенчи за ms). Godot/Unity-мосты пропускаем.

- [ ] **Память МАРШРУТА красит туман (allocentric)** — короткая форма СДЕЛАНА (перманентность медиума ~2.5с, эго-варп);
  полная «я тут ездил — за поворотом дорога» требует аллоцентрической карты трека с loop closure (SpatialMap — фазы
  СЦЕНЫ, на масштабе круга заворачиваются). Кандидат-носитель: place-attractors belief_core (эпизод узла трека) ×
  grid-фазы; probe-first: узнаёт ли субстрат «то же место» на втором круге БЕЗ координат (узнавание вида + followed_by).
