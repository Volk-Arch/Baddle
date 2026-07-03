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
  `crash_kinds`-toll что красный — выучивается ЭТИМ ключом). Опасности уже выучены через урон, но КАТЕГОРИИ сцены — нет; нужен этот глаз.

- [-] **Радио / live-источник** — `process/radio.py` готов (поток в `feed_audio`, `radio_probe` ✓); отложено: live
  WAV/URL + самообучение из звуковых причинных последовательностей. Дёшево, волновая алгебра закрыта.

- [ ] **POV-демо** (давний эталон) — друг + здания + велосипедист из-за угла: looming-startle + PE→фокус + grid-позиция +
  узнавание + трекинг. Механика готова; СИМУЛЯТОР даёт синтетический POV-поток (2026-07-01). Остаток: реальное POV-видео.

- [ ] **Стерео на ФИЗ. камерах — ПРОВЕРИТЬ на живом железе** — потребители глубины ДОКАЗАНЫ на ground-truth канале сима
  (`_depth_map`→nearness→NE + path-block примитив уклонения + z-grid), а ЦЕПЬ `_disparity` (block-matching) доказана на
  сим-режиме «👀 2 глаза» (текстурный рендер: препятствие excess 10-13 vs 0.9 без — референс-пайплайн перед железом);
  nearness порог **substrate-relative** (self-калибр под ЛЮБУЮ камеру, не magic disparity — audit M5). **PYTHON-ЗАХВАТ
  РАБОТАЕТ (2026-07-02):** `cv2`
  (opencv-python-headless поставлен). Камера = **единое SIDE-BY-SIDE устройство** (Igor отключил лишнюю вебку → стерео осталось cam0):
  дефолт 640×480 (моно-аспект!), но принимает широкие режимы 1280×480 / 2560×720 / 3840×1080 = оба глаза L|R в одном кадре — **надо ЯВНО
  ставить широкое разрешение** `cap.set(WIDTH,1280)` и сплитить пополам. Субстратный `_disparity` отработал → карта 144×256, но всё ещё
  ЗАШУМЛЕНА (заводская плата выровнена лучше двух вебок, но сырые L|R не ректифицированы + низкая текстура сцены + max_disp=24 не под реальный
  масштаб). Остаток: (1) **РЕКТИФИКАЦИЯ+КАЛИБРОВКА** (шахматка `cv2.stereoRectify`; или проверить, даёт ли камера ректиф. поток сама) +
  тюнинг max_disp под реальную диспаратность; (2) depth/nearness на чистой паре; (3) сегментация-по-глубине на живой сцене; (4) прокинуть
  Python-захват (широкий режим→split) прямо в feed_video_frame (как DriveWorld, не через браузер). Скрипт: scratchpad/probe_cam_modes.py.

- [ ] **Моторная кора — ОСТАТОК** (ядро ВОДИТ и УЧИТСЯ: trace + speed-goal + градиент + curriculum → шпилька 0 ударов, круг
  ~30с; субстрат САМ хочет кататься; вся дуга в memory drive-chain audit). Осталось:
  1. **Длинные прожитые прогоны + curriculum-протокол** — кода ~0: прогнать долго, оформить ступени школ, смотреть минус-газ
     ПРЯМО на входе в поворот и затухание повторных граблей.
  2. **forward-rollout = выученная forward-модель** — офлайн «проиграть непробованное» (оживить `imagine`); контрфактуальный
     градиент-за-пробованное — интерим, уже в git.
  3. **`SpatialMap.relation`** (пространственное «что где») — ждёт стерео-камеру на живом железе.
  4. **verify:** всплывает ли КОНКРЕТНЫЙ инцидент поездки в чате/спонтанной реплике (параллелизм drive+chat УЖЕ подтверждён —
     GIL пускает чат во время вождения, тревога вождения красит реплику; осталась точечная проверка recall инцидента).
  5. **рефинанс уклонения опытом** — врождённое уклонение теперь = ПОЛЕ АФФОРДАНСОВ (`process/affordance_field.py`,
     2026-07-03: эйконал по среде из глубины; тормоз = собственная гонка поля v_open/shed, уход = side, стоп = среда
     не течёт; коридор/severity/floor-формулы УДАЛЕНЫ; A/B: cross 25% паритет, ped 0%, живые волны на POV). pressure —
     6-е измерение пробы политики: прожитые прогоны должны показать, что политика тормозит ЗАРАНЕЕ (метрика: доля
     тиков с активным shed ↓). Детали и ночные уроки (масса-консервация тумана, двухпроходная земля, побег по
     траектории поля) — memory drive-chain.
  6. ⊙ **ВЫУЧЕННЫЙ ДОРОЖНЫЙ СЛОЙ импеданса (ПРОМОУТ — главный рычаг темпа)** — поле не знает ДОРОГИ: газон течёт как
     асфальт → свежий субстрат клинчится у зданий на обочинах (A/B: круги 6→4, offroad 120). Слои импеданса складываются
     по построению: нужен ВЫУЧЕННЫЙ слой (offroad-toll уже приходит через crash_kinds — он должен КРАСИТЬ стоимость в
     поле по виду поверхности; сюда же «сплошная» и «полоса только направо», Igor 2026-07-03). Ключ поверхности — из
     learned-vision, НЕ хардкод цвета.
  7. **пейс-орган**: zoom-сенс (`_global_scale`) читает сжатие 0.96-0.995 при движении вперёд — uniform-scale не ложится
     на перспективный поток земли (pace-reward полу-мёртв, анизотропия поля приколота). Кандидат: пейс из ВЕРТИКАЛЬНОГО
     потока нижнего поля (честная проприоцепция наземной машины). Probe-first.
