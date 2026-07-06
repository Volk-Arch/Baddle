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

- [ ] **Выученный глаз — ОСТАТОК = ОБУЧЕНИЕ (перцептивные органы СДЕЛАНЫ 2026-07-06, git; см. [[project_common_fate_geometry_20260706]])** —
  построено (Igor «человек как резонатор»): figure-ground сегментация (пол=ОДНА поверхность, объект=выступ; `cef88d0`) ·
  emergent-части (не фикс-k; `ecba97e`) · **контур/форма V4** (radial-FD «форма=резонансные моды», узнавание по СИЛУЭТУ; `cc9747d`) ·
  внутренний глаз top-down (реконструкция из УДЕРЖАННОЙ модели, ДОСТРАИВАЕТ окклюзию; `a2703f1`). Категория БЕРЁТСЯ формой
  (shape acc 1.0 поза-инвариант · сим-силуэт 0.67) — старый probe-NEG на ФИКСИРОВАННОМ Gabor снят выученной ФОРМОЙ, не сырыми краями.
  **Остаток — не восприятие, а «учитель отмирает»:**
  1. **online teacher-decay** — доля обращений к учителю (DINO/naming) ПАДАЕТ по мере созревания (кривая «вес к S1»);
     сейчас shape-узнавание учится по naming, но метрики отмирания нет. Дизайн: [learned-vision.md](learned-vision.md).
  2. **семантический слой ПОЛЯ на реальном входе** — learned-vision зарабатывает road/red/ped из Gabor⊕chroma (сим-semantic
     учитель отмирает; safety-override сплошной — тот же ключ). ⊙ Расщепление (probe [[project_learned_eye_probe_20260706]]):
     road-сцена = DENSE поле-семантика (не foveal кора; retina учит road/verge learned 0.79, hazards разрежены) — ОТДЕЛЬНО
     от foveal object-shape (СДЕЛАН). РИСК богатства входа остаётся на тонкой категории (cat/dog); road/verge — несёт.
  3. Устойчивое shape-различение многих типов — сим недогружает (туннель редко фовеирует обочину, n мал); нужен богаче/варьированнее вход.

- [-] **Радио / live-источник** — `process/radio.py` готов (поток в `feed_audio`, `radio_probe` ✓); отложено: live
  WAV/URL + самообучение из звуковых причинных последовательностей. Дёшево, волновая алгебра закрыта.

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

- [ ] **⊙⊙ Здоровье узнавания — ХВОСТ** — ОБА корня закрыты (git): (1) write-стоимость recall =
  СЕЛЕКТИВНОЕ КОДИРОВАНИЕ (drive пишется в action_log только на новизну; `6365835`) · (2) **раздувание
  трекера** = ВЫСЕЛЕНИЕ застоявшихся (`99fa30d`): трекер НИКОГО не выселял (`_protos` рос безгранично,
  `_resonance` пере-сажал ВСЕХ каждый парво-тик O(n) → соак objs 5→125, парво 5.5→2.4Гц; ключ давности
  был мёртв — `len(_frames)` капнут на 8). Монотонный счётчик + забыть не-виденное >40 тиков. Соак 329с/
  13 кругов: **n_obj плоско=1, парво 4-5.6Гц**. Остаток:
  (а) **marshalling** — `query_similar` строит 8000×6 из py-list КАЖДЫЙ запрос (~47%) → sig-буфер в бакете;
  (б) **консолидация на покое** (уплотнить разброс команд точки в репрезентанта — трекер/моторная сторона;
  NREM-сон `63b2b9c` уплотняет ПАМЯТЬ-узлы, это отдельный орган). ⊙ Сдвиговая дрожь — НЕ триггер.
  ✅ (в) **disparity-сегментация рвала трекинг = ЗАКРЫТО figure-ground** (`cef88d0`): ~8 масок были ПОЛОСЫ ЗЕМЛИ
  от квантования глубины, не близнецы; segment-выступы → EYES 150с раw_masks плоско ~1, n_obj плоско 1 (было 38→136).

- [ ] **⊙⊙ РАЗВЯЗКА КАДЕНЦИЙ — ХВОСТ (принцип Igor: FPS зрителя ≠ частота решений; ОБА чанка сделаны
  2026-07-05: A = мир free-run в своём процессе `drive_host`, B = магно/парво как ДВА потока — руль
  16.7Гц с гэпом ≤72ms СКВОЗЬ 115-200ms парво-тики, мир 27-30fps, lockstep остался пробам)**
  - **Длинный free-run прогон** (30-60 мин, прогретый снапшот): деградации нет? системные хички
    (весь хост проседает разом) остаются редкими и восстанавливаются? круги в семье lockstep-прогонов.
  - ✅ **eyes: рост населения (objs 38→136) ЗАКРЫТ figure-ground** (`cef88d0`, 2026-07-06): диспаратность НЕ рвала
    трекинг — сегментация квантовала пол в полосы; segment-выступы → EYES 150с n_obj плоско 1. Развязка держит.

  **CARLA — МОСТ ЕСТЬ (2026-07-05: `process/carla_host` = тот же shm-контракт от UE4 0.9.16 на
  .venv-carla/py3.12; `{"engine":"carla"}` — сэмплер/парво/волны/вьюер работают над Town10 БЕЗ
  изменений; поле ожило после «пол = что приближается»; VRAM Low ≈ 6.6GB — рядом с LM+torch в 16GB
  влезает; 30fps sync с 3 камерами). ОСТАТОК калибровки тела под город:**
  - латеральная линейка hw-профиля под полосы CARLA (сейчас грубая (0.012, 0.36) — дорога может
    читаться уже/шире истинной; выученный дорожный слой возьмёт это на себя позже);
  - спавн на нормальной улице (spawn-точки 0/5/20 Town10 попадали в пешеходные зоны/дворики —
    выбрать waypoint на проезжей части через map API);
  - парво в городе 2-5Гц (кадры жирнее: сегментация/маски дороже — профилировать толстый тик);
  - reverse как честная степень свободы субстрата (сейчас «отжаться от упора» = рефлекс адаптера);
  - стоп-линия красного как учитель (traffic light state + stop line из map API);
  - curriculum городами. Наш numpy-мир ОСТАЁТСЯ probe-fixture (детерминизм, сеяные A/B, бенчи за ms).
  NB: `.claude/launch.json` запинен на `.venv/Scripts/python.exe` (winget-питон 3.12 перехватывал
  `python` в PATH); файл в .gitignore — правка локальная.

- [ ] **Память МАРШРУТА красит туман (allocentric)** — короткая форма СДЕЛАНА (перманентность медиума ~2.5с, эго-варп);
  полная «я тут ездил — за поворотом дорога» требует аллоцентрической карты трека с loop closure (SpatialMap — фазы
  СЦЕНЫ, на масштабе круга заворачиваются). Кандидат-носитель: place-attractors belief_core (эпизод узла трека) ×
  grid-фазы; probe-first: узнаёт ли субстрат «то же место» на втором круге БЕЗ координат (узнавание вида + followed_by).
