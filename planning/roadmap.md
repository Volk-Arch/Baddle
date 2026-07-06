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

- [ ] **Выученный глаз — ОСТАТОК: богаче/варьированнее ВХОД** — перцептивные органы И «учитель отмирает» ПОСТРОЕНЫ
  (git 2026-07-06 · [[project_common_fate_geometry_20260706]] · [[project_learned_eye_probe_20260706]]). Открыто:
  СИМ недогружает форму + hazard-семантику — туннель редко фовеирует обочину (shape-n мал), red/ped спатиально
  спарс (зреют медленно). Устойчивое различение МНОГИХ типов + семантика опасностей требует богаче/варьированнее
  вход: реальные силуэты, или варьированнее сим-формы, или живая камера (стерео ниже). Дизайн: [learned-vision.md](learned-vision.md).

- [ ] **Зрение — открытые ГРАНИ** (ревью др.ИИ 2026-07-06; концепт в `docs/vision-channel.md`):
  1. ✅ **форма ⊕ цвет** СДЕЛАНО (`de39606`, chroma в узнавание). ОСТАТОК = **текстура** — surface property (skin/gloss),
     но сим рендерит плоско: честно проверить требует богаче вход (реальные силуэты/видео), не флэт-сим. Ждёт вход.
  2. ✅ **Композициональность (part→whole) СДЕЛАНО** (`b30cc5a`+`fc34087`): идентичность = форма ⊕ цвет ⊕ СТРУКТУРА.
     Части→belief_core аттракторы, отношения→W_asym по ГРАВИТАЦИИ (порядок для asym), объект-сигнатура = FHRR
     bind(часть⊛роль)+superpose (≠ сумма). Зеркало различимо, где форма+цвет слепы. Учитель отмирает как форма.
  3. **Частотные режимы слоёв** — «резонанс» остаётся метафорой без привязки слоёв к осцилляторам: gamma-binding /
     beta-topdown / theta-саккада. Есть магно/парво/SDE-сплит, нет принципиального маппинга. См. [[project_frequency_architecture_20260705]].
  4. **Failure modes:** стекло/зеркала (глубина видит сквозь/отражает → figure-ground ломается) · сильная/стойкая
     окклюзия (внутренний глаз достраивает из УДЕРЖАННОЙ модели — если объект не видели целым, достроить нечем).
  5. ⊙ **DoG — НЕ отдельная фича** (разобрано 2026-07-06): center-surround = «выделенность в окрестности» = то же
     СЕМЕЙСТВО, что star/clustering реляционной топологии, на пиксельном масштабе. Рекурсия центр-периферии уже вшита
     (`hierarchy` role_class per level). Либо низший уровень той же топологии, либо избыточен (Gabor+топология несут). НЕ строить.
  ⊙ Уже честно (ревью подтвердил): периферия = target-selection (`priority_map` по всему кадру) · ego vs object (egomotion-comp) ·
  expected/unexpected uncertainty РАЗДЕЛЕНЫ (NE/ACh/DA, Yu-Dayan). Открытый под-вопрос: не тонет ли медленное PE в быстром looming (общий NE).

- [-] **Радио / live-источник** — `process/radio.py` готов (поток в `feed_audio`, `radio_probe` ✓); отложено: live
  WAV/URL + самообучение из звуковых причинных последовательностей. Дёшево, волновая алгебра закрыта.

- [ ] **Стерео на ФИЗ. камерах — живое железо** (вся цепь `_disparity`→поле доказана на сим-«2 глазах» — референс перед
  железом; nearness/гейты substrate-relative под любую камеру). Камера = единое SIDE-BY-SIDE устройство: ЯВНО ставить
  широкий режим (`cap.set(WIDTH,1280)`, дефолт 640×480 — моно!) и сплитить L|R. Остаток: (1) РЕКТИФИКАЦИЯ+КАЛИБРОВКА
  (шахматка `cv2.stereoRectify`, или камера отдаёт ректиф. поток сама) + max_disp под реальный масштаб; (2) depth/поле на
  чистой паре живой сцены; (3) Python-захват прямо в feed_video_frame (как DriveWorld, не через браузер). Скрипт:
  scratchpad/probe_cam_modes.py (сессия eebcb6af).

- [ ] **ПОЛЕ В ОБЪЁМЕ — остаток: (б) воксельное поле manipulation-масштаба** — (x,y,z) от стерео-глубины, эйконал 3D,
  цель = точка досягания («рука между колонкой и монитором — щель есть»); ЖДЁТ ректифицированной стерео-камеры; первая
  сцена = стол Igor. (Срез (а) для вождения — медиум поля теперь BEV-решётка: docs/affordance-field.md.)

- [ ] **Здоровье узнавания — ХВОСТ** (корни закрыты git: селект.кодирование `6365835` · выселение `99fa30d` → n_obj=1;
  disparity-over-seg — figure-ground `cef88d0`; marshalling — sig-кэш `b6db1ac`). Остаток: **консолидация на покое**
  (уплотнить разброс команд точки трекера в репрезентанта; NREM `63b2b9c` уплотняет ПАМЯТЬ-узлы — отдельный орган).

- [ ] **Развязка каденций — ХВОСТ** (оба чанка сделаны git 2026-07-05: мир free-run в своём процессе · магно/парво
  два потока): **длинный free-run прогон** (30-60 мин, прогретый снапшот) — деградации нет? системные хички редки и
  восстанавливаются? (пересекается с прогревом показ-пакета).

- [ ] **CARLA — калибровка тела под город** (мост ЕСТЬ git 2026-07-05: `process/carla_host`, тот же shm-контракт,
  Town10 работает без изменений). Остаток: латеральная линейка hw-профиля под полосы (выученный дорожный слой
  возьмёт позже) · спавн на проезжей части (waypoint через map API) · парво в городе 2-5Гц (профилировать толстый
  тик) · **reverse rear-камера** (манёвр ПОСТРОЕН+через ring: `field.block=geometry`→взгляд назад→цель→сдал; CARLA
  слушает `C_REVERSE` bit, движение есть, timer демотнут в fallback — остаток ТОЛЬКО реальная rear-камера над shm,
  чтобы backing был ВИДИМ) · стоп-линия красного как учитель · curriculum городами. numpy-мир ОСТАЁТСЯ probe-fixture.

- [ ] **Пространство: read-back + память МАРШРУТА (allocentric)** — (1) мелочь: `SpatialMap.relation` декодирует
  «что где» (ближе/дальше/лево/право по z-grid) но 0 UI-callers — дочитать в UI/chat. (2) короткая форма памяти
  маршрута СДЕЛАНА (перманентность медиума ~2.5с, эго-варп); полная «я тут ездил — за поворотом дорога» требует
  аллоцентрической карты трека с loop closure (SpatialMap — фазы СЦЕНЫ, на масштабе круга заворачиваются).
  Кандидат-носитель: place-attractors belief_core (эпизод узла трека) × grid-фазы; probe-first: узнаёт ли субстрат
  «то же место» на втором круге БЕЗ координат (узнавание вида + followed_by).
