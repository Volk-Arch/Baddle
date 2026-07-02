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

- [ ] **Стерео на ФИЗ. камерах — ПРОВЕРИТЬ на живом железе** — путь РАБОТАЕТ в симуляторе (`_disparity`→`_depth_map`→сегментация по
  глубине + nearness→NE «близко впереди»→forward-probe + z-grid); nearness порог **substrate-relative** (self-калибр под ЛЮБУЮ камеру,
  не magic disparity — audit M5); opt-in по 2-му кадру, mono не тронут. **PYTHON-ЗАХВАТ РАБОТАЕТ (2026-07-02):** `cv2`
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
  5. ⊙⊙ **УКЛОНЕНИЕ = ПРЕ-КАТЕГОРИАЛЬНЫЙ примитив** (Igor, вечер: избегать ЛЮБОЕ препятствие без узнавания; предиктивно —
     что пересечёт траекторию → уйти в бок ИЛИ тормоз в 0). **Probe-first вскрыл блокер: СТЕРЕО СИМА = ШУМ** (плоская сцена,
     block-matching нечего матчить; препятствие в полосе 2.38 vs без 2.39 — идентично; looming радиальный мимо бокового
     кроссера; маски зашумлены разметкой). Арка: (а) сим даёт стерео-ЗАЦЕПКИ — ТЕКСТУРА поверхностей ИЛИ ground-truth
     depth-канал (легит для песочницы); (б) примитив ПЕРЕСЕЧЕНИЯ траектории (flow-разрыв в полосе, не радиальный looming);
     (в) моторный рефлекс path-block→тормоз-в-0+evade. Актуатор полного стопа СДЕЛАН (`a62e0bd`). Детали: memory drive-chain.
- [ ] ⊙⊙ **COLLISION-AVOIDANCE — пре-категориальное уклонение (ПРИОРИТЕТ, Igor 2026-07-02 вечер; полный контекст здесь)**

  **РАМКА (Igor дословно):** «learned-vision должен работать И БЕЗ обучения текстом. Человек не едет в препятствие в
  ЛЮБОЕ — не нужно ЗНАТЬ что это, чтобы не въехать. Нужно ПРЕДИКТИВНО понимать что пересечёт твою траекторию и уходить.
  Ни разу не видел тормоз в 0 — либо уходишь в бок, либо тормозишь в 0 если препятствие.» → Уклонение = **ДОРСАЛЬНЫЙ/магно
  примитив** (масса на курсе → моторный вектор ухода/стопа), НЕ вентральное узнавание. Прежний вывод «объект-опасности
  ждут learned-vision» ВЕРЕН только для НАЗЫВАНИЯ сцены, НЕ для «не въезжать». См. [[feedback_emergent_hazard_no_handkeys]].

  **PROBE-FIRST ВСКРЫЛ БЛОКЕР** (scratchpad/probe_obstacle_percept.py + probe_pathnear_control.py) — что субстрат ВИДИТ
  у приближающейся пересекающей машины (city-мир, стерео вкл):
  - `looming` ≈ 0 — детектор РАДИАЛЬНЫЙ (расширение из центра); кроссер идёт ВБОК → не ловится.
  - `_last_masks` = 10-12 «движимых» — реальная машина затеряна (стриминг разметки сегментируется как движение; шум).
  - взгляд НЕ идёт к препятствию (дорсальный гейт держит фовеа на траектории — правильно, но fovea-nearness мимо цели).
  - ⊙⊙ **СТЕРЕО СИМА = ШУМ.** Решающий контроль: nearness в НИЖНЕ-ЦЕНТР. полосе с препятствием **2.38** vs БЕЗ **2.39**
    — ИДЕНТИЧНО. Причина: синтетическая сцена ПЛОСКАЯ (сплошные заливки без текстуры), block-matching (`video.py:_disparity`)
    нужны ДЕТАЛИ → depth-карта = артефакты немногих краёв, НЕ объекты. Мат верна; сцена не даёт зацепок. **Прежнее «стерео
    работает в симе» было на ТЕСТ-ГРАДИЕНТЕ, не на реальном рендере — НЕ верить, ПЕРЕ-проверять на реальной сцене.**
  Вывод: **в симе НЕТ чистого перцептивного ключа для кроссера.** Примитив нельзя строить на шуме (path_near+disparity-pop
  были на ложной «стерео работает» → ОТКАЧЕНЫ; не пере-делывать так же).

  **СДЕЛАНО (верно независимо):** актуатор полного стопа `a62e0bd` — было `target=max(0,0.55+throttle*0.45)` → мин. скорость
  0.1, полный тормоз НЕ останавливал; стало `*0.55` → throttle=−1 даёт 0. «Тормоз в 0» физически возможен
  (`drive_world.py:_step_physics`).

  **АРКА — 3 шага, probe-first каждый; НАЧАТЬ с (а):**
  - **(а) СИМ даёт стерео-ЗАЦЕПКИ (РЕКОМЕНДУЕМЫЙ первый шаг).** (i) **ground-truth depth-канал**: DriveWorld ЗНАЕТ геометрию
    (расстояния объектов/дороги) → отдаёт настоящую карту глубины вместо зашумлённого block-matching. Легит для обучающей
    песочницы (так CARLA depth-камеры) И переносится на реальную стерео-камеру (side-by-side устройство, сегодня
    подтверждено — даёт настоящую глубину). Реализация: `DriveWorld.depth_map()` (H×W float, ближе=больше по объектам
    cross/ped/oncoming/дороге), прокинуть в `feed_video_frame(depth=...)` рядом с frame_right; `_disparity` оставить ТОЛЬКО
    для реальной камеры. Чистый сигнал сразу → примитив можно строить и мерить. (ii) альтернатива — ТЕКСТУРА поверхностей
    рендера (чтобы block-matching заработал на синтетике); сложнее и грубее.
  - **(б) ПРИМИТИВ пересечения траектории** (пре-категориальный, БЕЗ узнавания): масса в НИЖНЕ-ЦЕНТР. полосе (где идёт
    траектория), близкая по глубине И/ИЛИ с латеральной скоростью в мой путь → `_path_block`=(severity, lateral_offset).
    severity ∝ близость×размер; offset ∈ [−1,+1] = сторона (уход в ПРОТИВОположную). Код был в `video.py:_select_gaze`
    (`_last_path_near/_last_path_off`: per-column nearness в wedge y∈[0.55H,H] x∈центр±22%, argmax→severity+offset) —
    ВЕРНУТЬ когда depth реальна. Probe: severity present >> absent (контроль как probe_pathnear_control.py).
  - **(в) МОТОРНЫЙ рефлекс** (в `runtime_sensors.py:_motor_emit`, рядом с gaze-reflex): `_path_block` высок → тормоз
    ∝ severity к −1 (полный стоп при критичном) + evade-steer ОТ lateral_offset. ВРОЖДЁННЫЙ приор (как gaze→wheel),
    политика РЕФИНИТ опытом. Verify: в city+стерео субстрат ТОРМОЗИТ/уходит перед кроссером (cross-hits↓, thr_min→−1),
    не въезжает в незнакомое.

  **ОТКРЫТО параллельно:** обучающие прогоны так НЕ гоняли со стерео (`lived_city_run.py` звал feed_video_frame БЕЗ
  frame_right → nearness=0) — при живом вождении стерео-чекбокс ВКЛ по умолчанию, но headless-прогоны надо гонять со стерео.
