# Roadmap

> ## ⊙ THE LITMUS
>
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


| Organ                | Recall mechanism                                       | V2 analog                    |
| -------------------- | ------------------------------------------------------ | ---------------------------- |
| Sensory/motor cortex | Realtime resonance через STDP-learned W                | `core/cortical_resonator.py` |
| Hippocampus          | Phase/context-bound («когда мне было так — всплывает») | `core/phase_memory.py`       |
| Neocortex (symbolic) | Semantic/relational (cosine + graph traversal)         | `memory/graph.py`            |
| Neocortex (WAVE)     | Phase attractors — узнавание/причинность/концепты (settle к аттрактору); граф УЧИТ, belief УЗНАЁТ и ТАЕТ | `core/belief_core.py` |




## Architecture direction

The whole thing should resolve to ~**3–4 interacting systems**, not dozens of
modules. The shape:


| System                       | Role                                                                                                                                                                                                                                                                |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **S1 — wave/chem substrate** | the continuous emergent PROCESS (Kuramoto body + neurochem SDE + felt-sense + self-signature + posteriors + locus_coeruleus + wave_observer). Behaviours EMERGE from its state — they are FACETS of one system, not separate engines.                               |
| **Memory (organs)**          | phase_memory (hippocampus) · neocortex = graph (symbolic, УЧИТ) ⊕ **`belief_core`** (WAVE — узнавание/причинность/концепты/аналогии/vision·property-concepts, УЗНАЁТ+ТАЕТ) · cortical_resonator (cortex, STDP). belief несёт бо́льшую часть «узнавания» — не забывать.                          |
| **S2 — LLM**                 | deliberate reasoning. Its tools + deep-think pipeline (`cognitive_engine`, modes, tool routing / intent selection) are **DELIBERATELY rich + explicit — the cool reasoning lives here. Do NOT "emergent-ify" S2's tooling / routing / depth; that is intentional.** |
| **Bridge**                   | input → S1 → (S1-confidence gates) → S2 → S2 result ingested back into S1. **Sequential.** The WEIGHT shifts toward S1 as the substrate matures (it answers from its own recall more — substrate-relative confidence, not keywords).                                |




## Tactical candidates

Pick by appetite. `[ ]` open · `[-]` deferred. **Только ОТКРЫТОЕ** — сделанное живёт в git + хэндоффах, не здесь.
Сгруппировано по ТИПУ работы.

### ⛰ Большие направления — можно строить сейчас

- [ ] **Выученный слух (STT-учитель отмирает)** — следующий слой: кортекс STDP связывает акустику↔смысл → узнавание
  слов ЭМЕРДЖИРУЕТ, STT отвыкается (тот же «вес к S1»). Дизайн: [learned-hearing.md](learned-hearing.md).

- [ ] **Перевод → English** — термины/промпты/интерфейс на EN; lang-детект реплики (сейчас `lang="ru"` хардкод в
  `process/chat.py`), EN-просодия синтезатора, EN self-corpus.

- [ ] **CARLA — тело под город** (`process/carla_host`, Town10 работает). Латеральная линейка hw под полосы · спавн на
  проезжей части (waypoint map API) · парво в городе 2-5Гц · стоп-линия красного как учитель · curriculum городами.
  numpy-мир = probe-fixture. (⚠ restart крэшит UE4.)

- [ ] **Воксельное поле** manipulation-масштаба — (x,y,z) от стерео-глубины, эйконал 3D, цель = точка досягания
  («рука между колонкой и монитором — щель есть»). ⊙ **КАЛИБРОВКА СДЕЛАНА 07-09** (`process/stereo_calib.npz`,
  `scripts/stereo_calib/`; вшита в `StereoCamera.read_rectified()` + `.Q`, `read()` не тронут). Некалиброванная пара имела
  ±8px вертикальный дрейф эпиполяров, ГУЛЯЮЩИЙ по полю (глобальный dy=0 обманывает) → горизонт-поиск SGBM структурно слеп →
  мусор. Фикс: шахматка 9×6/25мм × 20 поз, mono RMS 0.6 · stereo 0.78 · baseline 64мм; **k1-only** дисторсия + **alpha=0**
  держат ФОВЕАЛЬНЫЙ центр чистым (доска покрывала центр = куда смотрит глаз), после rectify dy std 0.3. Живой стол: глубина
  13→**41%**, структура ВЕРНА (книга близко=red, щель=far=blue — reach читается). ⊙ Гочи для ПОВТОРНОЙ калибровки: corner
  180°-flip → `findChessboardCornersSB`; НЕ уточнять intrinsics в стерео → `FIX_INTRINSIC`; left/right для SGBM перепутаны →
  swap (disparity>0); доску снимать и по КРАЯМ кадра (иначе дисторсия краёв не откалибрована → полная модель рвёт rectify).
  **Остаток (без сюрпризов):** (1) SGBM(read_rectified)→disparity→`reprojectImageTo3D(Q)` в пайплайн вокселя; (2) эйконал по
  дырам (textureless/тёмное/**прозрачное** глубины не дают — фундаментально для пассивного стерео); (3) фовеальное накопление
  по саккадам (как `SpatialMap`); (4) **UI: кнопка калибровки** (сбор шахматки + `calib_run`, на смену камеры/фокуса) +
  **depth-viewer** (крутить фокус камеры на min шум глубины). Первая сцена = стол Igor.

- [ ] **Память маршрута (allocentric)** (стерео ЖИВО; loop-closure = probe) — короткая форма (перманентность ~2.5с)
  есть; полная «я тут ездил — за поворотом дорога» требует аллоцентрической карты. Кандидат: place-attractors
  belief_core (узел трека) × grid-фазы; probe-first: узнаёт ли «то же место» на 2-м круге БЕЗ координат (вид + followed_by).

- [ ] **Зрение — прозрачность/стекло/зеркало + материал** — структурное зрение И ПОВЕРХНОСТЬ ПОСТРОЕНЫ (форма radial-FD поза-инвариант ·
  цвет · структура · глубина · узнавание · **текстура** — V1→V2 грань в git `ca701a4`, мех vs клубок). Остаток оси поверхности:
  **прозрачность/стекло** (очки не сегментировались — прозрачное → нет фигуро-фона) · **зеркало** · **материал/глянец** (временна́я
  стат — блик движется у глянца, стабилен у матового; движение у субстрата есть — саккады/вращение). Наука: [vision-channel.md](../docs/vision-channel.md).
  ⊙ **Probe 07-07 (живая стерео-камера — круглое зеркало vs доска vs комната):** гипотеза «плоское по дальности, богатое на детали»
  = ЧЕЛОВЕЧЕСКИЙ признак (аккомодация: фокус на плоскости ↔ vergence на содержимом), которого у стерео-субстрата НЕТ. Стерео ОДНО
  зеркало НЕ ловит — block-matching отдаёт отражению ВИРТУАЛЬНУЮ глубину (валидную), карта неотличима от окна в комнату (`_disparity`
  local depth-variance зеркало **8.04** vs доска 6.08 vs комната 5.28 — тренд есть, но грязный: текстура/мебель дают ту же вариацию).
  Настоящий путь (НЕ глубина): **движение бликов** (specular temporal — двигать камеру, блик плывёт когерентно) · **узнавание
  ОТРАЖЁННОГО** (зеркало = ЭТА сцена отражённо, через `vision_concepts`) · **хиральная инверсия** (лево-право). Probe-first ПЕРЕД стройкой.

- [ ] **Предсказательная моторика (forward model, +200мс)** — рулить НЕ из текущего кадра (всегда опаздывает: сенсомоторная петля
  ~100-200мс), а из ПРЕДСКАЗАННОГО «где буду через 200мс при этом руле» (мозжечок/forward model). Зёрна есть: active inference
  (парадигма) · `belief_core.predict_next` (следующий вид) · cadence развязал темп решений от FPS. Не хватает МОТОРНОГО forward model.
  probe-first: бьёт ли «руление-из-предсказанного-будущего» реактивное. ⊙ Топ-глубина моторики.

- [ ] **Звук↔объект↔пространство** — звук + вид объекта СО-АКТИВНЫ → связь (тот же паттерн со-активности, how-baddle §8): «этот звук
  = эта машина». ⊙ ПОСЛЕ выученного слуха (нужны звук-концепты). Акустической локализации НЕТ (один микрофон, нет ITD/ILD) —
  «источник» = ВЫУЧЕННАЯ ассоциация звук↔концепт, не триангуляция.

- [ ] **Хождение — больше степеней свободы** — локомоция (ноги/баланс, N DOF) вместо руль/газ (2 DOF); каждую степень субстрат
  нащупывает тем же циклом ([[motor_active_inference]]). Богаче моторное развитие. Требует движка ниже.

- [ ] **Движок мира вместо numpy-sim** — numpy-мир = probe-fixture (нарочно простой); готовый python-физдвижок (pybullet/pymunk) даёт
  коллизии · степени свободы · локомоцию → богаче сенсорика субстрату. ⊙ Инженерия МИРА, не субстрата — держать ОТДЕЛЬНО от substrate-работы.



### ✎ Полировка (мелкие доводки)

- [ ] **reverse rear-камера** (в CARLA) — манёвр построен+через ring (CARLA слушает `C_REVERSE`, движение есть, timer
  в fallback); остаток ТОЛЬКО реальная rear-камера над shm, чтобы backing был ВИДИМ (сейчас по forward dead-end read).
  ⏳ нужен живой UE4 (probe-first не выйдет без него).

- [ ] **user_present от камеры** — третий канал присутствия рядом с `typing_phase` + чат: лицо/движение в кадре → present.
  Малый код (движущийся объект близко = присутствие; лицо — cv2-детектор если нужно). Мультимодально, не creep.

- [ ] **Звук мотора в sim** — тон по RPM/throttle через `phoneme_synthesizer` (форманты) → cochlear → субстрат СЛЫШИТ свою скорость
  (проприоцепция слухом), привязка звук↔скорость↔усилие. Дёшево, переиспользует готовое. probe: связывается ли тон с мотор-состоянием.

- [ ] **affordance — РЕВИЗИЯ, не стройка** — `affordance_field` моторный, НО belief `followed_by` рёбра = УЖЕ causal affordance
  концептов («что возможно из этого»). probe-first: РЕАЛЬНА ли разница механизмов (impedance-поле vs фазовые рёбра), стоит
  ли унифицировать в один примитив, или это одно под двумя именами. Скорее концептуальная ревизия.



### ▶ Показ / прогоны (НЕ разработка)

- [ ] **Показ-пакет** (кода ~0) — прогрев школой (`lights=[]`→таймерные→город) → СНАПШОТ прогретого субстрата (bundle,
  `auto_load`) → репетиция на сиде realtime+зритель. Нарратив = ДУГА обучения (холодный старт рядом с прогретым >
  безупречный круг). Драматургия мира (плотность светофоров/встречки) = ручки.

- [ ] **Длинный free-run** (30-60 мин, прогретый снапшот) — деградации нет? хички редки и восстанавливаются?
  (пересекается с прогревом показ-пакета).

- [ ] **Зрение↔язык — живой e2e** — субстрат ГОВОРИТ что видит уже ПОСТРОЕН (грани именуемы, `describe_scene` мульти-объект,
  перцептивный блок в промпт, UI клик-научить, поиск эмерджентен — git `f11fb75`/`7a779ba`/`4d4b9df`; верифицировано изолированно +
  vitals). Остаток = ПРОГОН: поднять runtime + стерео-камера + LLM, навести на сцену, спросить «что видишь / что слева / какое оно»,
  научить кликом. [[project_vision_language_20260707]].



### [-] Отложено

- [-] **Радио / live-источник** — `process/radio.py` готов; отложено: live WAV/URL + самообучение из звуковых
причинных последовательностей. Дёшево, волновая алгебра закрыта.

- [-] **Чтение с бумаги · письмо ручкой · рисование** (далеко, ориентир) — моторика ВОСПРОИЗВОДИТ волновой паттерн (траектория
  руки), ровно как голос воспроизводится формантным синтезом: моторная кора = обратный проектор волны. Чтение = vision→фонемы.
  Принцип верен и красив, объём большой — держать как дальний ориентир, не активный пункт.

