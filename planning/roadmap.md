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

- [ ] **Воксель — остаток подвижного глаза** — воксель НА МАШИНЕ построен (warp+ingest+describe в drive-тракте,
  сим+CARLA; `state().voxel`). Остаток: (1) **CARLA: длинный чистый прогон** — корень фантома «масса в 1.4м» добит
  тремя слоями: собственный кузов в depth-target (RGB прячет owner, depth НЕТ) × дыхание подвески (стоячая маска не
  пришпиливает) → **тело УЗНАЁТСЯ ИЗ ПОТОКА** (running-доля «низ кадра близко большую часть времени» → дыры, не claims;
  `8f65e78`); первые 38с прогона: центр ожил 2.3-4.2м. Мир умер раньше зрелости доли — нужен один ДЛИННЫЙ прогон на
  свежем движке (60с+; и посмотреть «слева 1.4» хвосты — зеркала/стойки?). Депт-вьювер: `/api/sim/drive/depth.jpg`.
  ⚠ UE5-мир мрёт от 1-2 рестартов клиента — движок перезапускать заранее, пробы одним прогоном. (2) **реальная
  камера** — пан/поворот УЖЕ мерится (phase-correlation → `SpatialMap.shift`), перенос = виз. одометрия (probe-first);
  (3) canopy-проба: мост Town10HD = масса со свободным ПОД ней → LITMUS-кандидат на замену occlusion-gap эвристики BEV
  (ждёт чистого кузова из п.1).

- [ ] **Память маршрута (allocentric)** — короткая форма есть (held-картина: эго-варп + хвост за бампером); полная
  «я тут ездил — за поворотом дорога» требует аллоцентрической карты (loop-closure). Кандидат: place-attractors
  belief_core (узел трека) × grid-фазы; probe-first: узнаёт ли «то же место» на 2-м круге БЕЗ координат (вид + followed_by).

- [ ] **Зрение — прозрачность/стекло/зеркало + материал** — остаток оси поверхности (форма·цвет·структура·глубина·текстура
  построены): **прозрачность/стекло** (прозрачное → нет фигуро-фона) · **зеркало** · **материал/глянец** (временна́я стат:
  блик движется у глянца, стабилен у матового — движение есть: саккады/вращение). Наука: [vision-channel.md](../docs/vision-channel.md).
  ⊙ Probe 07-07: стерео ОДНО зеркало НЕ ловит (отражение имеет ВАЛИДНУЮ виртуальную глубину; «плоское по дальности» —
  человеческий признак, аккомодация). Путь = **движение бликов** · **узнавание ОТРАЖЁННОГО** (через `vision_concepts`) ·
  **хиральная инверсия**. Probe-first ПЕРЕД стройкой.

- [ ] **Звук↔объект↔пространство** — звук + вид объекта СО-АКТИВНЫ → связь (тот же паттерн со-активности, how-baddle §8): «этот звук
  = эта машина». ⊙ ПОСЛЕ выученного слуха (нужны звук-концепты). Акустической локализации НЕТ (один микрофон, нет ITD/ILD) —
  «источник» = ВЫУЧЕННАЯ ассоциация звук↔концепт, не триангуляция.

- [ ] **Хождение — больше степеней свободы** — локомоция (ноги/баланс, N DOF) вместо руль/газ (2 DOF); каждую степень субстрат
  нащупывает тем же циклом ([[motor_active_inference]]). Требует физдвижка с манипулируемым телом (pybullet/pymunk —
  CARLA закрыл «богатый мир» для ВОЖДЕНИЯ, ногам нужен свой). Инженерия МИРА, не субстрата — держать отдельно.



### ✎ Полировка (мелкие доводки)

- [ ] **user_present от камеры** — третий канал присутствия рядом с `typing_phase` + чат: лицо/движение в кадре → present.
  Малый код (движущийся объект близко = присутствие; лицо — cv2-детектор если нужно). Мультимодально, не creep.

- [ ] **Звук мотора в sim** — тон по RPM/throttle через `phoneme_synthesizer` (форманты) → cochlear → субстрат СЛЫШИТ свою скорость
  (проприоцепция слухом), привязка звук↔скорость↔усилие. Дёшево, переиспользует готовое. probe: связывается ли тон с мотор-состоянием.

- [ ] **affordance — РЕВИЗИЯ, не стройка** — `affordance_field` моторный, НО belief `followed_by` рёбра = УЖЕ causal affordance
  концептов («что возможно из этого»). probe-first: РЕАЛЬНА ли разница механизмов (impedance-поле vs фазовые рёбра), стоит
  ли унифицировать в один примитив, или это одно под двумя именами. Скорее концептуальная ревизия.



### ▶ Показ / прогоны (НЕ разработка)

- [ ] **Показ-пакет + городская школа** (кода ~0) — прогрев школой (песочница `lights=[]`→таймерные→город carla10) →
  СНАПШОТ прогретого субстрата (bundle, `auto_load`) → репетиция на сиде realtime+зритель. Прогретый снапшот — это и
  ответ на городские клинчи холодного (единственный живой CARLA-остаток: policy-слой должен набить шишки ДО показа).
  Нарратив = ДУГА обучения (холодный старт рядом с прогретым). Драматургия мира (светофоры/встречка) = ручки.

- [ ] **Длинный free-run** (30-60 мин, прогретый снапшот) — деградации нет? хички редки и восстанавливаются?
  (пересекается с прогревом показ-пакета).

- [ ] **Зрение↔язык — живой e2e** — субстрат ГОВОРИТ что видит уже ПОСТРОЕН и верифицирован изолированно. Остаток = ПРОГОН:
  поднять runtime + стерео-камера + LLM, навести на сцену, спросить «что видишь / что слева / какое оно», научить кликом.
  [[project_vision_language_20260707]].



### [-] Отложено

- [-] **Радио / live-источник** — `process/radio.py` готов; отложено: live WAV/URL + самообучение из звуковых
причинных последовательностей. Дёшево, волновая алгебра закрыта.

- [-] **Чтение с бумаги · письмо ручкой · рисование** (далеко, ориентир) — моторика ВОСПРОИЗВОДИТ волновой паттерн (траектория
  руки), ровно как голос воспроизводится формантным синтезом: моторная кора = обратный проектор волны. Чтение = vision→фонемы.
  Принцип верен и красив, объём большой — держать как дальний ориентир, не активный пункт.

