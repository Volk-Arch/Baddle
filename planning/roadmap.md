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

- [ ] **Воксель — подвижный глаз на реальной камере** — пан/поворот УЖЕ мерится (phase-correlation → `SpatialMap.shift`),
  перенос = виз. одометрия (probe-first: хватает ли пана+глубины сцены для варпа малых движений камеры в руке).

- [ ] **Память маршрута (allocentric)** — короткая форма есть (held-картина: эго-варп + хвост за бампером); полная
  «я тут ездил — за поворотом дорога» требует аллоцентрической карты (loop-closure). Кандидат: place-attractors
  belief_core (узел трека) × grid-фазы; probe-first: узнаёт ли «то же место» на 2-м круге БЕЗ координат (вид + followed_by).
  Выход в моторное поле УЖЕ есть: `nav`-наклон goal-band в affordance_field (сейчас источник — teacher `world.nav_hint()`;
  place-attractors его заменят — концепт ЛИДИРУЕТ поле, не сливается с ним; ревизия 07-12).

- [ ] **Звук↔объект↔пространство** — звук + вид объекта СО-АКТИВНЫ → связь (тот же паттерн со-активности, how-baddle §8): «этот звук
  = эта машина». ⊙ ПОСЛЕ выученного слуха (нужны звук-концепты). Акустической локализации НЕТ (один микрофон, нет ITD/ILD) —
  «источник» = ВЫУЧЕННАЯ ассоциация звук↔концепт, не триангуляция.

- [ ] **Хождение — больше степеней свободы** — локомоция (ноги/баланс, N DOF) вместо руль/газ (2 DOF); каждую степень субстрат
  нащупывает тем же циклом ([[motor_active_inference]]). Требует физдвижка с манипулируемым телом (pybullet/pymunk —
  CARLA закрыл «богатый мир» для ВОЖДЕНИЯ, ногам нужен свой). Инженерия МИРА, не субстрата — держать отдельно.

- [ ] **Радио — живой URL-стрим** (опц.) — ядро + UI построены 07-12 (`RadioFeed` real-time драйвер + автономный self-goal
  «хочу послушать» + панель «📻 радио» в «Действиях»: загрузка файлов, запуск, станция ⭐ → субстрат сам включит когда один).
  ОСТАЁТСЯ только потоковый URL (icecast/shoutcast mp3-over-HTTP → нужен ffmpeg/сеть); файл-станции уже работают, для демо хватает.
  Причинность звук→звук (если нужно) = followed_by на звук-событиях.

- [x] ~~**Чтение·письмо·рисование**~~ — ГОТОВО. Чтение (2026-07-13): глаз читает буквы/цифры любого регистра, motion-defined
  ⊕ статичный текст одним честным MT, озвучивает своим голосом. Рисование (2026-07-14): перо = обратный проектор удержанной
  волны в ТРАЕКТОРИЮ (моторный близнец голоса), рука ведёт по гэйборовой energy сетчатки без скелетайзера; рисует **ИЗ ПАМЯТИ**
  впечатанную с карточек форму (drawable-форма ⊥ ключ узнавания, два следа), **пишет СЛОВА** (кот→кот), **перерисовывает /
  ПИШЕТ КРАСКАМИ картину** (color scene → paint полей воспринятого цвета: солнце/гора/земля; line-art → контур; файл-пикер),
  **пишет что ДУМАЕТ сам** (self-goal «хочу записать» на curiosity) и рисует **по команде в чате** (`process/hand.py`→'drawing' SSE→панель);
  ⊙ **предиктивное ЧТЕНИЕ** (мозг=предсказатель): word-prior правит побуквенный шум «прЯвет»→«привет» (`read_corrected`, `_word_memory`);
  глаз читает свою руку назад 69% (sight→hand→sight); UI «✎ рисование». Наука: `docs/vision-channel.md` §10+§10bis.
  ⊙ **ОБЪЕКТ-ФОРМЫ** (2026-07-14): `teach_form(name, frame)` учит КАК выглядит (recognition в своём `_form_concepts` +
  drawable `_object_forms`) → «нарисуй треугольник» по памяти, «нарисуй дракона» → честно «не знаю как выглядит, покажи»;
  secret.jpg распознаётся (4/4 фигуры + круг=О), незнакомое → «не знаю» (probe `object_forms_probe.py`).
  **Остаток (probe-first):** captcha/связный пропорциональный текст (сегментация — фронтир) · буква→фонема СВОЯ.

- [ ] **Active inference СКВОЗНО — top-down приор в узнавание** (аудит 2026-07-14). AI подключён ТОЧЕЧНО: сильно (predict→error→**коррекция/обучение**)
  в моторике (`runtime_sensors` outcome_rpe+eligibility), belief_core (recognize+predict+surprise+causal_completion), диалоге (dialog-RPE→5HT/LTP/agency);
  плюс frame-diff-сюрприз, chem-posterior. НО узнавание в основном **bottom-up**: predict→**сюрприз/внимание** есть, predict→**коррекция оценки** почти
  нигде. ⊙ Чтение слов — **СДЕЛАНО** (word-prior). Остаётся: **объектное** узнавание с приором ожидания — ⊙ **probe 2026-07-14: readout-boost СЛАБ**
  (шум collapse'ит settle к сильному аттрактору ДО boost'а); нужен **settle-level λ-drive к ожидаемому аттрактору В belief_core._settle** (добавить
  target-drive term, не post-hoc) — это core-change, probe-first (не пере-байесить чёткий сигнал) · **речь/фонемы** через belief_core вместо vosk.
- [ ] **Биологичное РАСПОЗНАВАНИЕ намерения (не regex-перехват)** — `_parse_hand_command` (chat «напиши/нарисуй X») это hardcoded intercept-scaffold, НЕ
  биологично (Игорь). Честный путь: субстрат УЧИТСЯ узнавать намерение из волны — прожил «напиши X»→действие→ассоциация (как учит всё), потом узнаёт
  резонансом (обобщает «начерти круг»), не regex. Кандидат: интент через `route_chat_intent` (резонанс+affinity) + belief-экземпляры намерений, не keyword. Probe-first.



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

