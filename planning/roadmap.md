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

- [ ] **POV-демо** (давний эталон) — друг + здания + велосипедист из-за угла: looming-startle + PE→фокус + grid-позиция +
  узнавание + трекинг. Механика готова; СИМУЛЯТОР даёт синтетический POV-поток (2026-07-01). Остаток: реальное POV-видео.

- [ ] **Стерео на ФИЗ. камерах — ПРОВЕРИТЬ на живом железе** — путь РАБОТАЕТ в симуляторе (`_disparity`→`_depth_map`→сегментация по
  глубине + nearness→NE «близко впереди»→forward-probe + z-grid); nearness порог **substrate-relative** (self-калибр под ЛЮБУЮ камеру,
  не magic disparity — audit M5); opt-in по 2-му кадру, mono не тронут. **Igor подключил домашнюю стерео-камеру (2026-07-01).** Остаток:
  (1) прокинуть 2 кадра с камеры в `/api/sensor/video` (`pixels_right`) — сейчас только sim их даёт; (2) проверить depth/nearness на
  РЕАЛЬНОЙ диспаратности + калибровать PARALLAX/max_disp под неё; (3) сегментация-по-глубине на живой сцене. Детали: [[project-motor-forward-alignment-20260701]].

- [ ] **Моторная кора — ОСТАТОК** (ядро водит и УЧИТСЯ; механика/находки сессии 2026-07-02 — в memory-топике drive-chain audit).
  (1) **Curriculum-протокол + длинные прогоны** — перенос доказан (школа ×0.6 режет грабли шпильки ×10: сектор-4 41→4 удара);
  осталось: протокол школ (какие ступени), длинные прогоны, смотреть минус-газ ПРЯМО на входе и затухание повторных граблей.
  (2) **Субстрат САМ выбирает источник через волю** — цель из drive-давлений (`self_goals`) → разрешение = серверный `DriveRun`
  in-process (обратный канал в UI больше НЕ нужен — петля живёт на сервере); камера остаётся за user-gesture. (3) **Проприоцепция
  body-Kuramoto** (скорость/угол = машина продолжение тела; миграция K). (4) ⊙ **forward-rollout daydream — КОНТРФАКТУАЛ**
  («надо было тормозить СИЛЬНО» без сотен аварий; приоритет ВЫРОС: probe показал, что policy вспоминает только ПРОБОВАННОЕ —
  rollout единственный дешёвый источник непробованного; `imagine` мёртв, оживить). (5) **Рефлекс coherence→прямой выход**
  (шаблон looming есть). (6) **Safety-override** (двойная сплошная — решить: выученный или врождённый). (7) Замкнуть
  `SpatialMap.relation` (оживёт со стерео-камерой).

- [ ] **Три волны — ОСТАТОК: средняя и медленная связка** (быстрый слой СДЕЛАН: fast-thin руль-тик 7.9ms/17Гц + арбитраж
  «вождение не покой»; вестиг п.7 закрыт признанием — слот=консолидация, обучение несёт action_log). Осталось: **средняя** —
  эпизоды поездки в тему/WM разговора (мост инцидент→эпизод есть; проверить ЖИВЬЁМ «ведёт и говорит о дороге»: чат во время
  серверного прогона, спонтанные реплики от инцидент-эпизодов) · **медленная** — REM/консолидация прожитых прогонов ·
  кандидат: NE→темп быстрого контура (arousal владеет частотой; LITMUS-осторожно). PROBE-FIRST как прежде.

- [ ] **Обучение сцены для ДЕМО — «это дорога / это светофор / встречка»** — субстрат УЗНАЁТ и НАЗЫВАЕТ элементы дорожной сцены
  (дорога, разметка, светофор + цвет, встречная, обочина), чтобы демо показывало ПОНИМАНИЕ, не только реакцию. Сейчас: vision-recall
  «говорит что видит» (перцепт/выученное слово) + опасности ВЫУЧЕНЫ через урон — но КАТЕГОРИИ сцены как таковые не выучены. Путь =
  прикладной «выученный глаз» (STDP вид↔категория, учитель→отмирает; см. пункт ниже): **симулятор = бесконечный размеченный датасет** —
  sim ЗНАЕТ, где дорога/светофор/встречка (даёт метку-учителя), субстрат учит вид↔«дорога» на POV-потоке, метка отмирает (вес к S1).
  Демо-нарратив: «вижу дорогу, впереди красный светофор, встречная слева». Зависит от learned-vision ядра + богатого сенсора. Это и есть
  контент **POV-демо** (выше) на синтетическом потоке — узнавание/называние сверх looming/трекинга.

- [ ] **CARLA** (Igor 2026-07-02) — разъём ГОТОВ: контракт мира (step/render/take_hits+kinds) = CARLA sync-mode
  (`fixed_delta_seconds`=наш dt) + `apply_control(throttle/brake/steer)` + collision/lane-invasion/red-light сенсоры =
  `crash_kinds` нативно; DriveRun/зритель не меняются. Порядок: (1) Igor ставит CARLA → **perf-probe на железе**
  (Low, 256×144, малый город; нужно ≥5.5Гц sync-tick с камерой; риск — VRAM для Unreal-рендера); (2) `CarlaWorld`
  адаптер ~150 строк (можно написать вслепую по API до установки); (3) curriculum городами (пустой Town02 → повороты →
  трафик — сегодняшний перенос-результат делает это ОБЯЗАТЕЛЬНЫМ, не опцией); (4) **semantic-segmentation камера =
  учитель для scene-naming** (пункт выше получает датасет бесплатно). Toy-сим остаётся полигоном механизмов обучения.

- [ ] **Выученный глаз — категория ВОЛНОЙ (DINO-учитель отмирает)** — кора УЧИТСЯ различать категорию online на видеопотоке
  (STDP связывает вид↔категорию, DINO = учитель→отмирает, вес к S1), как выученный слух с Vosk. Сетчатка (Gabor/chroma) есть,
  а ВЫУЧЕННОЙ коры (V1→IT) нет — оттого probe-NEG категории на ФИКСИРОВАННОМ Gabor (мозг кору УЧИТ, не замораживает; V1→IT =
  sparse-coding/STDP, не ручной банк). Дизайн: [learned-vision.md](learned-vision.md). Probe-first ядро: STDP-binding
  вид↔DINO-категория → узнавание на повторе БЕЗ DINO (нужен поток-датасет; на 3 кадрах не выучит). РИСК: если Gabor-вход
  фундаментально беден — сперва богаче сенсор. Большой домен (≥ моторной коры). DINO пока opt-in toggle (`use_ventral`).

- [-] **Радио / live-источник** — `process/radio.py` готов (поток в `feed_audio`, `radio_probe` ✓); отложено: live
  WAV/URL + самообучение из звуковых причинных последовательностей. Дёшево, волновая алгебра закрыта.