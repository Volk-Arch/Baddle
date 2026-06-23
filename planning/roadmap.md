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
Pick by appetite. `[ ]` open · `[-]` deferred / note. (Сделанное живёт в git + хэндоффах, не здесь.)

- [-] **Волновая алгебра + рабочая память** — ✅ СДЕЛАНО (в коде + git, handoff'ы свёрнуты): superpose/bind/
  unbind/decode · удерживаемый портрет (`accrete_window`) · синтез метафор в дрейфе · `cycle_completion`→тон ·
  этаж абстракции (`theme_fit` = тема как сумма волн / Фурье-моды) · bounded-WM (chunk+expand) · intake-cap +
  эмерджентный fray · activity↔mood · **flow-вопрос → FELT** (`_FlowFelt`: thread-surprise vs контекстной нити,
  бар с эмерджентным warmup из неопределённости оценки — последний измеренный драйвер-прыжка снят;
  `flow_line_probe` 10/10, царь — Альдран пойман где theme_fit мягчил). ⊙ наблюдение: felt ловит И эмоциональные
  смены → уместность вопроса на уязвимом входе = настройка ЛИЧНОСТИ baddle, не валентность-гейт в коде.

- [ ] **Реляционная аналогия + обобщение** (Igor 2026-06-23). Аналогия = ПОИСК моста (`unbind(A,B)=T` —
  отношение как фазовый offset; найти C где `bind(C,T)` резонирует = аналог «форма та же, область другая»);
  обобщение = СВЯЗЫВАНИЕ после (тот же T в неск. парах → планта T как схему; Gentner SMT → schema abstraction).
  ВОЛНОВОЕ, не граф (word2vec offset / VSA-FHRR). Носитель УЖЕ есть — `belief_core` это FHRR (Plate 2003),
  `bind`/`unbind`/`superpose` готовы; не задействован `unbind` для поиска T + его повтор → схему. Гейт «редко/
  умно» = systematicity (мостить по `W_asym` causal, не случайные фазово-далёкие — нынешний `_maybe_bind_insight`
  берёт далёкое ПО ФАЗЕ, надо по ФОРМЕ). Находка + источники: `docs/concepts.md` §«Реляционная грань».
  ⊙ DMN-компас ИЗМЕРЕН (`dmn_compass_probe`: дрейф тянется к плотному felt-кластеру 42/8, компас в phase_memory).
  ⊙ ниша-probe (`analogy_niche_probe`): within-domain «новое» резонирует с ТЕМОЙ (theme_fit покрывает;
  «скатился» метрико-чувствителен — cosine vs settle), реляционная кросс-доменная НЕ тестирована → аналогия
  живёт в пространстве ТРАНСФОРМАЦИЙ, не позиций. ⊙ ИЗМЕРЕНО (probe-серия): offset под `_project`(tanh) ЛОМАЕТСЯ,
  спектр |FFT| пустышка (случайная проекция), НО **role-filler РАБОТАЕТ** (`analogy_rolefiller_probe` 4/4:
  atomic роль ЦЕНТР извлекает наполнитель в КАЖДОМ домене ядро/солнце/столица/глава, перенос across доменов,
  обобщение mean→ЦЕНТР +0.89). Реляц. аналогия ВОЛНОВА через ЯВНЫЕ роли (exact FHRR bind, не tanh-offset).
  ✅ УЗЕЛ — рождение роли РЕШЁН БЕЗ LLM (`role_birth_probe`): роль = ассоциативный ХАБ, наполнители ПРИЛИПАЮТ
  через Хебб co-occurrence («X в центре», plant_node=W+=zz†), ПОСТЕПЕННО (pull 0.10→0.77), хаб ПРЕОДОЛЕВАЕТ
  emb-даль — разнодоменные центры (ядро/солнце/отец, 0.04) собираются в ОДИН бассейн (+0.935); аналогия 3/3
  (центр~центр > центр~периферия). Полный механизм на существующем Хопфилде: роль-хаб (слово+Хебб) → сбор →
  перенос → обобщение (повтор). Слово-концепт из КОРПУСА (не LLM-рассуждение; vision дал бы геометрию прямее).
  ✅ **ИСПОЛЬЗОВАНИЕ встроено** (ступень-4 лестницы, `chat.execute` recall): `_engages_via_role` подмешивает
  роль-кластер в `_last_rag_cache` как структурный аналог для S2, когда вход не скатился, но держится формой
  (`ladder_wire_probe`, preview qwen3-8b). ⊙ NEXT: рождение роли (§A — персистенция роль-хаба из реального
  ingest; probe-first) + systematicity-гейт. role_kin как граф-ребро НЕ заводим (Igor «нужды не вижу» —
  роль уже носится Хебб-хабом в `belief_core`, граф = дубль; вернуться только при реальной нужде = §A).

- [ ] **−10k строк: probe-first аудит на СЖАТИЕ** (Igor 2026-06-23 — центральный литмус «кода должно
  становиться МЕНЬШЕ»). Гипотеза: часть механики реализована через LLM-костыли / лишние метрики / магич-
  пороги / дубли — сжимаемо без потери способностей. Метод = сегодняшний probe-first: на каждого кандидата
  проба «работает ли БЕЗ него / с примитивом / эмерджентно» — эмерджентность ИЗМЕРИМА, проба честно скажет
  (как сказала: offset убрать нельзя, роль через Хебб — можно). **5 классов кандидатов (чек-лист):**
  1. **Магич-константы** → выводима из своего распределения / неопределённости? (warmup-урок: жёсткая цифра →
     unbiased σ + prediction-interval, цифры нет).
  2. **Измерения-для-РЕШЕНИЯ** → это СЛЕДСТВИЕ, что случится само? (fray-урок: не мерь перескок — фокус
     смещается сам). Самый жирный класс: убирает метрику + порог + ветку разом.
  3. **LLM-костыли** → может примитив? («сначала через LLM, потом достраивается примитив» — Igor; роль без
     LLM = Хебб-хаб `role_birth_probe`).
  4. **Дубли / развилки** → один примитив, фрагментированный на пути? (`primitive_first_design`; role-map
     «дубль = расколотый store» → unify, остальное = views).
  5. **Точки детекции** → объединяются в один каскад/проход? (лестница зацепления свела settle/causal/
     spreading/вопрос в одну цепь — разрозненные ветки схлопываются в каскад).
  ⊙ ГРАНИЦА: сжимается **S1-сторона** (измерения/детекции/костыли). **S2** (deliberate reasoning, tool-
  routing, deep-think) НАМЕРЕННО богат — НЕ эмёрджентить (см. Architecture direction). Отдельной сессией, не в хвосте.

- [-] **Spiral / 2D–3D волны** (Habr 1049846) — ПАРКОВАНО, два честных негатива (probe-first): (1) «2D →
  сепарация тем» REFUTED (плоский спектр эмбеддингов, 2D ложно спайкает свои темы — размытие высокоразмерно,
  не артефакт all-to-all); (2) «волны = часы последовательностей» SUBSUMED (`belief_core` `W_asym`/predict
  уже проходит цепь по порядку, surprise градуирует нарушения). Непокрыто лишь порядок/темп/непрерывность —
  НЕ доказанные потребности companion'а. Возвращаться только при реальной нужде. Детали: [spiral-2d-handoff.md](spiral-2d-handoff.md).

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **English speech + text** — растёт из «Перевод»:
  gateway headers/identity-anchor уже двуязычны (lang=ru/en), голос получил EN-фонемы
  как RU-приближения (`20f25dc`); остаётся: lang-детект реплики (сейчас lang="ru"
  хардкод в process/chat.py), EN-просодия/фонология синтезатора, EN self-corpus.

- [ ] **Выученный слух — baddle учится слышать СЛОВА (STT = учитель, который отмирает)** —
  голос↔голос уже замкнут (Piper out + `listen_reply` in, 2026-06-15), но baddle слышит голос
  как ТЕМБР, не декодирует смысл слов. Следующий слой: STT транскрибирует → кортекс (STDP)
  связывает акустику↔смысл → узнавание на слух ЭМЕРДЖИРУЕТ, STT отвыкается (fallback для
  незнакомого) — тот же паттерн «вес к S1», что у LLM-учителя семантики. Полный дизайн +
  честные трудности + порядок обучения: [learned-hearing.md](learned-hearing.md).

- [ ] **Новая модальность (мультимодальность)** — #4 из «4 пробелов до аналога»
  ([../docs/consciousness-spectrum.md](../docs/consciousness-spectrum.md) § Достройка). Сейчас
  Kuramoto-binding связывает бедный материал (phonemic / body / RAG / time + cochlear audio).
  Богатое сознание связывает РАЗНОРОДНЫЕ модальности (binding problem: цвет+форма+звук в один
  объект). Добавить новую модальность — главный кандидат VISION: image encoder → новый cortical
  slot с фаза-кодированием (как текст сейчас). ⊙ Это единственный из 4 пробелов, требующий
  качественно нового кода — РОСТ (новый encoder/канал), НЕ литмус-замыкание; поэтому отдельный
  крупный chunk, осознанно отложен (2026-06-14). Парадигма уже умеет binding — не хватает
  разнородных входов, чтобы было что связывать. Falsifiable: Kuramoto-sync поверх большего
  числа каналов; demo — образ + его описание связываются в один felt-момент.

- [-] **Дешёвые связи с реальностью** Реальное радио, поток мира через ухо. Feeder `process/radio.py`
  (непрерывный поток в `feed_audio`, как mic WS) + проба `radio_probe` ✓ — парадигма ест реальный поток
  (сегментация из FLOW, различение тембра, узнавание, шум не фейкает). ⊙ отложено: live-источник (WAV/URL)
  + самообучение из звуковых причинных последовательностей. Дёшево (ухо готово), волновая алгебра закрыта.