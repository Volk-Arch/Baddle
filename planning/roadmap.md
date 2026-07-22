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
| **Bridge**                   | input → S1 → S2 (**ВСЕГДА озвучивает**) → результат обратно в S1. **Sequential.** ⊙ **Авто-гейт «S1 отвечает САМ, без S2» — ОТВЕРГНУТ** (Igor 2026-07-14): научить волну СВЯЗНО говорить = отдельная тяжёлая задача, а LLM с богатым контекстом отсебятину не пишет — он **валидирует и озвучивает**. Язык = ОРГАН, не агент; выключать орган ради чистоты = регресс. Поэтому «вес к S1» — **НЕ про то, КТО говорит, а про то, ЧЬЁ содержание**: чем зрелее субстрат, тем больше ответа приходит из его собственного резонанса/памяти и тем меньше язык домысливает. (Это единственный смысл, в котором вес вообще может смещаться — и единственный, который стоит мерить.) |




## Tactical candidates

Pick by appetite. `[ ]` open · `[-]` deferred. **Только ОТКРЫТОЕ** — сделанное живёт в git + хэндоффах, не здесь.
Сгруппировано по ТИПУ работы.

### ⛰ Большие направления — можно строить сейчас

> ⊙⊙⊙ **Зрительный пункт ниже — читать [docs/vision-pipeline.ru.md](../docs/vision-pipeline.ru.md) ПЕРЕД
> тем как брать:** что стоит · ⊘ §7 что мерено-и-отвергнуто · порядок. Правило дня: прежде чем чинить
> механизм — спроси, в том ли он органе.

- [ ] **Пространственная КАРТА — остаток: ЧИТАТЕЛЬ для разговора + мелкое** (навигация ЗАКРЫТА — ведение сквозь поворот ·
  курс · скорость · замыкание; детали `docs/spatial-cognition.md` §9 + хэндофф [[project-place-completion-20260721]]).
  ⊗ **НЕ пере-пробовать:** cross-heading носители (novel-heading = 0% ВЕЗДЕ, предел ИНФОРМАЦИИ) · отолит ay/v для курса · моторные для скорости.

  ⊘ **(1) ЧИТАТЕЛЬ карты для РАЗГОВОРА** — карта построена, но субстрат из неё не ГОВОРИТ: «где я», «что вокруг», «я был
  там, когда случилось X». Место-как-узел-МЫШЛЕНИЯ (`vision-pipeline` §6, всё ещё открыт) + разворот карты/эпизодов в
  язык · S2. Отдельный тред от навигации — она есть, а чтения-в-разговор нет.

  ⊘ **(2) Мелкое:** КАТЕГОРИЯ сцены (РОД места: перекрёсток vs двор — несёт depth-геометрия +0.24σ, не вид; величина
  слабая) · относительные КООРДИНАТЫ между местами (граф связности = сукцессия-счёт намеренно) · РАСЩЕПЛЕНИЕ члена места
  во ВЛОЖЕННЫЙ объект (chunk-of-chunks механизм есть, нет потребителя) · много МАРШРУТОВ (топология пересекающихся путей).

- [ ] **Звук↔объект↔пространство** — звук + вид объекта СО-АКТИВНЫ → связь (тот же паттерн со-активности, how-baddle §8): «этот звук
  = эта машина». ⊙ ПОСЛЕ выученного слуха (нужны звук-концепты). Акустической локализации НЕТ (один микрофон, нет ITD/ILD) —
  «источник» = ВЫУЧЕННАЯ ассоциация звук↔концепт, не триангуляция.
  ⊙ **БАЗА (07-17):** абстракции заданы — звук-концепт = ЧАНК акустических черт (та же иерархия chunk-of-chunks).
  ⊙ **Сразу с правильным ДЕКОРРЕЛЯТОРОМ** (07-20): у кохлеарных черт та же болезнь, что была у текстуры и букв —
  плотно и градуально. Значит divisive-norm (вычесть бегущее среднее), НЕ разреживание: kWTA убивает градации,
  на которых живёт тонкое различение. Три режима и кому какой — `docs/vision-channel.md` §2septies.

- [ ] **Остаток чтения/рисования** (probe-first) — captcha на искажённом ТЕКСТЕ · связный ПРОПОРЦИОНАЛЬНЫЙ текст
  (сегментация касающихся букв — фронтир, OCR берёт seq-моделями) · буква→фонема СВОЯ (espeak-G2P отмирает).
  (Ядро дуги чтение·письмо·рисование + предиктивное чтение + объект-формы + AI-приор узнавания + резонанс-намерение —
  в git; наука `docs/vision-channel.md` §10/§10bis, хэндофф [[project-drawing-20260714]].)



### ▶ Показ / прогоны (НЕ разработка)

- [ ] **Показ-пакет + городская школа** (кода ~0) — прогрев школой (песочница `lights=[]`→таймерные→город carla10) →
  СНАПШОТ прогретого субстрата (bundle, `auto_load`) → репетиция на сиде realtime+зритель. Прогретый снапшот — это и
  ответ на городские клинчи холодного (единственный живой CARLA-остаток: policy-слой должен набить шишки ДО показа).
  Нарратив = ДУГА обучения (холодный старт рядом с прогретым). Драматургия мира (светофоры/встречка) = ручки.

- [ ] **Длинный free-run** (30-60 мин, прогретый снапшот) — деградации нет? хички редки и восстанавливаются?
  (пересекается с прогревом показ-пакета).

- [ ] **Зрение↔язык — физическая камера** — e2e ПРОГОН сделан на записи + живом LLM
  (`vision_language_e2e_probe`): клик-учит → visual-only различает → субстрат говорит; учитель = СЛОВО
  (DINO выкл), атрофирует. ⊘ Остаток = живая стерео-камера (глубина + UI-клик), код-путь тот же — подними
  `baddle-v2` :5001. ⚠ `lms load qwen/qwen3-8b` (пустой сервер → HTTP 400). [[project_vision_language_20260707]].

- [ ] **Слух — живой e2e с микрофона** — узнаватель слов (топ-даун DTW + talker-norm + WHO⊥WHAT) ПОСТРОЕН и верифицирован
  на ЗАПИСЯХ (record2/4), не на realtime-потоке. Остаток = ПРОГОН: поднять runtime + живой микрофон, говорить изолированные
  слова word-by-word, учитель атрофирует вживую на потоке (не на файлах). ⚠ 2-го живого рта нет — cross-voice мерян на
  synth-сдвиге; чтобы проверить по-настоящему, нужен второй говорящий. [[project-real-mouth-hearing-20260716]].

