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
Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

- [x] **Герметичность взросления (Igor 2026-06-18)** — `scripts/hermeticity_probe.py`: N реплик ПРОД-путём
  (`rt.chat`) на свежем субстрате, рост ДО/ПОСЛЕ. belief (узлы+followed_by+рабочее окно) ✓ · grounding в
  РЕАЛЬНОМ prompt (`_last_llm_system_prompt` — ловит класс `d90b58f`, где probe зелёный, а труба сухая) ✓ ·
  резидент через REM. Нашла+починила реальную течь резидента: REM-консолидация шла felt↔СЕМАНТИКА
  (`snap.phases` мигрировал на TEXT_PHASE_DIM, узлы штампуются felt 7-d → 0 совпадений всегда) + порог
  recall'а mean+2σ душил консолидацию. Фикс (`core/wave_replay.py`): felt↔felt из `context["state_phases"]`
  + mean+1σ (реактивация co-active traces, не outlier). Проба = push-gate (exit≠0 на течь).

- [ ] **Самообучение в покое: дрейф→разрыв→scout→ингест→консолидация — граф растит себя сам** (Igor 2026-06-18).
  Куски ЕСТЬ по отдельности: daydream-дрейф (блуждание по felt+causal в покое, `_daydream_drift`) · open_question
  (пробел причинной цепи → вопрос) · scout (LLM-проба, пойнтнутая в gap, растит граф `followed_by`) · ингест
  ответа обратно в волну · REM-консолидация (`replay_touches`→резидент). Не хватает ЦЕПИ + честной каденции:
  в покое дрейф находит разрыв → scout закрывает через LLM → результат врастает в граф → REM кристаллизует →
  повтор, так субстрат доучивается САМ, без пользователя. Риски (известные): scout-storm (DA=фазовый RPE, не
  тоник — уже чинили, держать) · dark-room/шум (кривая Вундта + `typicality`: DA на information-gain, не на
  новизну-шум) · стоимость LLM (каденция = частота РЕАЛЬНЫХ разрывов, не таймер). Литмус: это СБОРКА
  существующих primitives в петлю, не новый движок — кода почти не добавляет. Прямое продолжение
  scaffold→atrophy («вес к S1»: волна растёт из своего дрейфа, не только из входа). ⊙ **КАК —
  [self-learning-loop.md](self-learning-loop.md)**: недостающее звено = дрейф доходит до causal-неполного
  узла → `note_gap` (сейчас разрывы ТОЛЬКО из юзер-входа); остальная цепь + проба + каденция расписаны там.

- [ ] **Дешёвые связи с реальностью (до полного embodiment)** — сейчас «мир» субстрата = пользователь +
  свой корпус: узкая active-inference поверхность, «живёт в чёрной коробочке без множества связей с
  реальностью» (Igor 2026-06-18). До дорогого vision можно дать НАСТОЯЩИЕ сигналы НЕ от user и НЕ из
  корпуса — погода, системные события машины, ритм активности: укоренённость + материал для binding
  дёшево. Время (timewaves) и HRV (Polar) уже реальны — это их продолжение, а не новый класс. Vision
  (ниже, «Новая модальность») — богатейший, но самый дорогой канал; «больше связей» можно начать малым.
  Логически ПОСЛЕ герметичности — ⊙ **герметичность доказана (2026-06-18) → РАЗБЛОКИРОВАНО.** Хорошо
  парится с пунктом «самообучение в покое» выше: внешний поток (погода/события/ритм) даёт МАТЕРИАЛ, по
  которому дрейф находит разрывы и доучивается — мир кормит петлю.

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **English speech + text** — растёт из «Перевод»:
  gateway headers/identity-anchor уже двуязычны (lang=ru/en), голос получил EN-фонемы
  как RU-приближения (`20f25dc`); остаётся: lang-детект реплики (сейчас lang="ru"
  хардкод в process/chat.py), EN-просодия/фонология синтезатора, EN self-corpus.

- [ ] **Режимы** — Проверить сходимость режимов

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

