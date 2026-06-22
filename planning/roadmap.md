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

- [~] **Волновая алгебра + рабочая память** (Igor 2026-06-22) — детали: [wave-algebra-handoff.md](wave-algebra-handoff.md).
  Сделано (с пробами): примитивы `superpose`/`bind`(FHRR)/`unbind`/`decode` (`03295c2`) · рабочая память =
  удерживаемый фазовый портрет `accrete_window` (`90c8674`/`243cb47`) · синтез метафор в дрейфе (`c330432`/
  `debc85a`) · завершённость цикла `cycle_completion` (962424, `d35b965`/`fdb4c47`) · сигнал успеха =
  собранность→тон (`2d8c0f1`) · flow-вопрос → ВОЛНА, embedder-EMA отмер (`899d122`) · активность↔mood
  «движение бодрит» (1046820, `1dfeaea`).
  ✅ **«Держит тему» — этаж абстракции ПОСТРОЕН** (Igor 2026-06-22 реврейм: «абстракция = сумма волн,
  разложенная как Фурье», НЕ вторая система — readout того же поля). Тема НЕ выходила nearest-overlap (MAX
  над одним узлом блюрит к ~0.5 на api); фикс = `belief_core.theme_fit` = field_resonance (резонанс со ВСЕМ
  held-полем = энергия Хопфилда z†Wz = Σλᵢ|vᵢ†z|²) ÷ собственная связность темы (substrate-relative, магич.
  абс. 0.5 → scale-free ratio). Царь-прогон: Меори-блок держится (0.00/0.23/0.29 где был вечный >0.5), Альдран
  осыпает (0.60). Пробы `schema_abstraction_probe` ✓ + char 15/15. Детали: [working-memory-schema-handoff.md].
  ⊙ **bounded WM (~4 слота) — orphan-fray ПРОБОВАЛИ, ОТКАТИЛИ**. ⚠ `дважды два` оказался ЧЕСТНЫМ мягким
  прыжком, НЕ багом (vs Meori 0.56⚡ / vs self-абстракт 0.34 — математика ~ абстр.рассуждение; форсить >0.5 =
  врать). orphan-fray дал отзывчивость (держит 47→6 на прыжке), но до 4–7 не дошёл (вход RAG k=64 доминирует) +
  польза не доказана на 14 ходах → откат по «verify перед тем как оставлять». Возвращаться с демо раздутия на
  ДЛИННОЙ сессии + intake-cap. НЕ гнаться за «дважды два». Детали: [working-memory-schema-handoff.md].
  ⊙ DA НЕ трогаем (phasic RPE) · spiral-волны (1049846) отложены · предсущ.: `scout_storm_probe` устарел
  (`scout.maybe_scout`); alien-gate починен (`f85c530`).

- [-] **Реальное радио — поток мира через ухо** (Igor 2026-06-22, отложено). Feeder `process/radio.py`
  (непрерывный поток в `feed_audio`, как mic WS) + проба `radio_probe` ✓ — парадигма ест реальный поток
  (сегментация из FLOW, различение тембра, узнавание, шум не фейкает). ⊙ отложено: live-источник (WAV/URL)
  + самообучение из звуковых причинных последовательностей. Дёшево (ухо готово); вернуться после волновой алгебры.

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

- [x] **Доделки эмерджентного вопроса / каденции — проверено** (2026-06-19; свёрнуто из удалённого
  `emergent-question`; реализовано в git: open_question, belief_core-причинность, резидентное self-ядро,
  `_self_estranged`-оторонность). Каденция ИЗМЕРЕНА (`cadence_probe` live api): **НЕ flood** (young 0/10,
  adult 1/10 на реальном скрипте) — устаревшая «flood»-тревога в `voice_fresh_question` снята. ⊙ Хвосты
  (не блокеры основного): #4 — вопрос из ДЕЙСТВИЯ+felt **ЗАБЛОКИРОВАН** (нет канала «действия пользователя»
  → ждёт «дешёвых связей с реальностью» = системные события) · flow-линия слаба на api-embedder (ограничение
  embedder, causal несёт — не баг) · predict-точность на малом/смешанном окне (настройка) · единая ось «как
  часто субстрат сам инициирует» · `dialogue_regression` Part 2 baseline (опц., LLM поднят).

- [x] **UI/полировка сознания — проверено** (2026-06-19; свёрнуто из удалённого `meta-consciousness`,
  ядро закрыто 2026-06-14 → `../docs/consciousness-spectrum.md`). Чипы «форма» + «фокус» на hero — **УЖЕ
  СДЕЛАНЫ** (`metrics.renderFocus` → `#focus-chip`, рендерится в `substrate.js`; значимая форма amber,
  тихо на diffuse — пометка устарела). ⊙ Остаётся не доделка, а открытые ВОПРОСЫ: спектр низко-clarity
  состояний (нужны ли явные наблюдаемые режимы угасания; наркоз by design нет) · self-core в UI (впекётся
  сам — наблюдать).

