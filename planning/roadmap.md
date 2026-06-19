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

- [x] **Самообучение в покое: дрейф→разрыв→scout→ингест→консолидация — граф растит себя сам** (Igor 2026-06-19).
  В покое дрейф, дойдя до causal-неполного узла (`belief_core.causal_completion`, пробел ровно с одной стороны),
  находит СВОЙ разрыв (`_maybe_self_gap`) → scout закрывает → врастает в граф `followed_by` → REM. Предохранители
  substrate-relative: энергия (истощён не учится) · резкость края (mean+kσ своей истории) · форма; + дедуп.
  «Нет знаний у учителя» → разрыв оседает (dormant) без удара по настроению, и сам закрывается, если знание
  приходит позже. ⊙ **СХОДИМОСТЬ** (Igor: «не бесконечные вызовы; модель должна сойтись»): корень несходимости —
  разрыв рождался И из собственных домыслов (scout-листья) → фронтир убегал наружу (`convergence_probe` live:
  7→8). Фикс = source-гейт: разрыв об ОПЫТЕ, не о домысле → опыт конечен → фронтир сходится (новые разрывы/раунд
  2→0, scout атрофирует — scaffold→S1). Пробы: `self_learning_probe` (A–E push-gate) · `convergence_probe`
  (live qwen3-8b). Концепт в docs (how-baddle-works § «Сны наяву» + position-paper falsifiable).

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

- [ ] **Доделки эмерджентного вопроса / каденции** (свёрнуто из удалённого `emergent-question`, реализованное —
  в git: open_question, belief_core-причинность, резидентное self-ядро, `_self_estranged`-оторонность).
  Остаётся: #4 — вопрос из ДЕЙСТВИЯ+felt (не только текст/причинность; felt-стамп в `note_gap` есть —
  доделать) · flow-линия (`_input_breaks_flow`) слаба на api-embedder (фон ~0.72, плохая continuity —
  ограничение embedder, не баг) · predict-точность `belief_core` на малом/смешанном окне (середина цепи
  читается как край; острее на богатом графе — настройка, подтверждена в реактивации само-обучения) ·
  единая substrate-relative ось «как часто субстрат сам инициирует» (вопросы + проактивность, не таймеры) ·
  чистый прогон `dialogue_regression` Part 2 → baseline в `tsar-dialogue.md`.

- [ ] **UI/полировка сознания** (свёрнуто из удалённого `meta-consciousness`, ядро закрыто 2026-06-14 →
  `../docs/consciousness-spectrum.md`). Остаётся: чипы «форма мышления» (`consciousness.form`) + «фокус»
  (`consciousness.attention`) на hero-band (сейчас в popover) · спектр низко-clarity состояний — открытый
  вопрос, нужны ли явные наблюдаемые режимы угасания (наркоз by design нет — против непрерывности) ·
  self-core в UI (впекётся сам из частого self-опыта — наблюдать).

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

