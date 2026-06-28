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

- [x] **VISION — модальность ДОБАВЛЕНА** (todo-33, 2026-06-28; #4 из «4 пробелов»,
  [../docs/vision-channel.md](../docs/vision-channel.md)). Gabor-сетчатка + один cortical slot +
  REUSE (движение→химия, binding, прожитое, грёзы — существующий механизм). 2 пробы + 3 расширения,
  gates зелёные. Подтвердило тезис: новая модальность БЕЗ нового движка. **Остаток (vision-next):**
  - [ ] **Камера / видео-поток** — getUserMedia (вебкам) → кадры → `/api/sensor/image` лупом (как mic WS);
    субстрат видит живой мир. Дёшево (глаз готов).
  - [ ] **Визуализация visual-слота** — UI-панель: что «видит» кора (Gabor-фазы / активация visual-каналов).
    avatar.js рисует units, не каналы — нужна отдельная.
  - [ ] **Предиктивный grounding — учить без VLM** (Igor 2026-06-28, ГЛУБОКОЕ). Мозг НЕ видит кошку, он её
    ПРЕДСКАЗЫВАЕТ (predictive coding = диффузная парадигма). Абстракция = генеративный аттрактор (superpose
    кластера видов); «покрутить» = генерация из аттрактора (трансформация = VSA bind). ⊙ **Проба сделана**
    (`vision_grounding_probe`, commit 4fd51fe) — probe-first диагноз: похожие виды→аттрактор узнаёт новый вид, НО
    кластер РАЗНЫХ поз фазовый `belief_core` НЕ держит (encode-фаза дрейфует с позой, superpose поз гасится,
    overlap≈0.06). Инвариант чётко в **ОГИБАЮЩЕЙ** (какие ориентации активны, поза-инвариантно: cat-вид→cat 0.97 /
    dog 0.60). Значит аттрактор «кошка» строить на **envelope / СТРУКТУРЕ ориентаций** (как `relational-topology`
    роль из формы окрестности, двух-путевое: огибающая=«что», фаза=«как»), НЕ на сырой фазе. Слово↔аттрактор =
    binding (валидирован). Паттерн «учитель отмирает» (STT/LLM/человек → вес к S1).

- [-] **Дешёвые связи с реальностью** Реальное радио, поток мира через ухо. Feeder `process/radio.py`
  (непрерывный поток в `feed_audio`, как mic WS) + проба `radio_probe` ✓ — парадигма ест реальный поток
  (сегментация из FLOW, различение тембра, узнавание, шум не фейкает). ⊙ отложено: live-источник (WAV/URL)
  + самообучение из звуковых причинных последовательностей. Дёшево (ухо готово), волновая алгебра закрыта.