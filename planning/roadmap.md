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

- [ ] **POV-демо** (давний эталон) — друг + здания + велосипедист из-за угла в одну сцену: looming-startle + PE→фокус +
  grid-позиция + узнавание + трекинг. Вся механика готова, нужно POV-видео.

- [ ] **Стерео-глубина → сегментация объектов** (бинокулярные камеры заказаны, ~2 нед) — главный связыватель объектов =
  ГЛУБИНА: объект = связная область КОГЕРЕНТНОЙ глубины (вращение НЕ дробит — поворот = одна глубина; грузовик кузов+
  кабина = одна глубина). ⊙ Шов УЖЕ ГОТОВ (`6566e08`): `process/video._segment_objects(frames, depth)` + `_depth_segments`
  — disparity → `VideoStream._depth_map` → чистые объекты, **callers НЕ меняются** (мин. переделка). Калибровать глубинную
  сегментацию НА стерео (не на плохой motion-глубине). Сейчас без стерео: continuation (#2) + узнавание (#1) связывают.

- [ ] **МОТОРНАЯ КОРА + симулятор** (следующий большой домен — ляжет на REUSE, как зрение за день; ⊙⊙ ТУТ baddle
  ЗАГОВОРИТ и покажет МОЩЬ) — НЕ новый движок, а новый СЛОТ в том же волновом поле: моторный слот (`phase_motor.py`,
  как visual/semantic) · проприоцепция тела/машины = расширение body-Kuramoto (машина как продолжение тела) ·
  действие=эмиссия (agency §5) · обратная связь=surprise · причинность=belief_core · обучение=STDP · симуляция=daydream ·
  осторожность=felt-binding (§11, «интуиция» из прожитого) · рефлексы=когерентность→прямой выход (как магно-startle).
  Вождение биологически-ЧЕСТНО в неопределённости (NE-джолт · ACh-learning · Hasselmo-гейт · novelty-скука · felt-интуиция ·
  Q-уверенность). Нужен ПРОСТОЙ СИМУЛЯТОР (2D-мир машин) → массовый опыт + daydream-проигрывание. Probe (`motor_probe`):
  near-miss → felt-след → при похожем паттерне felt↑ (осторожность). Синтез/обоснование: [vision-and-motor.md](../docs/vision-and-motor.md).

- [ ] **Предсказанный следующий вид (vision)** — вывести в UI «воображаю дальше: X» (active inference уже в `VideoStream`).
  [Вся vision-арка — фовеа-внимание (круглый saliency-фокус + pursuit), узнавание класса, волновой recall, daydream,
  depth-готовый шов сегментации — СДЕЛАНА (в git); синтез: [vision-and-motor.md](../docs/vision-and-motor.md).]

- [-] **Волновая вентральная иерархия** (фазовые слои V1→V2→V4→IT вместо ViT) — свой глаз, отмирание DINOv2. Дальний
  путь; для ВИДЕО DINOv2 уже не нужен (трекинг волновой), остаётся лишь узнавание КЛАССА на статике (а оно вторично).

- [-] **Радио / live-источник** — `process/radio.py` готов (поток в `feed_audio`, `radio_probe` ✓); отложено: live
  WAV/URL + самообучение из звуковых причинных последовательностей. Дёшево, волновая алгебра закрыта.

- [-] **Polish-мелочи** — калибровка саккад (n_fix/IOR 76→85%, иногда упускает объект) · вертикаль grid (точна по
  горизонтали, маргинальна когда объекты на одной высоте).