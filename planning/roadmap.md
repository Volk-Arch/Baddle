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

- [ ] **Пространственное мышление — та же волна в 2D, ОДНО ЦЕЛОЕ со зрением** (Igor 2026-06-29; probe `spatial_probe`).
  Зрение и пространство неразделимы: зрение даёт «где» (саккадные позиции), пространство = карта/направления/навигация,
  и они ПЕТЛЯ (зрение строит карту → карта ведёт глаз + предсказывает что за углом). Probe-first отделил:
  - **навигация = REUSE** — `belief_core` place-attractors + followed_by → маршрут спредингом (диван→дверь→кухня, без прямого ребра);
  - **метрика/направление = НОВОЕ, grid-cell решётка** — позиция → фазы нескольких волновых векторов (oscillatory interference),
    «справа/ближе» декодируется из фаз БЕЗ координат (PASS). Один адаптер, как `phase_visual` для зрения;
  - чата «gradient на belief_core» = НАПРИДУМАНО (случайные фазы концептов не пространственны — FAIL);
  - **связь зрение→пространство ПРОБИТА** — саккадные позиции сцены → grid → «клубок СПРАВА от кошки, миска СЛЕВА» из
    фовеальных фиксаций БЕЗ координат (реальное milk-видео). Зрение СТРОИТ карту сцены, grid читает пространство;
  - mental rotation (§9 кольцо) + топология (центр/периферия = «внутри/снаружи/вокруг») + phase_memory (трекинг) уже есть.
  **Все кусочки ПРОБИТЫ — готово к сборке:** grid-адаптер (позиция→фаза) + связь саккадные pos → grid (зрение кормит
  пространство) + path integration (движение = сдвиг grid-фаз). Места = концепт (belief_core) @ позиция (grid) — два слоя
  одной волны. POV-демо тестирует обоих.

- [ ] **Выученный слух — baddle учится слышать СЛОВА (STT = учитель, который отмирает)** —
  голос↔голос уже замкнут (Piper out + `listen_reply` in, 2026-06-15), но baddle слышит голос
  как ТЕМБР, не декодирует смысл слов. Следующий слой: STT транскрибирует → кортекс (STDP)
  связывает акустику↔смысл → узнавание на слух ЭМЕРДЖИРУЕТ, STT отвыкается (fallback для
  незнакомого) — тот же паттерн «вес к S1», что у LLM-учителя семантики. Полный дизайн +
  честные трудности + порядок обучения: [learned-hearing.md](learned-hearing.md).

- [x] **VISION — глаз ЦЕЛИКОМ ВОЛНОВОЙ** (todo-33, 2026-06-28; [../docs/vision-channel.md](../docs/vision-channel.md);
  детали [[project-vision-wave-20260628]]). Магно (Gabor = движение/присутствие/слот/салиентность) · парво (цвет
  `phase_chromatic` + DINOv2-вентральный `visual_ventral` = категория) · саккады (`saccade.py`, top-down фовеация) ·
  **ВОЛНОВОЕ узнавание** (`vision_concepts` = `belief_core` фазовый резонанс, не cos) · петля (узнал → семантика + felt) ·
  **active inference на ВОЛНЕ** (followed_by видов = `plant_edge`, без графа). DINOv2 = эмбеддер как nomic (вес узнавания
  в S1). Узнавание/мир концепта — из ТЕКСТА (видео заземляет визуал на известный концепт). Пробито на реальных видео,
  gates зелёные. **Остаток (vision-next):**

  ⊙ **ЦЕЛЕВОЕ ДЕМО (Igor, давнее):** POV-видео от 1 лица — идёшь с другом, разговор, субстрат узнаёт ДРУГА и ЗДАНИЯ;
  у угла внезапно из-за стены ВЫЛЕТАЕТ велосипедист → prediction error взлетает → ФОКУС прыгает на него. Собирает ВСЁ:
  непрерывное предиктивное зрение + active inference (рвущийся прогноз) + фокус-как-громкая-волна + looming-startle +
  узнавание + петля. Это эталон, к которому идёт vision-next.

  - [ ] **Фокус = громкая волна** — что из видимого занимает «внутреннее пространство размышлений» = доминирующая
    АМПЛИТУДА поля (что громче кричит). `superpose` уже даёт амплитуду forcing; `held_portrait` / ignition / `q_factor`
    держат доминирующий паттерн. Prediction error / looming / салиентность поднимают амплитуду концепта → он КРАДЁТ
    фокус (велосипедист громче разговора с другом). prediction error → амплитуда → фокус, одним механизмом, без
    отдельного «детектора важного».
  - [ ] **Волновая вентральная иерархия** — фазовые слои V1→V2→V4→IT вместо ViT = полное отмирание DINOv2 (свой глаз). Дальний путь.
  - [ ] **Калибровка саккад** — n_fixations / IOR (76→85%, иногда упускает объект в сцене).
  - [ ] **DINOv2 на CPU медленный** — для видео-потока нужен GPU или кэш фовеа.
  - [ ] **Вентральный признак в кортикальный слот** — сейчас только узнавание (не в кору для STDP).
  - [ ] **Непрерывное предиктивное зрение (поток, не кадры)** — цикл active inference: предсказали → новый кадр →
    сравнили с ожиданием → ошибка предсказания → скорректировали прогноз → … Сейчас `feed_image` дискретен (prev-кадр =
    наивное предсказание). Зрение должно стать ПОТОКОМ: генеративный аттрактор рисует ожидаемый следующий кадр, сенсор
    лишь правит расхождение. Без этого active inference зрения неполон — ему нужно различение ДВИЖЕНИЯ во времени.
  - [ ] **Окна интеграции — реакция vs глубина (= магно/парво во времени)** — 200мс это НЕ задержка вычисления, а ОКНО
    ИНТЕГРАЦИИ восприятия. Короткое (кошка ~50мс): ловит быстрое мелкое движение, экстренная реакция, но ТЕРЯЕТ
    масштабные/медленные изменения (не успевают накопиться). Длинное (человек 200-300мс): копит не-экстренные изменения →
    оценивает более серьёзные сдвиги → глубже мышление. Это и есть магно (короткое окно, startle на быстром) ⊕ парво
    (длинное, накопление → осознание). Сейчас `feed_image` одно-кадровый — нет разных окон, startle и осознание в одном такте.
  - [ ] **Врождённые / сильные паттерны** — лица (FFA), looming (приближение), угрозы как РЕЗИДЕНТНЫЕ аттракторы магно-
    потока: startle ДО узнавания, с рождения (§5 исходного дизайна `InnatePatternResonator`). Сейчас узнаётся только выученное.
  - [ ] **Внутреннее визуальное мышление видимым** — показывать образы/грёзы субстрата (§6 visual daydream): что он
    «рисует» внутренне (воображённый следующий кадр, всплывший визуальный эпизод), не только что видит на входе.
  - [ ] **Камера / видео-поток** (getUserMedia → endpoint лупом, как mic) · **UI-виз visual-слота** (что «видит» кора).

- [-] **Дешёвые связи с реальностью** Реальное радио, поток мира через ухо. Feeder `process/radio.py`
  (непрерывный поток в `feed_audio`, как mic WS) + проба `radio_probe` ✓ — парадигма ест реальный поток
  (сегментация из FLOW, различение тембра, узнавание, шум не фейкает). ⊙ отложено: live-источник (WAV/URL)
  + самообучение из звуковых причинных последовательностей. Дёшево (ухо готово), волновая алгебра закрыта.