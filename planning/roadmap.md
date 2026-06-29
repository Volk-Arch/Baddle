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

- [-] **Дешёвые связи с реальностью** Реальное радио, поток мира через ухо. Feeder `process/radio.py`
  (непрерывный поток в `feed_audio`, как mic WS) + проба `radio_probe` ✓ — парадигма ест реальный поток
  (сегментация из FLOW, различение тембра, узнавание, шум не фейкает). ⊙ отложено: live-источник (WAV/URL)
  + самообучение из звуковых причинных последовательностей. Дёшево (ухо готово), волновая алгебра закрыта.

- [x] **Пространственное мышление — та же волна в 2D, ОДНО ЦЕЛОЕ со зрением** (Igor 2026-06-29;
  [../docs/spatial-cognition.md](../docs/spatial-cognition.md); детали [[project-vision-wave-20260628]]).
  Зрение и пространство — одно поле: зрение строит карту (саккадные позиции → grid), карта ведёт глаз. ПОСТРОЕНО:
  **навигация** (`belief_core` place-attractors + followed_by → маршрут спредингом `vision_concepts.route`) ·
  **метрика** (grid-cell решётка `phase_grid`, позиция→фаза, «справа/ближе» из фаз без координат) · **зрение→карта**
  (`feed_visual_field` → `_spatial.place`, milk: «клубок справа от кошки, миска слева») · **path integration**
  (`VideoStream` egomotion phase-correlation → grid shift, мир-стабильно, дрейф 0.001) · mental rotation (§9) + топология
  уже были. Чата «gradient на belief_core» отброшен (probe: случайные фазы не пространственны). `spatial_probe`, gates зелёные.
  **Остаток:** POV-демо (друг + здания + велосипедист — собирает зрение + пространство + предсказание + фокус в одну сцену) ·
  вертикаль grid (горизонталь точна, вертикаль маргинальна, когда объекты на одной высоте).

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

  - [x] **Фокус = громкая волна** — ПОСТРОЕНО (`VideoStream._focus`): фокус = доминирующая АМПЛИТУДА = узнаваемость +
    boost для НЕОЖИДАННОГО (prediction-error). milk: ожидая кошку, неожиданный клубок громче (0.76+0.5 > 0.93) → КРАДЁТ
    фокус. PE → амплитуда → фокус, без отдельного «детектора важного». Велосипедист громче знакомого друга.
  - [ ] **Волновая вентральная иерархия** — фазовые слои V1→V2→V4→IT вместо ViT = полное отмирание DINOv2 (свой глаз). Дальний путь.
  - [ ] **Калибровка саккад** — n_fixations / IOR (76→85%, иногда упускает объект в сцене).
  - [ ] **DINOv2 на CPU медленный** — для видео-потока нужен GPU или кэш фовеа.
  - [-] **Вентральный признак в кортикальный слот** — probe-НЕГАТИВ (2026-06-29): кортикальный STDP-резонатор различает
    ОРТОГОНАЛЬНЫЕ паттерны, а DINOv2-классы близки (кошка~собака cos 0.62) → кора их СЛИВАЕТ (binding fails). Узнавание
    (`belief_core`, substrate-relative) их различает — мост-через-узнавание лучше. Сырой вентраль-в-кору не оправдан. НЕ строить.
  - [x] **Непрерывное предиктивное зрение (поток)** — ПОСТРОЕНО (`process/video.VideoStream`): цикл предсказали → кадр →
    ошибка → коррекция. catdogs: PE→0 на предсказуемом, взлёт на склейке, фокус смещается. followed_by ВРЕМЕННОЙ (поток),
    не саккадный (тот пространственный → grid; вынесен из `feed_image`).
  - [x] **Окна интеграции — реакция vs глубина (= магно/парво во времени)** — ПОСТРОЕНО: магно = кадр (~50мс, движение/
    startle сразу), парво = окно (~200мс `parvo_window`, узнавание накапливается, осознание устойчиво и ОТСТАЁТ). catdogs:
    магно «собака» #72 (startle), парво осознал #76 — «вздрогнул раньше, чем понял». 200мс = окно интеграции, не CPU.
  - [x] **looming** ПОСТРОЕН (`VideoStream._looming` — радиальное расширение, без cv2; приближение → магно-startle NE ДО
    узнавания; catdogs 0.08 без ложных). ⊙ **Лица FFA — probe-НЕГАТИВ** (11 проб): low-level детектор лица = парейдолия на
    реальном фоне (брусчатка/кирпич/окна бьют лицо ЛЮБЫМ признаком), снят `_face_score`. Лицо как категория — выученным
    узнаванием поверх трекаемого объекта, не врождённым шаблоном.
  - [x] **Объект — отделение движением + ТРЕКИНГ** ПОСТРОЕНО: `_temporal_activity` (объект выпадает по своей временно́й
    дисперсии, фон неподвижен) + egomotion-компенсация (`_egomotion` сдвиг ⊕ `_global_scale` expansion для forward-motion) +
    `ObjectTracker` (riding-аттрактор на `belief_core`). Идентичность через поворот = НЕПРЕРЫВНОСТЬ трекинга, не узнавание
    класса (riding держит анфас→спина 25/25; признак — волновой Gabor `encode_local`, без DINOv2). Узнавание «кто» — вторично.
  - [ ] **Внутреннее визуальное мышление видимым** — показывать образы/грёзы субстрата (§6 visual daydream): что он
    «рисует» внутренне (воображённый следующий кадр, всплывший визуальный эпизод), не только что видит на входе.
  - [ ] **Камера / видео-поток** (getUserMedia → endpoint лупом, как mic) · **UI-виз visual-слота** (что «видит» кора).