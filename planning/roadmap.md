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
Pick by appetite. `[ ]` open · `[-]` deferred. **Только ОТКРЫТОЕ** — сделанное живёт в git + хэндоффах, не здесь.

- [ ] **ПОКАЗ-ПАКЕТ** (Igor готовит показ; кода ~0) — прогрев школой (`lights=[]`→таймерные→город) → СНАПШОТ
  прогретого субстрата (bundle, `auto_load`) → репетиция на сиде realtime+зритель. Нарратив = ДУГА обучения
  (холодный старт рядом с прогретым > безупречный круг). Драматургия мира (плотность светофоров/встречки) = ручки.

- [ ] **Перевод → English** — термины/промпты/интерфейс на EN; lang-детект реплики (сейчас `lang="ru"` хардкод в
  `process/chat.py`), EN-просодия синтезатора, EN self-corpus.

- [ ] **Выученный слух (STT-учитель отмирает)** — следующий слой: кортекс STDP связывает акустику↔смысл → узнавание
  слов ЭМЕРДЖИРУЕТ, STT отвыкается (тот же «вес к S1»). Дизайн: [learned-hearing.md](learned-hearing.md).

- [ ] **Зрение — БОГАЧЕ ВХОД** (перц.органы + форма⊕цвет + композициональность + «учитель отмирает» построены):
  сим рендерит ПЛОСКО и недогружает форму/hazard — **текстура** (surface skin/gloss), устойчивое различение МНОГИХ
  типов, семантика опасностей — все упираются в вход, не в код. Нужны реальные силуэты / варьированнее сим-формы /
  живая камера (стерео ниже). Дизайн: [learned-vision.md](learned-vision.md).

- [ ] **Зрение — частотные режимы** (ревью #3) — привязка слоёв к осцилляторам (gamma-binding / beta-topdown /
  theta-саккада). Функции есть (bind, внутр.глаз, саккады) грубо разнесены по магно/парво; точные полосы похоже
  метафора, НЕ измерено — probe-first + Igor-направление (класс, где легко притащить фичу). [[project_frequency_architecture_20260705]].

- [-] **Радио / live-источник** — `process/radio.py` готов; отложено: live WAV/URL + самообучение из звуковых
  причинных последовательностей. Дёшево, волновая алгебра закрыта.

- [ ] **Стерео на ФИЗ. камерах** (цепь `_disparity`→поле доказана на сим-«2 глазах»). Остаток: (1) РЕКТИФИКАЦИЯ+
  КАЛИБРОВКА (`cv2.stereoRectify`) + max_disp под реальный масштаб; (2) depth/поле на живой паре; (3) Python-захват
  прямо в `feed_video_frame`. Камера = SIDE-BY-SIDE: явно широкий режим (`cap.set(WIDTH,1280)`) + сплит L|R.
  Скрипт: scratchpad/probe_cam_modes.py (сессия eebcb6af). **Разблокирует: воксель · стекло/окклюзия · маршрут.**

- [ ] **ВОКСЕЛЬНОЕ ПОЛЕ** manipulation-масштаба — (x,y,z) от стерео-глубины, эйконал 3D, цель = точка досягания
  («рука между колонкой и монитором — щель есть»); ЖДЁТ ректиф. стерео-камеры; первая сцена = стол Igor.

- [ ] **Консолидация узнавания на покое** — уплотнить разброс команд точки трекера в репрезентанта (NREM
  `consolidate.py` уплотняет ПАМЯТЬ-узлы — это ОТДЕЛЬНЫЙ орган; трекер-команды — свой).

- [ ] **Длинный free-run** (30-60 мин, прогретый снапшот) — деградации нет? хички редки и восстанавливаются?
  (пересекается с прогревом показ-пакета).

- [ ] **CARLA — тело под город** (`process/carla_host`, Town10 работает). Остаток: латеральная линейка hw под полосы ·
  спавн на проезжей части (waypoint map API) · парво в городе 2-5Гц · **reverse rear-камера** (манёвр построен+через
  ring; CARLA слушает `C_REVERSE`, движение есть, timer в fallback — остаток ТОЛЬКО реальная rear-камера над shm,
  чтобы backing был ВИДИМ) · стоп-линия красного как учитель · curriculum городами. numpy-мир = probe-fixture.

- [ ] **Пространство — память МАРШРУТА (allocentric)** — короткая форма (перманентность ~2.5с) есть; полная «я тут
  ездил — за поворотом дорога» требует аллоцентрической карты с loop closure. Кандидат: place-attractors belief_core
  (эпизод узла трека) × grid-фазы; probe-first: узнаёт ли субстрат «то же место» на 2-м круге БЕЗ координат (вид +
  followed_by). ⊙ Мелочь: `SpatialMap.relation` декодирует «что где», но 0 UI-callers — дочитать в UI/chat.
