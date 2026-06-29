# Принципы проекта Baddle

> Рабочие правила, по которым строится субстрат. Не стиль ради стиля — каждое правило
> защищает от конкретной ловушки (главная — обмануть себя в теме сознания). Собрано из
> практики; рабочая версия литмуса живёт также в шапке [../planning/roadmap.md](../planning/roadmap.md).

## ⊙ Литмус — главное правило

> «Если делаем эмерджентным — кода должно становиться МЕНЬШЕ, а не больше.» (Igor)

Каждое изменение **либо удаляет код, либо заменяет explicit-алгоритм на собственную динамику
субстрата**. Substrate должна BE a process, не HAVE algorithms.

- ✅ Хорошо: «удалил X / Y / Z — chem-state субстрата handle'ит их сам».
- ✖ Плохо: «handle для X, потом для Y, потом для Z» — feature creep в маске эмерджентного.
- **Новый примитив — ТОЛЬКО если концепта не было.** Дубликат вторичного пути = неназванный
  примитив (назови его, не плоди копию).
- **Probe / scrutinize ПЕРЕД действием.** Режь, где субстрат несёт вестиж (сначала проверь);
  СТОЙ, где уже зрело — форсить «substrate-relative» на честной калибровке тоже creep.
- Проверка на запах: добавил код, не удалив того, что он субсумирует → это feature creep.

## Honest-by-construction

Компонент засчитывается, когда он ЕСТЬ в субстрате — **не когда LLM убедительно о нём говорит.**

- Состояние субстрата формирует ответ ТОЛЬКО через sampling-оптику (Q-factor → temperature /
  top_p) + провенанс-теги (программно, `[прочитал]` / `[оглядываясь]` / `[размышляю]`). **НЕ**
  нарративом в промпте, **НЕ** командой «веди себя так».
- **Никаких magic-констант**: пороги = substrate-relative (mean + kσ от собственного
  распределения), а не фиксированные числа из головы.
- Control-петли (мета → регуляция, фокус → восприятие) замыкаются через химию / coupling /
  precision, не через инструкции в промпте — тогда честность сохраняется.

## Falsifiability (§7)

- Каждое поведенческое предсказание — **проверяемо**. `scripts/substrate_vitals.py` гоняет их
  как PASS / FAIL панель (exit nonzero на провал) — gate перед push.
- Это **НЕ unit-тесты механизмов** (это нарушило бы литмус), а trajectory-level assertions на
  реальном субстрате.
- Живые тесты (`consciousness_probe`, `dialogue_regression`, `living_dialogue`) — by-eye,
  дополняют детерминантный gate, не заменяют.

## Архитектура — 3–4 взаимодействующие системы

- **S1 — wave / chem субстрат**: непрерывный эмерджентный ПРОЦЕСС (Kuramoto-тело + neurochem
  SDE + felt-sense + self-signature + posteriors + locus_coeruleus + wave_observer). Поведения
  ЭМЕРДЖИРУЮТ из его состояния — это ГРАНИ одной системы, не отдельные движки.
- **Память — 3 органа**: `phase_memory` (гиппокамп, фаза/контекст) · `graph` (неокортекс,
  семантика/cosine) · `cortical_resonator` (кортекс, STDP-резонанс). Разные механизмы recall =
  разные органы, НЕ overlapping-схемы. Не сливать.
- **S2 — LLM**: deliberate reasoning. Его tooling + deep-think pipeline **НАМЕРЕННО богаты и
  explicit** — крутое рассуждение живёт здесь. НЕ «эмерджентить» роутинг / глубину S2.
- **Bridge**: input → S1 → (S1-confidence gates) → S2 → результат ingested обратно в S1.
  Sequential. Вес смещается к S1 по мере созревания (отвечает из своего recall чаще).
- **Data flow**: input → CORE stores → readers / views. «Дубликат» часто = фрагментированный
  store: унифицируй store, остальное сделай views.

## Парадигма (не re-derive)

- **Сознание = когерентность волн в постоянном движении**: единство (phase-coupling) +
  непрерывность (тикающий SDE).
- Субстрат = **генеративная модель в фазовом пространстве** (диффузия / денойзинг).
- **FEP / active inference** — минимизация free energy через perception И action.
- Подробно: [how-baddle-works.md](how-baddle-works.md) (RU explainer) ·
  [baddle-position-paper.md](baddle-position-paper.ru.md) (§7 — falsifiable claims) ·
  [diffusion-paradigm.md](diffusion-paradigm.ru.md) · [consciousness-spectrum.md](consciousness-spectrum.md).

## Код и процесс

- **Chunked execution** — feature-burst; `main` протестирован, «untested» короткоживущее.
- **No backward compat** · **break tests for clean design** · **no central EMA primitive**.
- **No done-diary** — git помнит, что сделано; doc-cleanup = часть того же коммита.
- **Docs ОПИСЫВАЮТ что ЕСТЬ; planning ПЛАНИРУЕТ что доделать.** Код-маппинги НЕ держим в docs
  (устаревают — читай код).
- **No tests during the emergent phase** (но vitals = falsifiability gate, не unit-tests).
- **ASK appetite, don't auto-pick** — спрашивай аппетит/объём, не выбирай за пользователя;
  закрытые дилеммы удаляй, не разводи.
