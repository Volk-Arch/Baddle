# Baddle docs — путеводитель (V2)

> **Baddle** — непрерывно живущий волновой/нейрохимический **СУБСТРАТ** (S1), к
> которому LLM (S2) подключена как языковая способность. Субстрат тикает ~5 Гц
> всегда, даже без пользователя: настроение, циркадные ритмы, усталость,
> идентичность, собственная память. Код: `core/` · `process/` · `memory/` ·
> `runtime.py`.
>
> Историческая **V1-парадигма (РГК)** — в [`v1/`](v1/) (код архивирован в `v1/`
> на корне репо). Она описывает *удалённый* субстрат; для V2 не актуальна.

---

## В 5 минут

Читай **[how-baddle-works.md](how-baddle-works.md)** — самодостаточное объяснение
всей архитектуры (9 разделов: две системы + мост, фазовое пространство, 3 органа
памяти, цикл реплики, agency, эпистемический драйв, тон-vs-голос). Формальная
версия для публикации (EN) — **[baddle-position-paper.md](baddle-position-paper.md)**.

**Три концепции:**

1. **S1 (субстрат) — S2 (LLM) — мост.** S1 — непрерывный эмерджентный процесс;
   поведение (исследовать, вспоминать, реагировать) = ФАСЕТЫ его состояния, не
   модули. S2 всегда формулирует словами. Мост: вход → S1 (оценка + recall) → S2
   (вербализует, заземляясь в recall) → результат ингестится обратно в S1. **S1
   решает ЧТО сказать, S2 — КАК.**
2. **Нейрохимия = ручки динамики SDE.** DA→gain · 5HT→hysteresis · NE→aperture ·
   ACh→plasticity · GABA→damping. «Настроение» — это позиция ручек, не ярлык.
   Состояние влияет на LLM через **оптику сэмплинга** (Q→temperature), не через
   промпт.
3. **Три органа памяти** (разные механизмы recall): гиппокамп `phase_memory`
   (фазовый резонанс) · неокортекс `graph` (cosine + Beta-постериоры) · кора
   `cortical_resonator` (STDP).

---

## Парадигма — что субстрат такое

| Doc | О чём |
|---|---|
| [paradigm.md](paradigm.md) | 3 принципа: единый источник (substrate) · видимость · LLM = self-narrator. *(заголовок про `sync_error`-прайм-директиву — устаревший V1-хвост, ждёт правки)* |
| [wave-paradigm.md](wave-paradigm.md) | волна-организм: слои 1–4, single-resonator companion-парадигма |
| [diffusion-paradigm.md](diffusion-paradigm.md) | субтрактивная diffusion-SDE, anti-attractor by construction |
| [fep-subtractive-derivation.md](fep-subtractive-derivation.md) | формальный вывод из Free Energy Principle |
| [substrate-now.md](substrate-now.md) | формальное описание текущего состояния субстрата |
| [baddle-as-resonator.md](baddle-as-resonator.md) | концептуальный обзор (резонатор под пользователя) *(местами V1-ссылки → v1/, ждёт правки)* |

## Карта системы — где что

| Doc | О чём |
|---|---|
| [role-map.md](role-map.md) | pipeline + **core stores → readers** (контракт данных) — начни отсюда по коду |
| [substrate-surface-map.md](substrate-surface-map.md) | inventory observable-каналов (19 доменов state, 9 видов эмиссий, SSE, UI, REST) |
| [substrate-architecture-loops.md](substrate-architecture-loops.md) | петли саморегуляции субстрата (input→state→output→feedback) |

## Механизмы V2

| Doc | О чём |
|---|---|
| [wave-recall-flow.md](wave-recall-flow.md) | цикл реплики chat: вход → фонема → кора → active inference → recall → ответ |
| [text-phoneme-channel.md](text-phoneme-channel.md) · [encoders-pipeline.md](encoders-pipeline.md) | фонемный путь текст/аудио · двойные энкодеры (форма + семантика) |
| [wave-engine.md](wave-engine.md) | parameter-free Kuramoto-резонатор |
| [substrate-autonomous-life.md](substrate-autonomous-life.md) | автономная базовая линия (циркад + ультрадиан + инфрадиан + энергия) |

## Рамка / позиционирование / феноменология

| Doc | О чём |
|---|---|
| [autonomy-framing.md](autonomy-framing.md) | метрики = ЕГО состояние, пуш юзера = вектор-сила |
| [protocol-vs-app.md](protocol-vs-app.md) · [positioning.md](positioning.md) | протокол vs приложение · AHI как когнитивный шлюз |
| [foundation.md](foundation.md) | origin story — зачем Baddle существует |
| [can-baddle-develop-depression.md](can-baddle-develop-depression.md) | клиническая феноменология: депрессивный бассейн из динамики |

---

## App-слой ⚠ живой код, но рамка V1

Эти docs описывают **работающий код** (задачи / capacity / HRV / DMN / эпизодическая
память / калибровка), но во **фреймворке V1** (`РГК` / `sync_error`-прайм-директива /
`src/`-пути / `distinct`). Субъект жив — рамку нужно обновить отдельным проходом
(внутренние ссылки на `v1/`-архив могут быть битыми):

- **Когнитивный / задачный:** [three-levels.md](three-levels.md) ·
  [task-tracker-design.md](task-tracker-design.md) · [closure-architecture.md](closure-architecture.md) ·
  [thinking-operations.md](thinking-operations.md) · [cone-design.md](cone-design.md) ·
  [tick-design.md](tick-design.md) · [horizon-design.md](horizon-design.md) ·
  [calibration.md](calibration.md)
- **Состояние / нагрузка:** [capacity-design.md](capacity-design.md) ·
  [hrv-design.md](hrv-design.md) · [neurochem-design.md](neurochem-design.md) ·
  [user-model-design.md](user-model-design.md) · [symbiosis-design.md](symbiosis-design.md) ·
  [power.md](power.md) · [world-model.md](world-model.md) · [resonance-model.md](resonance-model.md)
- **Память / фон:** [episodic-memory.md](episodic-memory.md) ·
  [dmn-scout-design.md](dmn-scout-design.md) · [action-memory-design.md](action-memory-design.md) ·
  [workspace.md](workspace.md) · [activity-log-design.md](activity-log-design.md) ·
  [alerts-and-cycles.md](alerts-and-cycles.md)
- **Обзорные / спеки:** [full-cycle.md](full-cycle.md) · [friston-loop.md](friston-loop.md) ·
  [synchronization.md](synchronization.md) · [continuous-substrate.md](continuous-substrate.md) ·
  [target-architecture.md](target-architecture.md) · [TECH_README.md](TECH_README.md) ·
  [resonance-prompt-preset.md](resonance-prompt-preset.md)

## Reference

- [ontology.md](ontology.md) — схемы data-форматов · [storage.md](storage.md) —
  физический layout `data/` + `graphs/` *(рамка V1, держи рядом при работе с данными)*
- [universe-as-git.md](universe-as-git.md) — divergence↔convergence как универсальный паттерн
- [examples/](../examples/) `ontology-v2-*` / `ontology-v3-*` — design-археология (онтология ↔ код)

## Планирование — [../planning/](../planning/)

[roadmap.md](../planning/roadmap.md) (что дальше + ⊙ THE LITMUS) ·
[breathing-mode.md](../planning/breathing-mode.md) · [sound-memory-design.md](../planning/sound-memory-design.md)

## Архив V1 — [v1/](v1/)

RGK-парадигма: [rgk-spec](v1/rgk-spec.md) · [architecture-rules](v1/architecture-rules.md)
(10 правил) · [nand-architecture](v1/nand-architecture.md) (`distinct()`) ·
[loop-engine](v1/loop-engine.md). Описывают удалённый субстрат V1 — историческая
ссылка, не актуально.

---

## Соглашения

- Все docs на русском. `inline code` = имя файла / функции / переменной из
  `core/` · `process/` · `memory/`.
- **Science-anchors** (Friston / FEP / Hebb / DMN / active inference /
  Yu-Dayan / Hasselmo / Aston-Jones) — это **load-bearing LLM-context** для
  быстрого re-boot сессии, не ornament. Не удалять.
- `docs/` описывают **реальность** (как код работает сейчас, без temporal language
  «после Phase X»); `planning/` — **намерения**. История — `git log` + `memory/`.
- **Сделал → удалил из planning → git помнит** (no done-diary). Дерево растёт как
  книга, а не как свалка.
