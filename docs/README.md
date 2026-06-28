# Baddle — документация

Baddle — непрерывно **живущий** вычислительный субстрат (волны Курамото +
нейрохимия как SDE), к которому LLM подключена как **орган языка**. Не чат-бот и не
«RAG поверх LLM». Документы по категориям; код намеренно не дублируем (устаревает —
читай код).

## Начни отсюда

- **[principles.md](principles.md)** — ПРИНЦИПЫ проекта: литмус (эмерджентное = меньше
  кода, не больше), honest-by-construction (компонент засчитывается, если он в субстрате, а
  не в словах LLM), falsifiability, архитектура (3–4 системы), парадигма, процесс. Главные
  правила, по которым всё строится.
- **[how-baddle-works.md](how-baddle-works.md)** — как всё устроено, целиком, без
  кода (RU). Главный обзор: две системы + мост, фазовое пространство + химия, три
  органа памяти, цикл реплики, agency, эпистемический драйв, daydream, родство с
  трансформерами, «прожитое».
- **[baddle-position-paper.md](baddle-position-paper.ru.md)** — формальный position
  paper (EN): «Language as a peripheral organ of a living substrate», с
  фальсифицируемыми утверждениями.

## Концепции

- **[cone.md](cone.md)** — Байесовский конус: геометрия + темп мышления, пять
  операций, ошибка предсказания как двигатель, замкнутый контур конус→оптика.
- **[concepts.md](concepts.md)** — концепт-хаб: конус (кратко) · режимы мышления ·
  ритм дивергенция/конвергенция · нагрузка (Power) · аналогия-камертон · индекс
  хрупкости · спектр организма (6 декад) · assertiveness (ручка характера).
- **[belief-causality.ru.md](belief-causality.ru.md)** — волновой неокортекс целиком:
  концепт = фазовый аттрактор · мысль = суперпозиция (`superpose`/`bind`) · проход
  причины←/следствия→ по `W_asym` · незавершённость цепи **рождает вопрос**.
- **[universe-as-git.md](universe-as-git.md)** — ритм дивергенция↔конвергенция как
  фундамент (collapse = commit).
- **[paradigm.md](paradigm.md)** — принципы Baddle + словарь резонанса (единое
  поле, конус-резонатор, прогностическая ошибка = разность фаз, ВНС-несущая,
  нейрохимия-параметры) · **[wave-paradigm.md](wave-paradigm.md)** ·
  **[wave-engine.md](wave-engine.md)** — companion-парадигма + wave-движок.
- **[consciousness-spectrum.md](consciousness-spectrum.md)** — сознание как спектр
  компонентов (arousal → autonoetic → мета): кто их имеет (человек / животные /
  растения) и где в нём Baddle (структурно vs вербально + gaps).

## Теория (FEP / диффузия)

- **[diffusion-paradigm.md](diffusion-paradigm.ru.md)** — субтрактивная диффузия: химия
  как Langevin-SDE, память = выученные ядра ингибиции.
- **[fep-subtractive-derivation.md](fep-subtractive-derivation.ru.md)** — формальный
  вывод FEP→субтрактивная диффузия + предсказания P1–P9.
- **[substrate-now.md](substrate-now.ru.md)** — «что субстрат есть» после диффузионного
  переписывания.

## Устройство V2 (карты)

- **[substrate-map.md](substrate-map.ru.md)** — структурная карта V2 в одном месте:
  роли + пайплайн (вход→волна→LLM→волна) · петли вход→состояние→выход→feedback ·
  наблюдаемые каналы (домены snapshot, эмиссии, SSE, endpoints).
- **[wave-recall-flow.md](wave-recall-flow.md)** — трасса реплики через wave-recall.
- **[encoders-pipeline.md](encoders-pipeline.ru.md)** — кодировщики (форма vs
  семантика) + фонемный кортикальный канал (текст + аудио → улитка).
- **[substrate-autonomous-life.md](substrate-autonomous-life.md)** — автономный дрейф
  химии без пользователя.
- **[tsar-dialogue.md](tsar-dialogue.md)** — мастер-диалог: один сквозной прогон через все
  способности (самоконцепт / причина→следствие / границы мира / чем занимался / провенанс /
  felt-дрейф) с аннотациями «что демонстрирует» (`scripts/tsar_dialogue.py`).
- **[architecture-qa.md](architecture-qa.md)** — Q&A по механике субстрата (ответы из кода на
  вопросы внешнего рецензента: паджинг RAM↔граф · hub-волна · конфликт цепей · REM · ферментация).

## Позиционирование / эссе

- **[positioning.md](positioning.md)** — «огонь и очаг» (AGI vs AHI) +
  companion-framing (метрики описывают субстрат, не пользователя).
- **[protocol-vs-app.md](protocol-vs-app.md)** — протокол-видение vs app.
- **[coherence-article.md](coherence-article.md)** — Habr-статья: когерентность ×
  distinctness.
- **[can-baddle-develop-depression.md](can-baddle-develop-depression.md)** —
  клинические режимы как эмерджентные.
