# Baddle — документация

**Baddle** — непрерывно живущий вычислительный субстрат: тело из связанных осцилляторов
(волны Курамото) + нейрохимия как стохастическое поле (SDE), к которому LLM подключена как
**орган языка**, а не как «агент». Не чат-бот и не «RAG поверх LLM»: думает субстрат, LLM
озвучивает его состояние.

> Это путеводитель. Выбери **маршрут по роли** ниже — или иди по **слоям** (L0→L5) сверху
> вниз. Код каноничен; доки дрейфуют — при расхождении верь `core/` · `process/`.

---

## С чего начать — три маршрута

### 🎯 Руководитель / стратегия (~15 мин) — зачем это и почему не «ещё один AI-ассистент»
1. [positioning.md](positioning.md) — огонь (AGI) и очаг (AHI): почему один AGI < AGI + AHI.
2. [baddle-position-paper.ru.md](baddle-position-paper.ru.md) (тезис) — «язык как периферийный
   орган живого субстрата».
3. [tsar-dialogue.md](tsar-dialogue.md) — живой прогон: что субстрат реально умеет, и что в нём
   делает волна, а что — лишь формулирует LLM.

### 🛠 Тех-лид / архитектор (~60–90 мин) — как устроено целиком
1. [how-baddle-works.md](how-baddle-works.md) — вся архитектура, без кода (**позвоночник**).
2. [principles.md](principles.md) — литмус (эмерджентное = меньше кода) · honest-by-construction
   · 3–4 системы · фальсифицируемость.
3. Механизмы по нужде (L2): [active-inference.md](active-inference.md) ·
   [belief-causality.ru.md](belief-causality.ru.md) ·
   [cone.md](cone.md) · [relational-topology.md](relational-topology.md) ·
   [encoders-pipeline.ru.md](encoders-pipeline.ru.md) · [vision-channel.md](vision-channel.md) ·
   [consciousness-spectrum.md](consciousness-spectrum.md).
4. [substrate-map.ru.md](substrate-map.ru.md) — карта реализации: роли · 12 петель обратной
   связи · наблюдаемые поверхности (домены/эмиссии/SSE/endpoints).

### 🔬 Исследователь / due-diligence — формально и фальсифицируемо
1. [baddle-position-paper.ru.md](baddle-position-paper.ru.md) — тезис + фальсифицируемые
   предсказания + честные «чего НЕ заявляем».
2. [diffusion-paradigm.ru.md](diffusion-paradigm.ru.md) → [substrate-now.ru.md](substrate-now.ru.md)
   → [fep-subtractive-derivation.ru.md](fep-subtractive-derivation.ru.md) — субтрактивная
   диффузия: концепт → механизм → формальный вывод (FEP-эквивалентность).
3. [architecture-qa.md](architecture-qa.md) — ответы ИЗ КОДА на «трудные» вопросы рецензента
   (стабильность асимметричного Хопфилда, hub-сброс, runaway-предохранители, конфликт цепей).

---

## Карта по слоям

### L0 · Зачем (руководитель)
- **[positioning.md](positioning.md)** — огонь/очаг (AGI vs AHI) + companion-парадигма: метрики
  описывают СУБСТРАТ, не пользователя.
- **[baddle-position-paper.ru.md](baddle-position-paper.ru.md)** — публикуемый тезис; растворяет
  4 трудные проблемы агентных стеков физикой субстрата.

### L1 · Что и как (тех, целиком)
- **[how-baddle-works.md](how-baddle-works.md)** — обзор всей архитектуры без кода: две системы +
  мост, фазовое пространство + химия, три органа памяти, цикл реплики, agency, эпистемический
  драйв, daydream, родство с трансформерами.
- **[principles.md](principles.md)** — конституция проекта: литмус, honest-by-construction,
  фальсифицируемость, архитектура 3–4 систем.
- **[diffusion-paradigm.ru.md](diffusion-paradigm.ru.md)** — субтрактивная парадигма в 5
  упрощениях (+ честная рамка «реально vs желаемое»).

### L2 · Механизмы (тех, по нужде)
- **[belief-causality.ru.md](belief-causality.ru.md)** — волновой неокортекс: концепт = фазовый
  аттрактор · суперпозиция (`superpose`/`bind`) · проход причины←/следствия→ · незавершённость
  рождает вопрос.
- **[active-inference.md](active-inference.md)** — карта связанности: где предсказание ВЕДЁТ, а где
  лишь судит задним числом; где петля «действие→следствие→причина» замкнута. Три разных механизма,
  которые все зовутся «предсказанием», и четыре способа обмануть себя им.
- **[cone.md](cone.md)** — байесовский конус: геометрия + темп мышления, 5 операций,
  ошибка предсказания как двигатель, замыкание конус→оптика-LLM.
- **[relational-topology.md](relational-topology.md)** — роль/причинность из топологии
  окрестности (⟂ эмбеддеру); два уровня звезды; salience-гейт служебных слов.
- **[encoders-pipeline.ru.md](encoders-pipeline.ru.md)** — два кодировщика (форма vs семантика) +
  фонемный кортикальный канал (текст + аудио → улитка).
- **[vision-channel.md](vision-channel.md)** — зрение как модальность: Gabor-сетчатка + один
  кортикальный слот + REUSE (движение/binding/прожитое/грёзы — существующий механизм).
- **[vision-and-motor.md](vision-and-motor.md)** — синтез (манифест, ДО реализации): восприятие и действие =
  ОДНА active-inference петля; как зрение легло на reuse и так же ляжет МОТОРНАЯ КОРА.
- **[motor-cortex.md](motor-cortex.md)** — МОТОРНАЯ КОРА РЕАЛИЗОВАНА (2026-07-01): субстрат ВОДИТ из ЦЕЛИ —
  разведка → исход (energy-ставка ∝ скорости) → agency-обучение → policy (вид+команда); моторный слот `phase_motor`
  (configurable N), светофор/встречка/разметка = ВЫУЧЕННЫЕ опасности (не «if red»). Симулятор POV.
- **[consciousness-spectrum.md](consciousness-spectrum.md)** — сознание как набор компонентов:
  кто чем обладает и где в нём Baddle (структурно vs вербально + 4 пробела).
- **[substrate-now.ru.md](substrate-now.ru.md)** — справочник «что субстрат ЕСТЬ» после
  переписывания: каждая подсистема (chem/SDE/posteriors/named_state/Q/capacity/память).
- **[substrate-autonomous-life.md](substrate-autonomous-life.md)** — 3 слоя автономной жизни
  (циркадная база · резерв энергии · погода настроения) без пользователя.
- **[behavior-geometry.md](behavior-geometry.md)** — фоновые поведения как регионы одной
  когнитивной плоскости (улягшесть × пластичность, DA-gain).

### L3 · Формально / фальсифицируемо (исследователь)
- **[baddle-position-paper.ru.md](baddle-position-paper.ru.md)** — канонический источник
  фальсифицируемых предсказаний.
- **[fep-subtractive-derivation.ru.md](fep-subtractive-derivation.ru.md)** — формальный вывод
  FEP→субтрактивная диффузия + доказательство эквивалентности.
- **[architecture-qa.md](architecture-qa.md)** — защита «трудных мест» с цитатами из кода.

### L4 · Реализация (due-diligence)
- **[substrate-map.ru.md](substrate-map.ru.md)** — структурная карта V2: роли + пайплайн · 12
  петель · полный инвентарь поверхностей (домены/эмиссии/SSE/endpoints).
- **[wave-recall-flow.md](wave-recall-flow.md)** — трасса одной реплики через wave-only recall.

### L5 · Показ
- **[tsar-dialogue.md](tsar-dialogue.md)** — сквозной «царь-диалог» через все способности на
  обученном субстрате, с разметкой «что дала волна vs что озвучила LLM».

### Приложение / эссе (опционально)
- **[concepts.md](concepts.md)** — глоссарий универсальных идей (указатели в L2-механизмы).
- **[protocol-vs-app.md](protocol-vs-app.md)** — видение «Baddle = протокол человек↔любая LLM».
- **[can-baddle-develop-depression.md](can-baddle-develop-depression.md)** — клинические режимы
  как эмерджентные (живой показ хим-динамики).
- **[coherence-article.md](coherence-article.md)** — научпоп: когерентность × distinctness.
- **[universe-as-git.md](universe-as-git.md)** — философское эссе: дивергенция↔конвергенция как
  ритм (collapse = commit).
- **[free-will-as-phase.md](free-will-as-phase.md)** — личное эссе: как когнитивные феномены (аналогия,
  фокус, прокрастинация, навык, творчество, тоска) оказываются физикой фаз, узнанной при постройке
  субстрата; свобода воли = ёмкость держать суперпозицию (кульминация) + честная граница.

> **V1-эпоха (в git-истории):** доки `wave-paradigm` / `wave-engine` удалены — концепт волнового
> движка верен и жив в текущих доках (companion → [positioning.md](positioning.md); ингредиенты +
> биологические аналоги + «никаких magic-чисел» → [substrate-map.ru.md](substrate-map.ru.md)
> § «Волновой движок»). Описывали они старое дерево `wave_mvp_free`, которого больше нет.
