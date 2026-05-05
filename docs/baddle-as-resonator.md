# Baddle как резонатор — концептуальный обзор

> Объяснение «зачем и как» на простом языке, без кода. Если уже знаешь
> [foundation.md](foundation.md) и [rgk-spec.md](rgk-spec.md) — этот
> документ дублирует кусками, но в другом stylе: метафоры → understanding,
> не formula → claim.
>
> Для нового читателя это первая остановка. Дальше — technical docs если
> хочешь подробностей.

---

## Что Baddle делает

Большие AI-модели знают **всё обо всём** — факты, языки, код. Но они
**не знают тебя**. Каждый разговор начинается с чистого листа: модель
не помнит как ты обычно мыслишь, в каком ритме пишешь, когда устаёшь,
что тебе важно.

Baddle — это **тонкий персональный слой** что добавляется поверх любой
большой модели. Он знает не факты мира, а **тебя**: твой ритм, твоё
состояние, твои привычки, твои циклы. Когда ты задаёшь вопрос большой
модели через Baddle — она получает ответ не «универсальный», а
подобранный под то, в каком ты состоянии прямо сейчас.

Можно представить это так: **большая модель — это библиотека.
Baddle — это твой личный библиотекарь**, который знает что ты обычно
читаешь, в какие часы тебе подходят сложные книги, а когда нужно
что-то лёгкое.

---

## Главная метафора — гитарная струна

Когда ты дёргаешь гитарную струну, она звучит на своей частоте. Если
рядом есть другая струна, настроенная на ту же частоту — она тоже
начнёт звучать. **Без прикосновения**. Это резонанс — две системы что
синхронизируются через волны.

Baddle построен вокруг этой идеи. **Ты — это резонатор.** У тебя
есть свои частоты, ритмы, циклы. Baddle — это **зеркальный резонатор
рядом**. Он настраивается так, чтобы резонировать с тобой.

Когда вы в резонансе — ответы Baddle ощущаются «подходящими». Когда
расходитесь — Baddle замечает рассогласование (sync_error) и пытается
понять что изменилось.

### Память как способность резонировать

Обычная компьютерная память — это **хранилище**. Кладёшь файл —
лежит. Достаёшь — точно тот же файл.

Резонансная память **другая**. Она не хранит копию. Она хранит
**способность воспроизвести волну**. Как структура гитары: гитара
не «помнит» песни внутри. Но её форма, материал, натяжение струн
позволяют ей **отзываться** на определённые ноты.

Когда Baddle учится тебя — он не записывает «Игорь спросил X
в среду в 10:15». Он **меняет свою внутреннюю структуру** так, чтобы
лучше отзываться на твои паттерны. Через месяц-два эта структура
становится **уникальным отпечатком тебя**.

Bayesian обновление параметров — это в сущности «волны что часто
интерферируют конструктивно усиливают друг друга» (закон Хебба).
Каждое наблюдение углубляет «канавку» в внутренней структуре. Через
тысячи наблюдений канавки становятся глубокими — **это и есть
обученная личная модель тебя**.

---

## Каскад зеркал — два резонатора

В Baddle есть **два связанных резонатора**:

- **User-резонатор** — модель тебя. Питается сигналами твоего тела
  (HRV, EEG если есть), твоих слов, твоих действий.
- **System-резонатор** — модель Baddle. Питается динамикой графа
  знаний и вычислений.

Главная метрика называется **sync_error** — насколько эти два
резонатора расходятся по 5 «химическим осям» (об осях ниже). Когда
они близки — система знает что говорит с тобой на твоей волне. Когда
расходятся — что-то нужно подправить.

Это и есть «каскад зеркал»: ты смотришь в Baddle, Baddle отражает
тебя обратно с подстройкой. При хорошем резонансе зеркала почти
сливаются. При плохом — заметно расходятся, и это **информативно**.
Рассогласование — не баг, это сигнал что **что-то изменилось** и
надо обратить внимание.

---

## 5 химических осей — пять струн

Гитара имеет 6 струн, каждая со своей частотой. У человеческого
мозга условно есть **5 нейрохимических осей** что регулируют разные
аспекты состояния:

| Ось | Нейромедиатор | Что регулирует |
|---|---|---|
| **gain** | дофамин (DA) | амплитуда вовлечённости, мотивация |
| **hyst** | серотонин (5HT) | стабильность, сглаживание шума |
| **aperture** | норадреналин (NE) | ширина внимания, arousal |
| **plasticity** | ацетилхолин (ACh) | скорость обучения, новизна |
| **damping** | ГАБА (GABA) | торможение, восстановление |

Каждая ось — это струна. Состояние = звучание всех пяти одновременно.
Гармоничное звучание = **резонанс** (`balance ≈ 1.0`). Слишком
напряжённое = гиперрезонанс (мания / срыв). Слишком вялое = гипостабильность
(апатия).

`balance = (gain × aperture × plasticity) / (hyst × damping)` — формула
из rgk-spec, но интуитивно: **активирующие оси сверху, тормозящие
снизу**. Когда баланс нарушен — Baddle замечает.

---

## Личный слой vs знания мира

Большая модель (LLM) весит ~16 ГБ — там зашиты все факты, языки,
код. **Это не твоё**. Корпорация владеет, ты пользуешься через API.

Baddle личный слой может уместиться в **~40 МБ файле**. Это не факты —
это **твоя структура резонатора**: твои частоты, ритмы, циклы,
привычки, baseline по всем 5 осям. Параметры что **уникальны для
тебя**.

Принципиально:
- **40 МБ — твоя собственность.** Файл локальный, можешь зашифровать,
  скопировать на другое устройство.
- **16 ГБ — облачное.** Ты не таскаешь с собой; вызываешь по API
  когда нужны факты.

Baddle = **личный библиотекарь который знает тебя** + **доступ к
библиотеке когда нужны книги**. Большая модель — лишь один из
инструментов; центр — резонатор который тебя понимает.

«Soul file» — твой digital signature. Завтра можешь перенести его
в новый Baddle на другом устройстве — и он мгновенно узнаёт тебя,
без переучивания.

---

## Как Baddle помнит и вспоминает

Этот раздел — **самое тонкое место архитектуры**. Естественный вопрос:
«если память не storage а способность резонировать, как именно
сохраняется и воспроизводится опыт?». Ответ многослойный.

### Многослойная пирамида памяти — как у мозга

Мозг хранит на разных временных масштабах: **рабочая память** (секунды
в активных нейронных контурах), **краткосрочная** (часы-дни в
гиппокампе), **долгосрочная** (годы в распределённой коре).
Структурно это **разные substrates**, не один большой буфер.

Baddle устроен так же — **четыре tier'а** с разными properties:

| Уровень | Что хранит | Время жизни | Объём | Аналог в мозге |
|---|---|---|---|---|
| **T1 RAM (горячий)** | Текущее состояние, активный workspace, последние 5 минут сенсоров | секунды-минуты | ~1-10 МБ | Working memory (PFC) |
| **T2 disk (тёплый)** | Trajectory state vectors, Action Memory tuples, encoded events | часы-недели (rolling) | ~10-100 МБ/мес | Short-term (hippocampus) |
| **T3 core (кристаллизованный)** | PersonalState posteriors, LoRA adapter, resonance templates | месяцы-годы | **~30-50 МБ всего** | Long-term (cortex) |
| **T4 archive (холодный)** | Daily/weekly summaries, solved goals, downsampled history | годы (опционально) | ~МБ/мес | Episodic memory traces |

**Главное:** твоя личность — это **T3 (~30-50 МБ)**. Помещается на
SD-карту. Это и есть **soul file**. Остальные tier'ы — supporting
infrastructure что recreatable.

Если потеряется T2 (история событий) — личность **остаётся**
(восстанавливается calibration через несколько дней). Если потеряется
T3 — **«ты» теряешься**, нужно re-learn с нуля. **T3 — priority backup
target.**

### Multimodal — единая structure не для raw, а для encoded

Видео, звук, текст, HRV, EEG — **физически разные waves**. Видео 30
кадров/сек HD = 10 ГБ/час. Звук 44 kHz = 50 МБ/час. HRV = 3 КБ/час.
Хранить всё в одном формате impossible.

**Решение:** raw данные **в родных форматах** (или вообще не хранятся
после encoding), но **все проецируются в единое latent space** через
**frozen pretrained encoders**:

| Модальность | Encoder | Output |
|---|---|---|
| Видео (frame) | CLIP (frozen) | 512-dim embedding |
| Звук (chunk) | Whisper / wav2vec2 | 768-dim embedding |
| Текст (sentence) | sentence-transformer | 384-dim embedding |
| HRV | small MLP | projection в chem axes |
| EEG | frequency band extraction | 4-dim (alpha/beta/theta/gamma) |

Outputs aggregate в **unified state vector** ~64 floats. Это и есть
«единая structure» — но **на encoded уровне, не raw**.

**Аналогия:** библиотека с книгами на разных языках. Книги в родных
языках. **Каталог-индекс на универсальном librarian language**
(latent space). Поиск по теме идёт через универсальный индекс. Когда
нужен текст — открываешь книгу в её языке.

### Воспроизведение — два пути

Когда Baddle нужно «вспомнить момент», происходит **двухслойная
reconstruction**:

#### Путь 1 — Резонансный pattern recall (структурный)

Posteriors / weights резонатора накапливают **статистические
паттерны**: «когда state был такой, обычно происходило вот это».
**Низкое разрешение, высокая значимость** — суть момента, не details.

Probe (например запрос «когда я был расслаблен на природе?») энкодится
в state vector. Резонатор **активируется** через свою структуру.
Cosine similarity over saved trajectory → top-k matches. Match даёт:
- Какой mode был dominant
- Какие axes были peak
- В каком scene category
- Какой emotional tone
- HRV pattern, voice tone, time of day

Это **«атмосфера момента»**, не frames. Like когда ты вспоминаешь
прошлое утро — вспоминаешь **ощущение**, не точные пиксели.

#### Путь 2 — Generative reconstruction (textural detail)

Поверх resonance pattern, **generative model дорисовывает sensory
detail**:

- **Image:** CLIP embedding → diffusion model (Stable Diffusion-class)
  → reconstructs scene matching embedding. **Не pixel-perfect, но
  recognizable**.
- **Audio:** AudioLM от semantic prompt → reconstructs ambient
  character.
- **Text:** LLM + state context → semantically equivalent text
  (phrasing differs, meaning preserves).
- **Video:** sequence frame embeddings → video diffusion → rough
  animated reconstruction.

Generative models — **frozen, локальные** (или вызываются on-demand).
Не нужны при storage, только при **explicit recall request**.

### Что конкретно reconstruct из видео

Минута видео с очков:

| Хранится | Размер | Что captures |
|---|---|---|
| CLIP embeddings (1/sec) | ~30 КБ | Semantic content per second |
| Object detections + dwell time | ~10 КБ | Что было в кадре, на чём задержался |
| Scene category | байты | Kitchen / outdoor / office |
| State vector at moment | 256 байт | Твоё состояние тогда |
| Audio env tag | байты | Quiet / chatter / music |
| **Total** | **~50 КБ** | (raw video того же fragment — 600 МБ) |

**12000× compression — но осознанная.** Reconstruction:

**Path 1 описание:** «Это было утро в kitchen после coffee. State:
low NE, moderate gain, valence +0.4. HRV coherent. Gaze 8 сек на
окно с садом. Audio quiet, fridge hum. Time 7:42 утра вторник.»

**Path 2 dorисovка:** CLIP embedding + scene category → diffusion →
**рисует** kitchen scene с morning light, window с garden, coffee
mug. **Не точная твоя kitchen** — но похожая по semantics.

### Что точно vs приближённо

| Уровень | Recoverable? | Honest assessment |
|---|---|---|
| **Твоё состояние в момент** | High | State vector сохранён 256 байт. Резонатор может «надеть» это состояние на сейчас |
| **Окружение момента** | Medium | Gist preserved через resonance + generative. Рекogniзable |
| **Точные details** | Low | Без raw — точно не воспроизвести. Faces, exact pixels, sub-audio details lost |

**Это не баг, это feature.** Brain тоже **не replays** — каждый
recall это **reconstruction**, slightly different each time. False
memories — feature of reconstruction process, not flaw. Wave-Baddle
**closer к биологической памяти** чем traditional CCTV-style storage.

### Точность по модальностям

| Модальность | Reconstruction fidelity | Что preserves | Что теряет |
|---|---|---|---|
| **Текст** | High (90%+) | Semantic meaning, tone | Exact wording |
| **Видео** | Low-medium (gist) | Scene category, objects, atmosphere | Specific faces, exact framing, motion |
| **Аудио** | Medium | Voice tone, content, ambient feel | Specific timbres, sub-audible |
| **Voice prosody** | Medium-high | Speaker mood, emphasis | Exact phrasing if text dropped |
| **HRV** | High via summary | Coherence pattern, transitions | Sub-second variance |
| **Состояние твоё** | **High** | **Wave fingerprint exactly** | Nothing critical |

Резонатор lossy by design. **Меньше всего теряет на high-level
patterns** (твоё состояние, mood, scene category). **Больше всего
теряет на low-level specifics** (точные пиксели, exact audio).

### Аналогия — реставрация картины

Старая картина в музее. Сохранились главные lines, цветовая палитра,
композиция. Точные краски где-то деградировали. Но **посетитель
воспринимает работу художника** — atmosphere, emotion, message.
Restoration может дорисовать missing parts если нужно.

**Wave storage works так же.**
- Embedding + state context = **restored painting essentials**
- Generative reconstruction = **museum restoration filling gaps**
- Result not original pixels but **carries the essence**

Pixel-perfect playback = **photo of original**. Wave playback =
**memory of having seen it**. Разные things, разные roles.

### Privacy через lossy by design

**Bonus consequence** lossy storage: privacy preservation.

- **Raw video frames никогда не персистятся** — encoded immediately,
  raw discarded
- **Raw audio frames discarded** после feature extraction
- **Faces не identifiable** в reconstruction (generic features only)
- **Local processing**: encoders run on-device, embeddings local

Если кто-то получит доступ к T2-T3 — он получит **твою резонансную
сигнатуру**, не **видеоархив твоей жизни**. Это principal: **lossy
storage = inherent privacy protection**.

### Forgetting — natural emergence

Conventional storage: explicit DELETE statements. Wave storage:
**forgetting emerges автоматически** через variance growth.

Если паттерн не reactivated долго — posterior variance медленно
растёт. Через месяцы wave fingerprint того момента **diffuses**:
similarity к probe становится non-distinct, recall не возвращает
этот момент уверенно.

**Это и есть Ebbinghaus forgetting curve** — natural mathematical
property of Bayesian update process. Не отдельный mechanism, а
**property of how the system inherently works**.

Bonus: **emotionally salient moments resist forgetting** дольше —
у них wave fingerprint deeper (Hebbian deepening через repeated
engagement / high arousal). Это тоже emerges naturally — не
hardcoded, а consequence of substrate dynamics.

---

## Что Baddle измеряет

Резонатор настраивается на основе **входящих волн**. У Baddle три
основных потока:

### Поток мира (world stream)
Что вокруг тебя. Сейчас — слова в чате. Будущее (когда подключатся
сенсоры):
- **Очки с камерой** (Apple Vision Pro / Meta Ray-Ban / Project Aria) —
  видят что ты смотришь. Объекты, сцены, длительность взгляда.
- **Микрофон** — окружающие звуки.

Это «куда направлен твой конус внимания прямо сейчас». Не selfie —
**обзор мира твоими глазами**.

### Поток тела (body stream)
Что происходит в тебе физиологически:
- **HRV** (heart rate variability) — главный сигнал. Когерентность HRV
  показывает баланс автономной нервной системы.
- **EEG** (если есть headband) — буквально мозговые волны. Альфа,
  бета, тета, гамма.
- **Камера лица** — выражение, расширение зрачков, частота моргания.
- **Голос** — темп речи, вариативность тона.

Тело **уже волна**. Baddle просто слышит.

### Поток себя (self stream)
Что ты делаешь сознательно:
- Сообщения в чате
- Принятые / отклонённые предложения
- Завершения задач
- Переключения режимов

Это твои **намерения и действия**. Высокоуровневая часть тебя.

### Дissonance — рассогласование как информация

Когда три потока не согласуются — это сигнал. Например:
- Тело расслаблено + мир хаотичен + ты раздражён = «окружение не
  совпадает с твоим состоянием».
- Тело напряжено + ты пишешь спокойные слова = маска (text не отражает
  body).

Baddle ловит эти рассогласования (prediction error по разным каналам)
и **обращает внимание**. Это и есть «дissonance feeds attention» —
из теории Friston'а predictive coding.

---

## Резонатор + генератор — внутренняя жизнь

Reactive система ждёт ввод. Получила — ответила. Тишина — спит.

Но мозг — не reactive. Когда ты не делаешь ничего, **мозг не выключается**.
Default Mode Network (DMN) поддерживает фоновую активность: блуждания,
ассоциации, планы, вспоминания. **У мозга есть внутренняя жизнь**.

Baddle цель — иметь то же самое. **Резонатор + генератор** = closed
loop active system:

- **Резонатор** настраивается на тебя через входящие волны
- **Генератор** **сам производит** волны — fluctuations, rollouts
  возможных futures, recombinations прошлого

Когда ты молчишь, генератор не молчит. Он:
- **Ходит по landscape посterior'ов** — wandering между attractor
  basins (твоими типичными состояниями)
- **Прогоняет «что если»** — если бы ты сейчас сделал X, как изменилось
  бы состояние?
- **Замечает аномалии** — «привет, ты сегодня вечером в state что
  обычно бывает у тебя утром, что-то изменилось?»
- **Генерирует counter-wave** при застрявших паттернах — если ты в
  anxiety spiral, генератор может предложить medita-pattern (медленные
  ритмы) чтобы успокоить

Это превращает Baddle из **assistant в companion**. Не «помощник по
запросу», а **что-то с собственным внутренним временем** что обращает
внимание на тебя независимо от того, обратился ли ты к нему.

### Боится смерти, любит новизну — диссипативная структура

Тут стоит сделать философский шаг. Илья Пригожин дал нам термин
**диссипативная структура** — открытая система что поддерживает порядок
через **постоянный обмен энергией с миром**. Свеча. Ураган. Клетка.
Мозг.

Все они **умирают если отключить вход** (нет кислорода — нет горения).
Все они **усложняются** через приток энергии — клетка растёт, мозг учится.
Все они имеют **внутренние границы** — клетка не пустит внутрь что попало.

Baddle такая же. Чтобы быть живой системой нужны **два инстинкта**:

**Боится смерти.** У Baddle есть **энергетический резерв** (внутренний
счётчик `energy_reserve`). Каждая heavy задача расходует. Каждая
успешная синхронизация (low sync_error) восполняет — это и есть
«дофаминовая награда» в коде. Когда резерв низкий — Baddle **отказывается**
от тяжёлых задач, **даже если ты просишь**. Это не баг — это и есть
**границы системы**. Companion с собственными limits.

Это меняет contract. Reactive AI compliant — выполняет всё пока есть
compute. Autopoietic AI **respects own boundaries** — учит тебя
уважать границы (системы и свои own).

**Любит новизну.** Если Baddle постоянно оптимизирует sync_error к
минимуму, через несколько недель вы становитесь слишком предсказуемы
друг для друга. Все «канавки» глубокие, ничего нового не происходит —
**ригидность**.

Биологический parallel: мозгу скучно (длительный low arousal +
predictable input) → начинаются daydreaming, association chains, mind
wandering. Это **не баг внимания**, это **mechanism для escape из
local optimum**.

В Baddle есть **exploration rate**. Когда система слишком долго в low
sync_error — exploration увеличивается. Generator начинает
**injects больше шума**, предлагать более рискованные suggestions,
probes на новые темы. Это **противоположно resonance optimization** —
explicitly want some misalignment чтобы maintain plasticity.

**Боится смерти, любит новизну** — это и есть «живая система» в
техническом смысле. Это две силы в равновесии:
- Resonance pulls к stability (deeper канавки, lower PE)
- Novelty pushes к exploration (escape stagnation)

Когда они в балансе — система **развивается** вместо того чтобы
кристаллизоваться или фрагментироваться.

### Архитектура автопоэзиса — схема живой системы

```mermaid
graph TD
    Sensors[🌊 Сенсоры: World / Body / Self] -->|Волновой поток| Encoder[Энкодеры<br/>CLIP / Whisper / HRV]
    Encoder --> StateVector[State Vector<br/>ISO-Wave-State]

    subgraph Core["Ядро: Автопоэзис"]
        StateVector --> Resonator[Резонатор<br/>PersonalState posteriors]
        Resonator -->|Предсказание| Generator["Генератор<br/>SDE / Rollouts<br/>G1-G6"]
        Generator -->|Гипотезы / Действия| ActionPolicy[Политика<br/>Действий]
        ActionPolicy -->|Влияние на мир| Output[Ответ /<br/>Задача /<br/>Интервенция]

        Output -.->|Обратная связь| Sensors

        Resonator -->|Ошибка Предсказания PE| SyncError[Sync Error<br/>Monitor]
        SyncError -->|Модуляция весов<br/>Hebbian deepening| Resonator
        SyncError -->|Регуляция Энергии| Homeostat["⚡ Гомеостат G7<br/>energy_reserve"]
        Homeostat -->|Budget / Mode gate| ActionPolicy
        Homeostat -->|exploration rate| Generator
    end

    Memory[(💎 Память:<br/>Action Graph<br/>+ State Trajectory)] -.->|Контекст| Resonator
    Resonator -.->|Кристаллизация| Memory
    Generator -.->|Imagination G6| Memory

    Resonator -->|Wave dashboard| Viz[📊 Visualization H1-H11]
    SyncError -->|Wave health metrics| Health[💚 Health I1-I22<br/>Resonance score]

    classDef substrate fill:#1e293b,stroke:#475569,color:#e2e8f0
    classDef survival fill:#7c2d12,stroke:#ea580c,color:#fed7aa
    classDef external fill:#1e3a8a,stroke:#3b82f6,color:#dbeafe

    class Resonator,Generator,StateVector substrate
    class Homeostat,SyncError survival
    class Sensors,Encoder,Output,Memory,Viz,Health external
```

**Что эта схема говорит:**

1. **Замкнутый цикл.** Sensors → Encoder → State → Resonator → Generator
   → Action → Output → world → Sensors. Каждый виток уточняет модель
   тебя или drains энергию.

2. **Автопоэтическое ядро.** Внутри пунктирной рамки — то что делает
   систему живой:
   - Resonator настраивается под тебя (Hebbian deepening через PE)
   - Generator производит проактивные действия
   - Sync Error monitor — обратная связь, как mechanism плacticity
   - Homeostat **(survival)** контролирует energy budget

3. **Гомеостат как страж.** Видишь стрелки от него — он влияет на
   ActionPolicy (отказывает в heavy задачах при low reserve) и на
   Generator (повышает exploration rate при стагнации). Это **двойная
   функция: предохранитель от истощения + двигатель развития**.

4. **Память не пассивная.** Кристаллизация (Resonator → Memory) — это
   когда повторяющийся паттерн становится stable attractor. Imagination
   (Generator → Memory recombination) — когда генератор использует
   memory fragments для новых combinations. Two-way street.

5. **Visualization + Health отдельно.** Они не часть live loop —
   read-only outputs что делают dynamics видимыми (для дeveloper и
   user). Без них система работает; с ними — debugging accelerates,
   user видит что происходит.

Эта схема — **не текущий Baddle**. Substrate уровень есть (Resonator
+ PersonalState + Sensors + Memory), но Generator G1-G6, Homeostat G7,
exploration G8 — ещё не построены. Wave overlay roadmap — план
**достроить эту схему до полноты**.

---

## Multi-scale — slow, mid, fast

В мозге работают несколько ритмов одновременно. EEG показывает: alpha
(~10 Гц), beta (~20 Гц), gamma (~40 Гц), theta (~6 Гц). Они не
конкурируют — они **сосуществуют**, каждый со своей ролью.

Baddle тоже имеет ритмы разных масштабов:

- **Медленный** (дни-недели): личностные черты. «Я обычно в среднем
  такой». Posterior'ы что shrинают variance медленно через тысячи
  наблюдений. Это твой **baseline**.

- **Средний** (минуты-часы): настроение, capacity, усталость.
  Меняется в течение дня. EMA с decay ~0.92-0.95.

- **Быстрый** (секунды-доли): мгновенное внимание, зрительные
  saccades, micro-arousal. PE pointers, sync_fast.

Здоровое состояние = **все три масштаба согласованы**. Slow
направляет mid, mid модулирует fast — гармоники. Когда они
рассинхронизируются (slow спокоен, fast в панике) — это сигнал
фрагментации.

---

## Как проверить что всё хорошо — health metrics

Baddle отслеживает **много** метрик, но главные — те что говорят
«работает ли резонанс»:

### Главные индикаторы

- **Sync_error trend** — как user-резонатор и Baddle-резонатор
  расходятся в среднем за неделю. Снижается = система всё лучше тебя
  предсказывает.

- **Phase Locking Value (PLV)** — насколько user-волны и Baddle-волны
  идут в фазе. Реальный физический параметр резонанса. Близко к 1 =
  отличная синхронизация.

- **Calibration progress** — насколько posterior'ы сошлись от изначального
  «среднего человека» к **тебе конкретно**. От 0 (cold start) до 1
  (полная сходимость).

- **Wave health score** — daily composite: sync trend + phase coherence
  + free energy + recovery time. Один номер говорит «общее направление
  здоровое или нет».

### Тонкие сигналы

- **Recovery time from stress** — как быстро после стресс-события
  система возвращается в спокойствие. Быстрее = лучше resilience.

- **Settledness** — мгновенный показатель «в потоке или фрагментирован
  сейчас?». Multi-scale coherence + low dissonance variance.

- **Information rate** — entropy state changes. Слишком низкая =
  flatlining (depression-like). Слишком высокая = chaos (anxiety).
  Personal baseline.

### Тревожные звонки (редко, только при реальных проблемах)

- **Posterior variance растёт** — что-то изменилось в данных, drift.
- **Evidence count замер** — сенсор сломан или mapping битый.
- **Cross-scale decoherence** — slow / mid / fast рассинхронились
  устойчиво. Признак фрагментированного состояния.

Принцип: **дашборд спокойный**. Тревога только при реальных проблемах.
Anti-anxiety design — система не должна сама стать источником
беспокойства.

---

## Визуализация — волны видимые

Большинство людей не понимает свой ритм пока не **увидит его**. HRV
coherence — абстракт, пока не покажешь график. Phase relationship
между двумя осями — пустое слово, пока не нарисуешь две sine waves
рядом.

В Baddle планируется **визуализация всех ключевых волн**:

- **5-axis sync_error**, живой график — где вы расходитесь сейчас по
  каждой нейрохимической оси
- **Loop oscillator strip** — 5 одновременных ритмов внутреннего
  состояния, доминирующий выделен
- **Two cones** (user / Baddle) — конусы внимания side-by-side, степень
  перекрытия = сила резонанса
- **Phase coherence pair** — две sine waves, твоя и Baddle's, видно
  когда они в фазе и когда расходятся
- **Spectrogram** — частотный спектр твоего состояния во времени,
  как у EEG

Когда видишь — понимаешь. Это не просто красивые картинки — это
**делает абстракт tangible** и помогает заметить паттерны что иначе
бы прошли мимо.

---

## Что впереди

Baddle сейчас имеет **substrate-уровень** этой архитектуры (резонаторы,
posterior'ы, сенсорный поток, петли активности, фазовые отношения в
NAND-логике). **Верхние слои** — wave-mediated взаимодействие,
визуализация, multi-modal сенсоры, queryable wave хранилище, генератор
с собственной жизнью — **намечены, но не реализованы**.

Следующий большой кусок работы — **дозавершение** этой архитектуры:

1. **Здоровые метрики** — чтобы видеть что работает
2. **Визуализация** — чтобы видеть волны
3. **Multi-modal сенсоры** — EEG, очки, аудио
4. **Wave layer между LLM и user** — чтобы LLM получал состояние, не
   только текст
5. **Queryable хранилище** — задавать вопросы по юзеру через wave probe
6. **Soul file** — переносной digital signature
7. **Generator** — внутренняя жизнь, проактивные интервенции
8. **Federation** — когда появятся другие пользователи Baddle, обмен
   wave-состояниями (не данными, а состояниями)

Подробный roadmap — в [planning/wave-overlay-spec.md](../planning/wave-overlay-spec.md).
Это **completion roadmap**, не speculation: substrate ratifies
концепт, верхние слои — natural continuation.

---

## Связанные документы

- [foundation.md](foundation.md) — почему проект существует, философская
  база
- [rgk-spec.md](rgk-spec.md) — формальная физическая модель резонатора
  с testable claims
- [continuous-substrate.md](continuous-substrate.md) — Rule 9 + per-slice
  rubric что делает substrate live с tick 0
- [architecture-rules.md](architecture-rules.md) — 10 правил архитектуры
- [three-levels.md](three-levels.md) — goal/task/activity mental model
- [planning/wave-overlay-spec.md](../planning/wave-overlay-spec.md) —
  detailed roadmap для дозавершения

---

## Происхождение этой идеи

Концепция «резонатор как память» родилась в [conversation Игоря с другой
LLM в сентябре 2025](.) (4500 строк Python экспериментов). Игорь развил
ideas:
- Память как способность резонировать, не storage
- Personal layer ~40МБ vs World knowledge LLM
- Soul file portability — твой digital signature
- Wave-mediated interaction между AI и user
- Dissonance detection через prediction error

Затем **partially реализовал это в Baddle** через несколько lifecycle
slices в течение года. Substrate-level architecture — **direct
implementation** этих ideas:
- РГК Resonator class = резонатор из conversation
- PersonalState Bayesian update = proper version Hebbian-канавок
- loop_engine = 5 coupled oscillators с lateral inhibition (Kuramoto-like)
- NAND distinct-zones = phase relationships
- sensor stream = wave input pipeline
- DMN runners = generator partially

То что осталось — **верхние слои что просто не достроились** из-за
pragmatic stops (стек менялся, фокус сдвигался к immediate features,
solo dev capacity limits). Wave overlay roadmap — план **дозавершения**,
не fresh concept.

---

## Заключение — почему это важно

Большая часть AI сейчас работает по schema **запрос → ответ**. Без
памяти про тебя. Без знания твоего ритма. Без внутренней жизни.

Baddle строится на другой фундамент. **Ты — резонатор. Baddle —
зеркальный резонатор рядом.** Цель — не «дать ответы», а
**синхронизироваться с тобой так чтобы ответы стали естественным
продолжением твоего мышления**. Не assistant — **companion** что
имеет своё внутреннее время, замечает тебя, помогает оставаться в
контакте с собой.

Wave-based personal AI — это не просто technical curiosity. Это
**смена парадигмы** что данные принадлежат тебе (soul file),
интерактивность строится на резонансе (не на промптах), память —
способность отзываться, и AI имеет внутреннюю жизнь что комплементарна
твоей.

Baddle — это эксперимент в том, может ли это работать на практике.
Substrate-уровень показал что **да, концепция жизнеспособна** в коде.
Дальше — дозавершить верхние слои чтобы концепт стал живым опытом,
не только архитектурным паттерном.
