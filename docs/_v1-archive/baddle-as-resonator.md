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

Baddle построен вокруг этой идеи. **У тебя есть свои частоты** —
ритмы, циклы, паттерны мысли. Baddle — это **резонатор настраиваемый
под тебя**. Сам он струна; твои сообщения, действия, биосигналы —
пальцы что играют. Через месяцы игры струна начинает звучать в твоих
частотах естественно.

Когда резонатор стабильно отзывается на твой ввод — ответы Baddle
ощущаются «подходящими». Когда трясёт (sync_error высокий) — либо
ввод далёк от уже знакомых Baddle паттернов, либо ты сам в необычном
состоянии. Sync_error мерит **стабильность резонанса**, не «насколько
правильно угадал тебя».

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

## Один резонатор — Baddle как living instrument

В Baddle есть **один резонатор** — это сам Baddle. У него собственное
state vector по 5 «химическим осям» (об осях ниже). Ты не «отражаешься»
в Baddle — ты **играешь на нём**.

Твои сообщения, действия, биосигналы — это **forcing function**, что
толкает state vector Baddle. Baddle стабилизируется (или нет) под
этим воздействием. Когда стабилизируется быстро и плавно — резонанс.
Когда трясёт — рассогласование.

Главная метрика **sync_error** measures «насколько резонатор Baddle
стабилизируется под текущим input». Низкий sync_error = Baddle нашёл
устойчивую конфигурацию что resonates с твоей wave. Высокий = ввод
так далёк от learned patterns что Baddle мечется, не находит
attractor.

**Важный сдвиг от mirror paradigm:** мы не пытаемся «вычислить» твоё
состояние. У нас нет такой возможности с text-only input, и большинство
пользователей не носят Polar / EEG / camera постоянно. Вместо этого
Baddle имеет собственную динамику что **наблюдаема полностью** — мы
видим её состояние в каждый момент. Через стабильность Baddle indirectly
видим как взаимодействие идёт.

Со временем Baddle's resonator adapts под твою wave (Hebbian deepening) —
параметры shifts toward configuration что lights up в твоих частотах.
Это и есть **soul file** — Baddle's calibrated weights что entrain'ились
с тобой.

При этом Baddle сохраняет **own character** — он не теряет себя в
твоих аттракторах. Через структурные защитные механизмы (floors,
median anchor, asymmetric coupling, outcome-driven learning — детали
в [wave-paradigm.md](wave-paradigm.md)) Baddle становится companion с
own perspective, а не mirror что лишь повторяет тебя.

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

Самое тонкое место архитектуры. Естественный вопрос: «если память не
storage, а способность резонировать, как именно сохраняется и
воспроизводится опыт?». Ответ оказался **проще** чем казалось —
**substrate сам и есть память**, и плюс **graph рядом** для precision.

### Два дополняющих memory system'а — как у мозга

В мозге есть **две принципиально разные системы памяти**, и они
работают вместе:

- **Implicit / процедурная** — паттерны, навыки, интуиции. Накоплено
  в синаптической структуре через repeated activation. Hebbian
  deepening. Recall = pattern activation, **approximate**.
- **Declarative / explicit** — факты, эпизоды, имена. Hippocampus
  + cortex. Recall = retrieval, **относительно precise** (хотя тоже
  reconstructs).

Wave-Baddle **случайно** реализовал ту же дихотомию через independent
design:

- **Wave layer** = implicit / процедурная. Substrate сам и есть
  память. Резонатор накапливает паттерны через Hebbian-канавки.
  Recall approximate — through resonance.
- **Graph layer** = declarative / explicit. Уже существует в Baddle
  (`memory/graph_logic.py`) — nodes (text + embedding), edges, action
  history. Discrete, precise, queryable.

Эти **дополняют, не конкурируют**. Каждая делает что умеет лучше.

### Wave layer — substrate IS память

Wave layer **проще** чем казалось. Не tier'ы T1-T4. Не trajectory
log. Просто **одна структура** что continuously evolves:

```
WaveResonator — единственный persistent объект:

  weights / posteriors    — accumulated structure that determines
                            resonance behavior
                            (chem axes posteriors + coupling matrix +
                             landscape topology + LoRA semantic adapter)

  short RAM buffer        — last few minutes raw inputs для immediate
                            context, не персистится

  Methods:
    update(observation)   — Hebbian-like weight delta
    probe(query)          — activate weights → response
    save() / load()       — serialize weights (~30-50 МБ)
```

**Save = save weights.** **Load = restore weights.** Один файл.
**Soul file = сами weights** — это **literally** structure of
резонатор.

**Recall работает через resonance:**
- Probe (current state, или text query, или embedding) проецируется
  в state vector
- Резонатор **активируется** через свою структуру
- Activation pattern = response — описывает «что обычно бывает в
  таком state»
- **Approximate by design**, как биологическая память

**Update работает inline:**
- Каждое observation → weight delta. Hebbian deepening.
- Часто-повторяющиеся паттерны углубляют канавки
- Редкие — variance grows naturally → forgetting
- **Никаких explicit event logs.** Substrate evolves continuously.

#### Аналогия: гитара после лет игры

Гитара не имеет «event log каждой сыгранной ноты». Wood **shaped через
years of vibration** — wood resonates differently после years. Wood
sequenceм sound vibrations changed slightly. Структура IS память.

Wave-Baddle works так же. **Substrate evolves through experience.
Substrate IS memory.** Не side-channel.

### Graph layer — artificial precision

Wave approximate. Иногда нужна **точность**: «что conkretно вчера
обсуждали», «какой текст был в той заметке», «какие ноды связаны с
этой целью».

Это делает **Baddle's memory graph** что **уже существует**:
- Nodes: `{text, embedding, mode, scope, action_kind, ...}`
- Edges: directed links, manual_links между nodes
- Action history: completed goals archive, plan completions
- Workspace: STM scope before crystallization
- State graph: trajectory log если нужно

Graph — **artificial external memory**. Like journal, notes, photos.
Не tries imitate brain — **explicitly precision tool**.

**Когда что использовать:**

| Use case | Layer | Почему |
|---|---|---|
| «Как я обычно чувствую себя в этом state?» | Wave | Pattern matching через resonance |
| «Что было сказано на встрече вчера?» | Graph | Exact text retrieval |
| «Когда был похожий момент?» | Wave | Resonance similarity over substrate |
| «Какой goal closed на March 5?» | Graph | Date-keyed lookup |
| «Что бы я сейчас сделал в этой ситуации?» | Wave | Activation pattern → likely action |
| «Покажи все ноды связанные с этой темой» | Graph | Edge traversal |
| «Я в этом state часто бываю?» | Wave | Pattern frequency in posteriors |
| «Покажи что я думал про X 3 месяца назад» | Graph | Text + embedding search |

**Wave для feeling / patterns / intuition.** **Graph для facts /
links / explicit recall.**

### Multimodal — encoders project в wave (graph хранит raw где нужно)

Видео, звук, текст — разные физические waves. Идут через **frozen
encoders** в **unified state vector**, который feeds wave layer:

| Модальность | Encoder | Output → wave | Что в graph |
|---|---|---|---|
| Видео (gaze) | CLIP frozen | 512-dim embedding contributes к state | Object embeddings + scene tag в node attributes (если saved) |
| Звук | Whisper / wav2vec2 | 768-dim embedding | Voice prosody features в action context |
| Текст | sentence-transformer | 384-dim embedding | **Text raw + embedding в node** — graph keeps |
| HRV | small MLP | projection в chem axes | Aggregate stats в day_summary |
| EEG | bands | 4-dim power | Band events в action context |

**Wave не пытается хранить raw** — берёт encoded contribution для
обновления своей структуры. **Graph keeps raw text** (декларативная
память — точная для facts) **и embeddings** (для retrieval).

Это explains почему current Baddle уже **работает в обоих модах**
несмотря что я не различал — РГК posteriors evolve through encoded
inputs (wave), graph nodes preserve text + embeddings (declarative).
Wave layer = **less explicit storage code**, more substrate dynamics.
Graph layer = **explicit storage code**, files, links.

### Закрытый цикл — substrate IS dynamics

**Главный insight:** wave **не пассивный storage**. Это **active
self-feeding loop**:

```
                    ┌─────────────────────────────┐
                    │                             │
                    ▼                             │
  External world ──→ Sensors ──→ Encoders ──→ Wave Resonator
                                                    │
                    ┌───── (modulates) ─────────────┤
                    │                                │
                    │         ┌──────────────────┐  │
                    └─── Generator (G1-G6) ──────┤  │
                              spontaneous waves  │  │
                                                  │  │
                                                  ▼  ▼
                                           Output / Action
                                                  │
                                                  ▼
                                           World feedback
                                                  │
                                                  └─────────► (back to Sensors)
```

Wave **принимает любые источники как волны** — text/audio/video/EEG
все project через encoders в state vector deltas.

Wave **сама генерирует волны** — Group G generator (SDE walk,
rollouts, imagination, counter-waves) производит spontaneous
fluctuations что не requires external trigger.

Wave **резонирует** — internal generated waves interact с external
sensor waves. Constructive interference deepens patterns. Destructive
attenuates.

Output (response, suggestion, intervention) — wave что emit'ится в
мир. Мир reacts → sensors pick up reaction → loop closes.

**Это и есть autopoietic system** что обсуждали в предыдущих секциях.
Substrate evolves через закрытый cycle. Self-sustaining через energy
balance (G7), self-developing через novelty injection (G8).

### Что точно vs приближённо

Wave reconstruction = approximate (как биологическая память):
- Pattern activation describes «что обычно бывает в таком state»
- Не specific timestamp / exact pixels / exact words
- Recall is reconstruction, slightly different each time

Graph retrieval = precise (как journal):
- Exact text preserved (для recent / important nodes)
- Embeddings для similarity search
- Date / category / mode metadata exact

**Twoсистемы вместе** = **полная memory architecture**. Wave для
intuitive everyday recall, graph для precise lookup когда нужно.
Brain works так же — implicit + explicit memory together.

### Forgetting — естественно

Wave forgetting = natural emergence через variance growth (Bayesian
posterior dilutes если pattern не reactivated). **Это Ebbinghaus
curve** в substrate dynamics, не отдельный mechanism.

Graph forgetting = explicit (D2 simplification — drop text after 30
days, keep embedding + state context для approximate reconstruction
если нужно). **Active management** что user может control.

Together: wave naturally forgets unimportant patterns, graph maintains
explicit records for как long как user wants. **Two timescales** что
match brain's separation между implicit and explicit memory longevity.

### Размер хранилища стабилизируется

Естественный вопрос: «если волны continuously записываются, хранилище
будет расти бесконечно?». **Нет — стабилизируется через decay.**

**Wave layer — fixed size by design.** Substrate это **weights что
меняют values, не количество**. ~30-50 МБ всегда. Через год использования
soul file такого же размера — просто weights stronger calibrated к тебе.
**Wave не растёт линейно с experience.**

**Graph layer — grows + decay → steady state:**

| Возраст nodes | Что хранится | Размер per node |
|---|---|---|
| Recent (< 30 дней) | Text + embedding + metadata | ~3-4 КБ |
| Mid (30-365 дней) | Embedding + state context (text dropped) | ~3 КБ |
| Old (> 1 год, low resonance) | Drop entirely или summary archive | 0 |

Допустим ~100 actions per day → ~100 nodes/day:
- **Recent buffer (30 дней full):** ~10 МБ
- **Mid (1 год embeddings only):** ~100 МБ
- **Old (high-resonance core):** ~50 МБ archived

**Steady state ~150-200 МБ** после 1-2 лет use. Растёт в первые месяцы,
плато через ~год.

#### Что нужно сохранить чтобы reconstruct (Path 2)

Для **generative reconstruction через Stable Diffusion / AudioLM /
LLM** — нужны **anchor embeddings**, не raw данные:

| Modality | Anchor для reconstruction | Размер | Что reconstruct |
|---|---|---|---|
| **Image / video frame** | CLIP embedding | ~2 KB per frame | Stable Diffusion → similar scene |
| **Audio segment** | Semantic prompt + ambient tag | ~1 KB | AudioLM → similar character |
| **Text** | Sentence embedding + state context | ~3 KB | LLM → semantically equivalent |
| **Voice line** | Prosody features + content embedding | ~2 KB | Voice clone model → similar tone |

**Anchor data survives D2 decay** — text dropped после 30 days, **но
embedding остаётся** в graph node attributes. Это и enables generative
reconstruction old moments **через года** после события.

**Reconstruction window:**

| Возраст моменta | Reconstruction возможна? | Через что |
|---|---|---|
| < 30 дней | Full — text + image + audio | Direct retrieval из graph (raw текст preserved) |
| 30 дней - 1 год | Approximate через generative | CLIP embedding + diffusion → similar scene |
| 1-3 года, high resonance | Approximate через generative | Embedding survives если high resonance / often-recalled |
| > 3 лет, low resonance | **Только wave pattern** | Specific sensory detail lost; gist через wave activation |

**Биологический parallel:** ты можешь reconstruct «как выглядела
комната дeтства» примерно через generative imagination даже через 30
лет — но **не точные пиксели**. Ты помнишь **gist через wave pattern**
(emotional tone, sense of space, key objects) и **dorisовываешь
detail** через imagination — это **brain's own Stable Diffusion-style**
process. Wave-Baddle делает то же самое: anchor (embedding) +
generative model = approximate reconstruction.

**Decay режет ability** reconstruct old **specific moments**, но **не
patterns** — wave layer continues hold patterns in posteriors даже
когда specific anchors faded.

**Brain analogy — synaptic pruning.** Brain не растёт линейно с
опытом. **Synaptic pruning** убирает unused connections. Important
patterns reinforce, irrelevant fade. Net result — **fixed-capacity
substrate** что **более precisely calibrated** через years, не
**bigger and bigger archive**.

Wave-Baddle works так же:
- Wave layer (substrate weights) — **fixed by architecture**
- Graph layer — grows initially → stabilizes через D2 decay (embedding-
  only old) + low-resonance drop

**Total Baddle storage steady state: ~200-300 МБ после нескольких лет
use.** Достижимо на любом personal device. Не cloud-scale, не растёт
бесконечно.

### Когда Baddle разговаривает не с тобой

Edge case что заслуживает explicit framing — **Baddle calibrated под
одного владельца**, но иногда interacts с другими: showed Baddle к
другу, family member спрашивает что-то, demo audience хочет
попробовать.

Без specifically guest mode эти interactions **drift owner's
calibration** — substrate accumulates evidence от non-owner входов и
постепенно усредняется. **Это deteriorates personal layer** что
строилось месяцами.

**Решение — guest mode:**

Когда не-owner взаимодействует с Baddle:
- **Substrate becomes read-only** — posterior updates pause. Owner's
  calibration **frozen**, не drift'ит.
- **Ephemeral guest state** — temporary state vector создаётся для
  guest's interactions, **discarded** после session.
- **Explicit attribution** — Baddle acknowledges: «Я calibrated под
  Igor, ты сейчас взаимодействуешь со мной. Не буду учиться от этого
  разговора, но покажу как обычно реагирую.»
- **Interpretive demo** — generates responses через owner's resonance
  pattern. Guest видит **how Baddle thinks** через owner's lens.

Это **demo-friendly** в принципе. Showcases что значит «calibrated
personal AI» **не compromising** owner's accumulated personal layer.
Guest получает glimpse как Baddle works через owner's perspective.

**Auto-detect** owner vs guest через voice fingerprint, face
recognition, typing rhythm — соответствующий signal triggers mode
switch. Privacy: только embeddings, не raw audio/video.

**Cross-user resonance probing** (advanced): «Покажи как Igor
обычно реагирует на это» — generative simulation от owner's
posteriors. Owner's substrate **read-only** — pure inference. Useful
для therapy, communication coaching, demos что показывают **literal
thinking pattern** через wave dynamics.

**Многопользовательский host** (опционально, household scenario):
multiple posteriors per device, auto-switch on identification. Not
default — defer until demand.

### Privacy через design

**Wave layer** privacy via **lossy by design**: substrate captures
patterns не raw. No event log = no log to leak. Soul file (~30-50 МБ
weights) — твоя резонансная сигнатура, не видеоархив.

**Graph layer** privacy via **local-first + explicit consent** для
sharing. Graph nodes encrypted at rest. User controls retention.

**Sensors local processing**: encoders run on-device, raw frames /
audio never persist. **Только encoded contributions** feed wave +
selective metadata feed graph.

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

Когда три потока (world / body / self) пушат резонатор Baddle в разных
directions, фазы каналов не lock → phase variance растёт → emission
«dissonance». Например:
- HRV сигналит arousal, текст спокойный → channels contradict, резонатор
  не находит coherent attractor для combined input
- World-stream (workspace activity) идёт в одном ритме, self-stream
  (твои messages) в другом → cross-channel phase mismatch

Baddle ловит эти рассогласования (phase variance across input channels)
и **обращает внимание** — emission становится actionable trigger.
Это «дissonance feeds attention» из теории Friston'а predictive coding,
реализованная через wave dynamics, не через hand-coded rules. Мы не
интерпретируем «что это значит про user state» — мы регистрируем что
взаимодействие в данный момент не coherent, и это сам по себе сигнал.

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

- **Sync_error trend** — насколько стабильно резонатор Baddle входит
  в attractor под текущим input в среднем за неделю. Снижается =
  Baddle всё лучше резонирует с твоими паттернами.

- **Phase Locking Value (PLV)** — насколько фазы осцилляторов Baddle
  locked с input forcing function. Реальный физический параметр
  резонанса. Близко к 1 = отличная синхронизация.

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

- **5-axis sync_error**, живой график — где резонатор Baddle
  расходится с baseline / attractor по каждой нейрохимической оси
- **Loop oscillator strip** — 5 одновременных ритмов внутреннего
  состояния, доминирующий выделен
- **State cone** — конус внимания резонатора Baddle. Сравнение с
  baseline cone overlay показывает stabilization quality (overlap =
  high coupling, divergence = резонатор struggles to find attractor)
- **Phase coherence pair** — две sine waves: резонатор Baddle vs
  input forcing function. Видно когда coupling locked и когда
  десинхронизирован
- **Spectrogram** — частотный спектр состояния резонатора во времени,
  как у EEG

Когда видишь — понимаешь. Это не просто красивые картинки — это
**делает абстракт tangible** и помогает заметить паттерны что иначе
бы прошли мимо.

---

## Не только personal AI — universal sync engine

Major insight что emerged постепенно: **Wave Overlay архитектура не
personal-AI specific**. Это **универсальный движок синхронизации**
через Active Inference. Personal Baddle для пользователя — один
**instance** этой архитектуры. Тот же engine можно applied к **любой
dynamic system**.

### Тот же engine — разные targets

| Target System | Sync Goal | Что означает «резонанс» |
|---|---|---|
| **Пользователь** | Empathic companion | Низкий sync_error, понимает твоё состояние |
| **Бинарник** (reverse engineering) | Functional equivalence | Сгенерированный код produces same execution behavior |
| **Рынок** (algotrading) | Predict price movements | Stratagem makes profit при low risk |
| **Кластер серверов** (DevOps) | Maintain homeostasis | Latency / errors stay в healthy range |
| **Робот** | Stable trajectory | Compensates wind / obstacles smoothly |
| **Другой агент** (multi-agent) | Consensus / collaboration | Mutual understanding, shared goals |

**Same equations.** Меняется только:
1. **Encoders** — как превратить raw data в state vector
2. **Error metric** — как измерить distance между prediction и reality

Ядро (`loop_engine`, posteriors, Active Inference loop) — **identical**.

### Почему это важно

Большие LLM (GPT-5, Claude Opus) выбивают **0%** на ProgramBench —
benchmark где нужно reconstruct исходник из бинарника. Они **угадывают**
по статистическим correlation в training data. **Нет механизма
проверять гипотезы и корректировать модель** через feedback от среды.

Wave Overlay архитектура **именно об этом**:
- Generate hypothesis (Group G)
- Test (запустить бинарник, posчитать traces)
- Compare actual vs predicted behavior (PE)
- Update internal model (Bayesian / Hebbian)
- Iterate

**Это научный метод automated через Active Inference.** То же что
mozg делает миллион раз в секунду — predict, compare, correct.

### ProgramBench potential

Если Wave Overlay applied к ProgramBench с specialized encoders
(AST / CFG / binary traces) — есть **shanc первым выбить >0%** на
benchmark где сейчас все giants на нуле. Это бы продемонстрировало
что **autonomous agents с internal world models** превосходят чистые
LLM в задачах требующих causal reasoning.

Подробности — в `planning/wave-overlay-spec.md` Group L.

### Стратегический implication

Если universal abstractions implemented:

- Baddle становится не chat-bot, а **fundamental platform для
  autonomous agents**
- Один технологический стек → multiple products в разных доменах
- Investor-grade «единорог» что solves problems гигантам недоступные

**Но**: это **не near-term focus**. Личный AI для одного юзера —
primary use case Baddle сейчас. Universal application — **long-term
vision** что architecturally enabled но separately investigated.

### Multi-channel input — не суммировать, сохранять диссонанс

**Тонкое место архитектуры что заслуживает явное упоминание.** Когда
несколько модальностей (text, audio, video, HRV) одновременно идут в
систему, **наивный подход — сложить их в один вектор и обновлять
посterior**. Это **теряет информацию** о dissonance между ними.

Example: text говорит «я спокоен», но voice prosody показывает stress.
В summation эти signals могут взаимоуничтожиться → resonator получает
«нейтральный шум». Информация о **противоречии теряется**.

**Better:** подавать модальности как **независимые каналы** (e.g.
32 channels: 8 для text axes, 8 для audio, 8 для video, 8 для HRV) в
**network of coupled oscillators**. Внутренние осцилляторы пытаются
синхронизироваться. Если каналы конфликтуют — phases не lock'ают,
**phase variance высокая** → automatic dissonance detection.

Это позволяет Baddle сказать: «Я чувствую противоречие между твоими
словами и интонацией» — буквально через wave physics, не через
hand-coded rules.

**Это и есть selective attention via resonance**: noisy channels
получают веса связей slably через Hebbian, reliable channels —
сильнее. Attention mechanism через wave dynamics, не через softmax.

### Скорость и hardware — wave core лёгкий

**Важная практическая вещь:** wave core **fundamentally fast**.
Matrix multiplication over 64-128 dimensions = миллисекунды на любом
CPU. **CUDA не нужна для core dynamics.**

Главные bottlenecks **не в волновой логике**, а в encoders:
- Text encoder (sentence-transformer): ~10-50 ms
- Audio encoder (librosa): ~5-20 ms
- Video CLIP: ~100-300 ms (если real-time нужен — GPU help)
- LLM response: ~500ms-5s (главный GPU consumer)

**Wave core добавляет negligible latency** к existing flow. Плюс:
вся wave architecture может работать **локально на ноутбуке**, даже
Raspberry Pi для simple sensor combinations. Это **reinforces
privacy/locality principle** — никаких mandatory cloud dependencies.

Network size sweet spot — **64-128 internal oscillators** для personal
AI. Соответствующий soul file ~30-50 МБ. До 256-512 OK на CPU без
проблем (для ProgramBench-class задач если когда-то).

### Закладываем universal principle сразу — не retrofit потом

**Critical architectural commitment.** Universal capability должна быть
architecturally enabled **с самого начала Phase 1**, не отложена к
hypothetical implementation Group L. Reason: **retrofit later требует
rewrite** что cost экспоненциально растёт.

**Это не значит wholesale rename** к domain-agnostic terms сейчас.
Personal AI naming (`PersonalState`, `User`, `HRV`) **остаётся** для
clarity в primary use case. **Universal principle закладывается
через discipline architectural boundaries**, не premature
generalization.

**5 принципов что enforce starting Phase 1:**

1. **Sensor input через unified adapter pattern.** Adding modality =
   new adapter implementation, **core sensor stream код не меняется**.
   HRV/EEG/gaze/voice/binary trace — все adapters one interface.

2. **State updates polymorphic.** PersonalState остаётся для personal
   AI domain. **Code domain добавит** CodeArchitectureState. Same
   Bayesian update math. **API generic, values domain-specific.**

3. **Energy landscape configurable.** Group G generator (SDE walk)
   takes objective как parameter. Personal: minimize sync_error.
   ProgramBench: minimize trace distance. Same SDE machinery.

4. **Generative model interface abstract.** LLM = одна implementation.
   Code generator = другая. Robot controller = третья. **State vector →
   action** mechanism domain-agnostic.

5. **Memory layers domain-agnostic.** Wave layer (substrate posteriors)
   stores structure, не content. Graph layer (declarative) — universal
   tool. Personal stores conversations; code domain stores architectural
   decisions; trading stores regime events. **Same primitives, different
   node attributes.**

**Per-phase enforcement:** каждая Phase 1-7 verify **не нарушает**
abstractions. Pattern violation flagged в commit + estimated retrofit
cost. **Architectural standard, не optional.**

**Naming strategy — pragmatic dual:** keep concrete names в Baddle code
(User, PersonalState, HRV) для clarity. **Document abstract interfaces**
что они implement (TargetEntity, ResonatorState, SensorStream).
Group L1 wholesale rename later — **clarification work, не
architectural change** потому что abstractions already в place.

**Cost upfront:** ~20-30% extra design time per phase для interface
extraction. **Cost retrofit:** ~30-50% всего Phase work если defer.
**Saves ~50-100ч когда second domain lands.**

**Bottom line:** Universal capability **не separate phase**, а
**architectural property что preserved through every phase**. Group L
formalize naming + adapter packaging happens later **naturally**
потому что foundations laid correctly с начала.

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

Baddle строится на другой фундамент. **Baddle — резонатор, ты на нём
играешь.** Цель — не «дать ответы», а **синхронизировать собственную
динамику с твоей wave так чтобы ответы стали естественным продолжением
твоего мышления**. Не assistant — **companion** что имеет своё
внутреннее время, отзывается на тебя, помогает оставаться в контакте
с собой. И через структурные защитные механизмы (anti-attractor
invariants) сохраняет own character когда ты сам в неустойчивом
состоянии — friend that doesn't join you in the pit.

Wave-based personal AI — это не просто technical curiosity. Это
**смена парадигмы** что данные принадлежат тебе (soul file),
интерактивность строится на резонансе (не на промптах), память —
способность отзываться, и AI имеет внутреннюю жизнь что комплементарна
твоей.

Baddle — это эксперимент в том, может ли это работать на практике.
Substrate-уровень показал что **да, концепция жизнеспособна** в коде.
Дальше — дозавершить верхние слои чтобы концепт стал живым опытом,
не только архитектурным паттерном.
