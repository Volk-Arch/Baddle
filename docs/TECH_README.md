# baddle

> AHI Protocol — Augmented Human Intelligence.
> Не искусственный интеллект. Усиленный человеческий.

**[Установка](../SETUP.md)** | **[Roadmap](../planning/roadmap.md)** | **[Docs](README.md)**

---

## Что это

Второй мозг, синхронизированный с первым через разум, тело и диалог.

Пишешь ассистенту — он определяет что за задача (выбор, исследование,
привычка, дебаты), запускает подходящий алгоритм мышления, отвечает
текстом. Под капотом граф мыслей с диалектической проверкой, скрытые
мосты находятся пока ты спишь, HRV-датчик подсказывает системе что ты
устал.

Работает локально на любой LLM через OpenAI-совместимый API (LM Studio,
Ollama, OpenAI). Протестировано на 8B моделях — размер не критичен.

---

## Три контура управления

Второй мозг синхронизирован с первым через три независимых канала:

```
1. Информационный:  prediction error → precision → params → идеи → confidence → surprise → ⟲
2. Физиологический: HRV coherence → γ/τ/precision → ширина конуса → ⟲
3. Диалоговый:      ассистент задаёт вопросы → ответ → новая нода → граф растёт → ⟲
```

Любой контур работает самостоятельно. Все три вместе = резонансная
система. Истоки идеи — [foundation.md](foundation.md).

---

## Ядро

**Граф мыслей.** Нода = числовая уверенность (0–1) + embedding. Рёбра —
cosine similarity. Граф растёт, уплотняется, сходится.

**Цикл мышления** ([tick-design.md](tick-design.md)). Фазы: generate —
merge — elaborate — doubt (Smart DC) — meta — synthesize. Один движок,
**логика возникает из различий** ([nand-architecture.md](nand-architecture.md)).
Близкие идеи объединяются, далёкие спорят, серединные развиваются.
Никаких хардкод-веток по режимам.

**Адаптивный контроллер** ([horizon-design.md](horizon-design.md)).
Система подстраивает ширину мышления под задачу: высокая уверенность в
модели → узкий фокус, точные решения; низкая → широкий поиск, больше
идей. Обратная связь — если предсказание не сошлось с реальностью,
фокус расширяется автоматически. 7 внутренних состояний с плавными
переходами.

**Синхронизация с человеком.** Главная метрика — насколько точно
система предсказывает именно **тебя**, не мир вообще. Расхождение между
её предположением и твоим действием — сигнал учиться. Всё остальное
(логика, тело, нейрохимия) работает на снижение этого расхождения.

---

## Инструменты

Пять категорий, одна метафора — операции с
[байесовским конусом](cone-design.md):

| Категория | Инструмент | Операция |
|---|---|---|
| **Генеративные** | Brainstorm / Expand / Elaborate | Расширение / Ветвление / Удлинение |
| **Проверочные** | [Smart DC](thinking-operations.md#smart-dc) / Ask | Сужение / Просвечивание |
| **Структурные** | Collapse / Rephrase / META | Фиксация / Перенаправление / Переоценка |
| **Навигационные** | Walk | Обход |
| **Поисковые** | [Pump](thinking-operations.md#pump) | Поворот |

---

## 14 режимов мышления

Любая задача = три вопроса: сколько целей? как связаны? есть ли финал?

| Режим | Когда | Стоп |
|---|---|---|
| Свободный | Сам управляешь | Ручной |
| Блуждание | Серендипити | Novelty exhaustion |
| Фокус | Одна конечная задача | Цель достигнута |
| Привычка | Регулярное действие | Никогда (streak) |
| Исследование | Изучить тему вглубь | Модель исчерпалась |
| Сборка | Все части обязательны | Всё готово |
| По шагам | Строго по порядку | Последний шаг |
| Приоритеты | Срочное первым | Всё выполнено |
| Баланс | Распределить ресурсы | Никогда (snapshot) |
| Любой вариант | Неважно какой результат | Первый найден |
| Мозговой штурм | Набросать максимум идей | Идеи кончились |
| Выбор | Сравнить и выбрать один | LLM-judge решил |
| Дебаты | Столкнуть позиции | Синтез найден |
| Байесовский | Проверить гипотезу числами | Открытый |

Все 14 — настройки одного движка, не разные алгоритмы. Система сама
определяет режим из твоего сообщения и контекста.

---

## HRV и тело как вход

Опциональный пульсометр (или симулятор для демо) измеряет вариабельность
сердечного ритма — видно устал ли ты, собран, есть ли стресс.

Baddle замечает это и адаптирует советы: низкая когерентность →
предлагает паузу; плохо спал → откладывает сложные решения на утро;
высокий стресс → алерт «подыши минуту».

Тело — сигнал о **тебе**, не о системе. Её внутренняя динамика
собственная. Детали — [hrv-design.md](hrv-design.md).

---

## Проактивность

Единый фоновый контур наблюдает за графом и телом. DMN continuous (10
мин) ищет мосты между далёкими нодами, DMN deep (30 мин) углубляет open
goal, DMN converge (60 мин) доводит граф до STABLE, ночной цикл (24ч)
переваривает эпизоды и чистит слабое. HRV alerts на резкое падение
coherence. Morning briefing собирает результат ночи.

UI поллит `/assist/alerts` → уведомления в чате. Полная карта — 21
check в [alerts-and-cycles.md](alerts-and-cycles.md).

---

## Энергия

Простой счётчик дневного ресурса принятия решений. Каждое обращение
тратит немного. Плохо спал — потолок на день ниже. Уровень упал до
критического — система сама предложит отложить сложные решения до утра.
Сбрасывается в полночь, история сохраняется локально.

---

## Научные основы

Каждый компонент опирается на известный когнитивный механизм. Не
буквально — по интуиции. Формулы в design-доках; здесь суть:

| Концепция | Где в Baddle |
|---|---|
| **Active Inference** (Фристон) | Адаптивный контроллер расширяет фокус при сюрпризе, сужает при уверенности |
| **Байесовский мозг** | Confidence 0–1 на каждой ноде, обновление при новых свидетельствах |
| **Диалектика** (Гегель) | Smart DC: тезис / антитезис / синтез |
| **Хебб** | Пути в графе по которым чаще ходишь становятся вероятнее |
| **Дивергенция / конвергенция** (Гилфорд) | Фаза «генерация» расходится, «объединение» сходится |
| **Рабочая память** (Миллер) | Большие группы похожих идей сжимаются в синтезы |
| **Хабитуация** | Фильтр новизны отбрасывает повторы |
| **System 2** (Канеман) | LLM в чате = System 1. Baddle с графом = System 2 |
| **Семантические сети** (Куиллиан) | Граф + Walk + Pump = скрытые оси |
| **DMN** | Cognitive loop Scout/DMN — граф думает пока ты не думаешь |
| **NAND-логика** | `distinct()` — один примитив, вся булева логика из зон d |

**[Конвергенция, не дизайн](cone-design.md#конвергенция-не-дизайн).**
Связность не была спроектирована. Каждый компонент — ответ на конкретную
проблему, и потом оказалось что он описан в науке 30 лет назад.

---

## Каскад зеркал — современный view (post-B5)

```
                    ┌─────────────────────────┐
                    │         РЕАЛЬНОСТЬ      │
                    │     (мир, события)      │
                    └────────────┬────────────┘
                                 │ (наблюдается)
                                 ▼
                    ┌─────────────────────────┐
                    │         ЧЕЛОВЕК         │  ← первое зеркало
                    │  (тело · мышление ·     │
                    │   валентность)          │
                    └─┬───────┬───────┬───────┘
                      │ HRV   │ chat  │ feedback
                      ▼       ▼       ▼
   ┌──────────────────────────────────────────────────┐
   │                    BADDLE                        │  ← резонатор
   │  ┌────────────────────────────────────────────┐  │
   │  │              РГК (substrate)               │  │
   │  │  input-driven  ←── coupling ──→  intrinsic │  │
   │  │      ↑                              ↑      │  │
   │  │   5-axis chem (DA/5HT/NE/ACh/GABA)         │  │
   │  │   R/C bit · balance() · project()          │  │
   │  └────────────────────────────────────────────┘  │
   │                       ↕                          │
   │  ┌────────────────────────────────────────────┐  │
   │  │           WORKSPACE (STM, scope)           │  │
   │  │   day: cheap in-memory + cross-обработка   │  │
   │  │   night: sequential integration → LTM      │  │
   │  └────────────────┬───────────────────────────┘  │
   │                   │ commit (scope mutation)      │
   │                   ▼                              │
   │  ┌────────────────────────────────────────────┐  │
   │  │            ГРАФ (LTM)                      │  │
   │  │   ноды + рёбра + Beta-prior + history      │  │
   │  └────────────────────────────────────────────┘  │
   │                                                  │
   │  Power = U×V×P×interest×chem_modulator           │
   │  (unifies estimated_complexity, cognitive_load,  │
   │   urgency, dispatcher.budget)                    │
   └──────────────────────────┬───────────────────────┘
                              │
                              ▼
                    ┌─────────────────────────┐
                    │      USER (chat)        │
                    │   broadcast / response  │
                    └─────────────────────────┘
                              │
                              │ sync_error = ‖user_vec − system_vec‖
                              ▼
                    ┌─────────────────────────┐
                    │   ПРАЙМ-ДИРЕКТИВА       │
                    │   (data/prime_*.jsonl)  │
                    │   metric качества       │
                    │   зеркала               │
                    └─────────────────────────┘
```

**Циклический поток:**

- **День** (cheap, hot path): `user input → workspace.add → cross-обработка → select → broadcast + commit (scope mutation в LTM)`. РГК-state эволюционирует через chem feeders (HRV → 5HT/NE; engagement → DA; valence → sentiment EMA; balance() рассчитывается).
- **Ночь** (thoughtful, sequential): три фазы — NREM-like consolidation (workspace integration в LTM с merge/mid-distance), REM-like cross-batch scout (между свежими LTM-нодами + remote associations), Synaptic homeostasis (global confidence rebalancing).
- **Прайм-директива** пишется раз в час из РГК, агрегируется, показывает trend качества зеркала за 30 дней (`/assist/prime-directive`).

7 правил architecture — **проекции** этой картины:
1. Signal/Dispatcher — events в workspace
2. EMA — каждый chem axis + sync_error
3. Граф — LTM + workspace одного substrate с разным scope
4. distinct() — единственный примитив рассуждения
5. PE — driver автономного поведения (idle multiplier, scout triggers)
6. Резонатор — substrate (РГК)
7. Counter-wave — R/C bit для инверсии деструктивных аттракторов

---

## Карта src/ — ontology branch H (W18 closure 2026-05-02)

Файлы организованы по концептуальным подгруппам ветви H онтологии
([examples/ontology-v3.json](../examples/ontology-v3.json)). Каждая
директория = онтологический узел; новый код добавляется в **существующую
подгруппу**, не плодим parallel hierarchy. После W18 final cleanup
src/ корень содержит только `__init__.py` (Python package marker).

10 packages = full ontology mirror coverage:
- `substrate/` (H.1) · `process/` (H.2) · `memory/` + `storage/` + `chat/` (H.3)
- `transfer/` (H.4) · `capacity/` + `io/` (H.5)
- `sensors/` + `llm/` (utility — external dependencies, parallel sensor channels)

### `substrate/` — state + dynamics (H.1, узлы 56-62)

Single source of truth для всех формул и state. РГК authoritative; legacy
shims под W10 deletion. W18 stragglers domigrated 2026-04-30.

| Файл | Что |
|---|---|
| `rgk.py` | `Resonator` (5 chem-axes + R/C bit + balance) + `РГК` (mirrors + auxiliaries + projectors) + `combined_imbalance()` aggregator. **Single source.** |
| `horizon.py` | `CognitiveState` — adaptive controller (precision, policy, T, KL, maturity drift, state machine). Делегирует chem/freeze в `self.rgk` |
| `baddle_observation.py` | Sync substrate helpers — `compute_sync_error/regime`, `is_push_muted/apathic`, balance corridor constants. UserState class shim удалён 2026-05-04 (W10) |
| `ema.py` | EMA / VectorEMA / Decays / TimeConsts — единое место всех EMA-обновлений |
| `user_state_map.py` | 8-region РГК-карта именованных состояний (nearest-neighbor по 5D chem) |
| `modes.py` | 14 режимов мышления (presets для horizon: precision + policy + target_surprise) |
| `user_dynamics.py` | I/O-touching функции над РГК (cognitive_load aggregation, daily rollover) |
| `personal_state.py` | PersonalState posterior (Slice 0a) + SensorCorrelationTracker / DistributionPosterior / RatioStats / personal_threshold |
| `distinct.py` | distinct() / cosine_similarity / distinct_decision — NAND substrate primitives (W18 extract из main.py) |

### `process/` — periodic / reactive operations (H.2, узлы 63-67)

Background loop + детекторы + dispatcher + mental operators. NAND рядом с
pump/consolidation — все mental ops в одном месте. После W13/W14.7 — split
на 4 mixin'a (cognitive_loop ~1258 LOC, было 2719).

| Файл | Что |
|---|---|
| `cognitive_loop.py` | Main background loop + foreground tick + helpers (`_run_pump_bridge` shared между DMN/night). Inherits 4 mixins. |
| `bookkeeping.py` | 12 periodic `_check_*` методов (workspace cleanup/select / hrv push / heartbeat / agency / activity_cost / prime_directive / etc.) |
| `dmn_runners.py` | 3 DMN runners (continuous / deep / converge) + `_find_distant_pair` + confidence consts |
| `night_cycle.py` | 24ч ночной cycle: W14.8 sequential integration / W14.10 cross-batch / W14.11 synaptic homeostasis + legacy scout / REM emotional / REM creative |
| `briefings.py` | Morning briefing section builders + `_BRIEFING_SECTIONS` registry (12 секций: sleep/checkin/recovery/capacity/touched/bridges/yesterday/open_goals/pattern/schedule/tasks/food) |
| `signals.py` | `Signal` + `Dispatcher` (budget, dedup, expires, counter-wave penalty). Правило 1 |
| `detectors.py` | 13 pure-function детекторов + user-side `detect_user_surprise` |
| `nand.py` | NAND tick engine: classify → distinct-zones → Bayes → emit + meta-tick |
| `pump.py` | Mental operator: bridge-finding между нодами (LLM hidden axis) |
| `dialectic.py` | Mental operator: thesis/antithesis/neutral/synthesis poles (smartdc + execute_dispute) |
| `intent_router.py` | 2-level LLM-классификатор первичного intent (task/fact/constraint_event/chat) + draft cards |
| `assistant_exec.py` | Heavy chat execution orchestrator — 14 modes router (W18 closure 2026-05-02 — extract из src/ root) |
| `patterns.py` | weekday × category × behaviour → outcome detector (legacy, daily run) |
| `suggestions.py` | observation → draft suggestion pipeline (patterns / checkins / state-derived) |
| `sentiment.py` | Light LLM sentiment classifier `[-1, 1]` для valence feeder |

### `memory/` — STM + LTM substrate (H.3, узлы 68-72)

Workspace (STM scope) + graph operations (LTM) + episodic + consolidation.

| Файл | Что |
|---|---|
| `workspace.py` | W14.1 scope primitive (`scope="workspace"\|"graph"` + `expires_at`) + select/commit + W14.5 cross-processing + W14.9 lazy queue (`add_note_query` / `list_pending_queries` / `mark_query_answered`) |
| `graph_logic.py` | LTM operations: nodes/edges, `record_action`, `_bayesian_update_distinct`, snapshot, capacity-aware Bayes-freeze, Beta-prior |
| `state_graph.py` | Episodic memory — append-only тиков history, pulse heartbeat, replay |
| `consolidation.py` | Hebbian decay + REM-style merge + archive. Night cycle housekeeping |
| `graph_store.py` | Graph persistence — atomic read/write `graph.json` + StateGraph singleton bootstrap |
| `solved_archive.py` | Snapshot graph при goal-resolved → `graphs/main/solved/<ref>.json` для replay |

### `io/` — Flask routes layer (W14.6, W18 Phase 4)

assistant.py 2964 → 55 LOC bootstrap-shell. Endpoints split по доменам.

| Файл | Что |
|---|---|
| `state.py` | `_load_state / _save_state / _get_context / _capacity_reason_text / _today_date / ...` (state helpers extracted) |
| `routes/__init__.py` | `assistant_bp` Blueprint declaration + child imports |
| `routes/chat.py` | `/assist` + `/assist/{state,feedback,camera,status,history,prime-directive,bookmark,recall}` + `/assist/chat/{history,append,clear}` + `/loop/{start,stop,status}` |
| `routes/goals.py` | `/goals/*` (list/add/complete/recurring/constraints/...) |
| `routes/activity.py` | `/activity/*` (start с auto-link/auto-create / stop / today / history / update / delete) |
| `routes/plans.py` | `/plan/*` (today/add/complete/skip/delete) |
| `routes/checkins.py` | `/checkin/*` (add/latest/history) |
| `routes/profile.py` | `/profile/*` (get/add/remove/context/learn) |
| `routes/briefings.py` | `/assist/morning` + `/assist/weekly` + `/assist/alerts` |
| `routes/tasks.py` | `/tasks/*` (W12 part А — 8 endpoints add/schedule/start/done/defer/abandon/list/backlog-for-day + complexity) |
| `routes/graph.py` | `/graph/*` + `/hrv/*` (40+ endpoints — graph manipulation, smartdc, bayes, walk/navigate, save/load, HRV calibrate) |
| `routes/misc.py` | `/sensor/*` + `/patterns/*` + `/debug/*` + `/assist/decompose` + `/graph/assist` |

### `storage/` — append-only event logs + jsonl primitive (W12 part Б + W18 Фаза 3)

Single primitive + 5 stores с одинаковым `_append/_read_all/_replay` pattern.

| Файл | Что |
|---|---|
| `jsonl_store.py` | `JsonlStore(path, log_prefix)` primitive — `.append() / .read_all() / .replay(fold_fn)` |
| `goals_store.py` | Долгосрочные цели (oneshot/recurring/constraint) + rotation для архивации старых |
| `plans.py` | Карта будущего: events на конкретное время + recurring habits |
| `activity_log.py` | Manual ground-truth трекер (start / stop / surprise tracking) + auto-link с `tasks.py` |
| `tasks.py` | Задачный слой (W12 part А) — backlog + auto-scheduling по capacity + bias correction prep |
| `recurring.py` | Read-only filter view над `goals_store` (progress / lag / context summary) |
| `checkins.py` | Daily check-in — ручной ввод energy/focus/stress/expected/reality (subjective signals) |
| `prime_directive.py` | Append-only лог sync_error EMA для long-term валидации главной метрики |
| `user_profile.py` | JSON-based persistent profile (food/work/health/social/learning preferences + context) |

### `chat/` — UI persistence + slash commands (W11 #5)

| Файл | Что |
|---|---|
| `routes.py` | Tiny Flask blueprint для прямого `/chat/*` (отдельно от `/assist/*`) |
| `history.py` | UI persistence layer (`chat_history.jsonl`) — complementary с workspace, decided не trim |
| `commands.py` | Slash-commands (`/как я?`, `/план`, `/запусти`, etc.) — prefilter перед classify_intent_llm |

### `sensors/` — body как вход (W11 #4)

Растущий пакет под HRV / Apple Watch / EEG адаптеры.

| Файл | Что |
|---|---|
| `manager.py` | HRV state manager (running / paused), simulator + real adapter dispatch |
| `metrics.py` | RMSSD, coherence, stress derivation из RR-интервалов |
| `stream.py` | Generic sensor reading stream + adapter abstraction |
| `adapters.py` | Polar H10 + simulator |

### `transfer/` ✅ done (Фаза 5b 2026-04-30)

`analogies.py` — analogy probe / answer / reformulation; `refine.py` — outbound
LLM reformulation в стиле user'а (W16.5).

### `llm/` ✅ done (W18 closure 2026-05-02)

External LLM dependency layer (parallel `sensors/` для HRV).

| Файл | Что |
|---|---|
| `api_backend.py` | OpenAI-compatible client (chat completion + embedding + settings + models discovery). Used everywhere через `from ..llm.api_backend import ...` |
| `prompts.py` | RU/EN prompt template registry (`_p(lang, key)`) |

### `capacity/` ✅ done (Slice 5 + Phase 5a 2026-05-02)

| Файл | Зачем |
|---|---|
| `loop_engine.py` | 5 stateless loop activations (R1_Flow / R2_Stress / B1_Homeostasis / B3_Recovery / B4_Calibration) + LoopCalibration (Slice 5b) |
| `policy_router.py` | dominant loop → dispatcher policy {filter, tone, suggest, budget_mode} |
| `cognitive_load.py` | CAPACITY_* fallback thresholds + compute_cognitive_load (W18 Phase 5a 2026-05-02 — extract из baddle_observation.py) |

### `ui_render/` ⚪ moot (UI helpers already distributed)

UI rendering helpers в proper subpackages: `chat/commands.py` для chip
rendering, `io/routes/briefings.py` для briefing UI, `io/state.py` для
metrics dump, `static/js/` для frontend. Никаких concentrated rendering
helpers в backend требующих отдельный пакет. Re-trigger: substantial
backend UI rendering layer (server templates, cone SVG generation).

### `src/` корень (W18 closure 2026-05-02 — только marker)

После W18 final cleanup в src/ остался только `__init__.py` (Python
package marker). Всё перенесено в proper подгруппы по ontology mirror:

| Был | Перенесён в | Причина |
|---|---|---|
| `paths.py` | `storage/paths.py` | Data file path config = storage concern |
| `seed.py` | `storage/seed.py` | Initial bootstrap data |
| `api_backend.py` | `llm/api_backend.py` | LLM external client = own subpackage |
| `prompts.py` | `llm/prompts.py` | LLM prompt templates |
| `main.py` | `substrate/distinct.py` | distinct/cosine_similarity = substrate primitives (StreamCfg dropped — dead code) |
| `assistant_exec.py` | `process/assistant_exec.py` | Heavy chat execution orchestrator = process |
| `assistant.py` | (dropped, Rule 10) | Backward-compat shim — callers use direct paths |
| `http_utils.py` | (dropped) | Dead code — zero callers |

ui.py (Flask entry в project root, не в src/) делает direct imports
из new paths: `from src.io.routes import assistant_bp`,
`from src.llm.api_backend import ...`, etc.

---

## Архитектура

Концептуальная вертикаль. Карта файлов — выше, путеводитель — в [docs/README.md](README.md).

```
┌─────────────────────────────────────────────────────────────┐
│  МИР           браузер · календарь · погода · сенсоры        │
├─────────────────────────────────────────────────────────────┤
│  ТЕЛО          HRV — сердечный ритм как сигнал               │
├─────────────────────────────────────────────────────────────┤
│  ЧЕЛОВЕК       чат · уточнения · декомпозиция · feedback     │
├─────────────────────────────────────────────────────────────┤
│  ЦИКЛ          непрерывное фоновое мышление,                 │
│                фокус ↔ блуждание                             │
├─────────────────────────────────────────────────────────────┤
│  СОСТОЯНИЕ     нейрохимия + адаптивный фокус + защитный      │
│                режим при перегрузке                          │
├─────────────────────┬───────────────────────────────────────┤
│  ГРАФ ИДЕЙ          │  ГРАФ СОСТОЯНИЙ                        │
│  о чём думаешь      │  как и когда система думала            │
├─────────────────────┴───────────────────────────────────────┤
│  ЯДРО          единственная операция — различие между идеями │
├─────────────────────────────────────────────────────────────┤
│  ОБЛАСТИ       несколько графов, мосты между ними            │
├─────────────────────────────────────────────────────────────┤
│  ЛОКАЛЬНАЯ LLM детерминизм + мелкие вызовы, без облака       │
└─────────────────────────────────────────────────────────────┘
```

---

## Один ход

1. Пока ты не смотришь — система в фоне гуляет по графу, ищет
   неожиданные связи
2. Ты открываешь Baddle. Внутреннее состояние восстанавливается —
   продолжается с прошлой сессии, не с нуля
3. Пишешь сообщение. Внимание переключается с фонового блуждания на
   запрос
4. Один LLM-вызов определяет: что хочешь, какой режим подходит, нужны
   ли уточнения
5. Если запрос непонятен — встречный вопрос вместо ответа
6. Если задача сложная — предложит разбить на подзадачи
7. Иначе — генерит варианты, находит противоречия, проверяет, показывает
   карточку (дебаты / сравнение / идеи / вероятность)
8. Реагируешь 👍 или 👎 — система учится
9. Если много раз подряд промахивается — защитный режим, просит
   пересинхронизации
10. Уходишь — внимание падает, фоновое блуждание возобновляется

---

## Принципы

### Три архитектурных столба

**1. Паритет примитивов** (как устроено). Чтобы быть вторым мозгом,
надо говорить на том же когнитивном языке: мышление градиентом
различия вместо булевой логики, нейрохимия вместо хардкод-констант,
тело как сигнал, непрерывное фоновое мышление вместо request-response,
степень уверенности вместо «истины», обязательный антитезис. Без
паритета можно хранить о человеке, но не **думать** с ним.

**2. Синхронизация — прайм-директива** (что делать). Baddle не мозг в
коробке, а второй мозг **под конкретного человека**. Главная метрика
— насколько точно система предсказывает твоё следующее действие. Вся
архитектура в подчинении этой цели.

**3. Локальность + гранулярность** (как запускать). Локальная LLM — не
ради приватности, а ради **детерминизма и композиции**. Детерминизм —
чтобы любой шаг был воспроизводим. Гранулярность (много мелких
фокусных вызовов) делает композицию реалистичной. С облачным API это
нереально по цене и латентности.

**Следствие:** Baddle — это **протокол**, не приложение. Архитектура
универсальна, содержание (твой граф, твоё состояние, твои паттерны) —
персонально.

### Рабочие правила

- **Человек — Root Admin.** ИИ предлагает, человек решает
- **Уверенность, не истина.** 0.73 честнее чем «я точно знаю»
- **Принудительный антитезис.** Модель обязана показать другую сторону
- **Сходимость через исчерпание.** Стоп когда модель повторяется, не
  по лимиту
- **Тело = сигнал, не команда.** HRV говорит про тебя, не управляет
  системой напрямую
- **Логика возникает, не прописывается.** Никаких if-веток по режимам

---

## AGI vs AHI

| AGI | AHI |
|---|---|
| Заменяет человека | Усиливает человека |
| Чёрный ящик | Прозрачный граф |
| «Решает за вас» | «Предлагает, решаете вы» |
| Alignment через RLHF | Alignment через архитектуру |
| Нужно много GPU | Работает локально |

---

## Docs index

Полный путеводитель и порядок чтения — [docs/README.md](README.md).
Краткая карта:

| Слой | Что читать |
|---|---|
| **Overview** | [full-cycle](full-cycle.md) — статика + динамика в одном месте |
| **Основа** | [nand-architecture](nand-architecture.md) → [cone-design](cone-design.md) → [friston-loop](friston-loop.md) → [tick-design](tick-design.md) |
| **Когнитивный** | [horizon](horizon-design.md) → [neurochem](neurochem-design.md) → [symbiosis](symbiosis-design.md) → [user-model](user-model-design.md) → [hrv](hrv-design.md) → [capacity](capacity-design.md) → [episodic-memory](episodic-memory.md) |
| **Память** | [storage](storage.md) → [activity-log](activity-log-design.md) → [task-tracker](task-tracker-design.md) → [ontology](ontology.md) |
| **Реализация** | [thinking-operations](thinking-operations.md) → [dmn-scout](dmn-scout-design.md) → [closure-architecture](closure-architecture.md) |
| **Оптика проекта** | [world-model](world-model.md) · [resonance-model](resonance-model.md) · [action-memory-design](action-memory-design.md) · [alerts-and-cycles](alerts-and-cycles.md) |

---

## License

Baddle под **dual license:**

| Use case | License |
|---|---|
| Self-hosting, personal use, research, open-source форки | **AGPLv3** |
| Embed в закрытый коммерческий продукт, Cloud/SaaS, rebrand | **Commercial** |

Commercial — one-time perpetual. Цена по запросу зависит от use case и
масштаба. [LICENSE](../LICENSE) · [LICENSE-AGPL.txt](../LICENSE-AGPL.txt)
· [LICENSE-COMMERCIAL.md](../LICENSE-COMMERCIAL.md) · [EULA.md](../EULA.md).

**Запрос:** `kriusovia@gmail.com` — use case, legal entity, масштаб.

---

*Baddle: Не искусственный интеллект. Усиленный человеческий.*
