# Workspace — рабочая память между генерацией и графом

Между divergent generation (детекторы, scout, brief, chat reply) и committed graph живёт **workspace** — короткий слой активной обработки. Это не очередь сообщений и не буфер: это пред-сознательное пространство где кандидаты могут быть обработаны между собой до broadcast'а в чат и graph.

В существующей архитектуре workspace **отсутствует**: каждый источник либо emit'ит сразу, либо теряется. Это делает Baddle чисто реактивной — detect → emit, без cross-кандидатной обработки и без «дать настояться».

---

## Откуда идея

Принцип автора (2026-04-27): **«не ограничиваем систему в действиях, но выбираем из того что она сделала»**. Дивергенция → конвергенция как универсальный паттерн ([universe-as-git § Глава 8](universe-as-git.md)). Сейчас дивергенция есть (13 детекторов, scout, briefings, observation, dmn-bridge), конвергенция — нет: каждый источник встроен в свой UI-путь.

Параллель в когнитивной науке — **Global Workspace Theory** (Bernard Baars, 1988): сознание как broadcast в общее пространство, куда бессознательные процессы конкурируют за доступ. Победитель broadcasts → доступен всем. У Baddle workspace выполняет эквивалентную роль: разные источники соревнуются и при необходимости синтезируются перед commit'ом в граф и чат.

---

## Что это даёт

**Cross-кандидатная обработка.** Если 3 sync_seeking накопились с похожим тоном за час — scout видит паттерн «юзер молчит вечерами», и вместо трёх отдельных alert'ов Baddle выдаёт один **insight** с высокой urgency. 5 observation_suggestions с overlapping topic — consolidate в один summarized message. Это **не** post-hoc фильтр, это активная обработка.

**Темпоральный буфер.** Low-urgency кандидаты не теряются если момент не подошёл. Scout-мост может ждать в workspace до часа — пока не появится контекст где он уместен (юзер вернулся к теме / morning briefing включает related insight / SmartDC выбирает его как ответ).

**Низкий barrier на новый источник.** Добавил callsite `workspace.add(...)` — всё остальное (timing, dedup, синтез, селекция) приходит автоматически из существующих graph operations.

**Single source of truth для chat output.** Debug проще: «почему Baddle написал X сейчас?» — `workspace_buffer.jsonl` показывает кандидатов, селекцию, причину commit'а.

---

## Архитектурный принцип

Workspace — **не отдельная подсистема**, это **temporal scope над графом**. Реализация: ноды графа с `scope="workspace"` и `expires_at`. Все существующие graph operations работают:

| Операция | Что делает в workspace |
|---|---|
| `distinct(a, b)` | мера сходства между кандидатами — для dedup и кластеризации |
| pump scout | находит мост между накопленными кандидатами → новый кандидат-insight |
| SmartDC | decision при overlapping content — какой кандидат resonant с текущим состоянием |
| consolidation (REM-style) | сливает similar entries в один summary |
| confidence + Beta-prior | каждый кандидат имеет evidence accumulator |

Это выражение [Правила 3](architecture-rules.md#правило-3--любое-знание-это-нода-графа) — **любое знание это нода графа**. Workspace не нарушает правило, расширяет его: знание может иметь разный `scope`. Long-term (graph) и short-term (workspace) живут в одном substrate с разным TTL.

---

## API живой реализации

[src/memory/workspace.py](../src/memory/workspace.py) — public functions:

| Function | Что делает |
|---|---|
| `add(actor, action_kind, text, urgency=0.5, ttl_seconds=3600, accumulate=True, dedup_key=None, context=None, extras=None) → int` | Создать workspace-ноду через `record_action(scope="workspace", expires_at=now+ttl)`. `dedup_key` — повторный add с тем же key возвращает существующую pending-ноду. `accumulate=True` triggers cross-processing на N similar (см. ниже). |
| `record_committed(actor, action_kind, text, urgency=0.5, accumulate=False, ttl_seconds=3600, dedup_key=None, context=None, extras=None) → Optional[int]` | `add()` + immediate `commit()`. Один helper для explicit-emit источников (chat msgs, alerts, briefings) — нода живёт в workspace миллисекунды, потом promote в LTM. Swallow exceptions. |
| `list_pending(now=None) → list[dict]` | Все workspace-ноды с `expires_at > now`. |
| `select(now=None, max_emit=1) → list[int]` | Convergence rule: drop expired → immediate (`accumulate=False`) preempt → push-mute penalty (см. ниже) → urgency-sort → top-`max_emit`. Не мутирует. |
| `commit(node_indices) → int` | Promote workspace-ноды в LTM: `scope="graph"`, `expires_at=None`, `committed_at=now`. Returns count actually promoted. |
| `archive_expired(now=None) → int` | Workspace-ноды с истёкшим TTL → `scope="archived"`. Не удаляются (post-hoc trace). |
| `archive_by_dedup(dedup_key) → int` | Workspace-ноды с `dedup_key` → `scope="archived"`. Используется при «отозвать probe» когда юзер ответил (W16.2 `/analogy/answer`). |
| `list_recent_alerts(since_ts) → list[dict]` | UI poll path (`/assist/alerts`): committed `actor='baddle'` ноды с `severity` field + `committed_at > since_ts`. Заменяет legacy `_alerts_queue`. |
| `list_recent_bridges(since_ts=0.0, limit=10) → list[dict]` | DMN/scout findings: committed action nodes с `action_kind ∈ BRIDGE_KINDS`. Sort `committed_at` desc. Заменяет `_recent_bridges` deque (W14.5c-3). |
| `synthesize_similar(node_idxs) → Optional[int]` | N pending ноды → 1 синтезированный кандидат (text concat + max urgency + first source's severity). Sources mark'аются `superseded_by`. |
| `_maybe_cross_process(action_kind)` | Если ≥ `THRESHOLD_SIMILAR_CANDIDATES` (=3) pending `accumulate=True` ноды одного `action_kind` без `synthesized_from` / `superseded_by` — auto-trigger `synthesize_similar`. |

### W14.9 — Lazy LTM recall queue

Дневной hot path не делает broad LTM recall на каждое user-message; вместо — opt-in note-query на committed-ноде, обработать W14.8 ночью.

| Function | Что делает |
|---|---|
| `add_note_query(node_id, query_text, source="execute_deep") → bool` | Прикрепить query (≤300 chars) к `node["notes"]["queries"]`. Trigger: max_tokens cap'нул retrieval, или low-confidence ответ — note query, ночью обработается. |
| `list_pending_queries() → list[(node_idx, query_idx, query_dict)]` | Snapshot всех unanswered queries — input для W14.8 batch processing. |
| `mark_query_answered(node_id, query_idx) → bool` | После того как W14.8 повесил answer в next-morning workspace. |

**Status:** ✅ closed 2026-05-02. Wiring A — `/assist/recall` endpoint (synchronous, source `explicit_recall`). Wiring B — `execute_deep` exit-by-stall/max_steps вешает query на goal node (source `execute_deep_stall_safety` / `execute_deep_max_steps_reached`), [src/assistant_exec.py § final_collapse](../src/assistant_exec.py). Wiring C — `/assist` reply через `is_low_confidence_reply(text)` ([src/process/detectors.py](../src/process/detectors.py)) вешает query на committed reply (source `assist_low_conf`).

### Constants

```python
PUSH_KINDS = frozenset({
    "alert", "observation_suggestion", "sync_seeking", "dmn_bridge",
    "scout", "brief_morning", "brief_weekly", "overnight_insight",
    "analogy_probe",
})  # action_kinds которые получают counter-wave penalty при push_muted

COUNTER_WAVE_PENALTY = 0.3
DEFAULT_TTL_SECONDS = 3600.0           # 1 час
THRESHOLD_SIMILAR_CANDIDATES = 3       # cross-processing trigger threshold

BRIDGE_KINDS = frozenset({
    "dmn_bridge", "scout_bridge", "dmn_deep",
    "dmn_converge_pump", "dmn_converge_synthesis",
})  # для list_recent_bridges
```

### Push-mute mechanic

`select()` берёт `is_push_muted(rgk)` (`mode == 'C'` OR `balance() > 1.5`) — если True, `_effective_urgency` understanding: `u -= COUNTER_WAVE_PENALTY` для `action_kind ∈ PUSH_KINDS`. Counter-wave (mode) и гиперрезонанс (balance) — два независимых триггера одной подавляющей логики.

### Night cycle integration

[src/process/night_cycle.py:_integrate_workspace](../src/process/night_cycle.py) — Phase 1 ночного cycle вызывает workspace processing на pending nodes (sequential integration, см. ниже § «Ночной режим»).

### Composite quality(N)

[`night_cycle._quality(node)`](../src/process/night_cycle.py) — weighted sum по 4 каналам, заменил MVP «quality = urgency only»:

| Канал | Вес | Что измеряет |
|---|---|---|
| `urgency` | 0.45 | Primary push signal — dominant вес |
| `recency` | 0.25 | `exp(-age_h × ln(2) / 24h)`, half-life 24h — newer = relevant для night integration |
| `evidence` | 0.20 | `min(1, len/5)` — supports/contradicts items через `_bump_evidence` |
| `references` | 0.10 | `min(1, len/3)` — overnight_insight refs / synthesized_from |

Sort by `_quality(node)` desc. `WORKSPACE_QUALITY_THRESHOLD=0.2` cut-off. **Semantic shift:** свежая low-urgency нода больше НЕ archive'ится автоматически (recency вытягивает); stale low-urgency без evidence/refs archive как раньше.

---

## Кратковременная и долговременная память

Это закрывает разрыв между cognitive ambition и текущей архитектурой. Сейчас Baddle не имеет working memory — только LTM (граф). Это значит:

- Нет места **подержать** мысль до publication.
- Нет cross-источниковой обработки до commit.
- Каждый detect → immediate emit или потеря.

Workspace вводит **STM-слой**:

| Слой | Срок жизни | Содержимое |
|---|---|---|
| **Workspace (STM)** | минуты-часы | кандидаты в публикацию, активная обработка, cross-merge |
| **Граф (LTM)** | пермаментно (с consolidation/pruning) | committed мысли, узлы целей, action memory |

**Перенос STM → LTM** — это уже существующая `consolidation.py` логика, переосмысленная: ночной cycle забирает workspace-ноды которые **выжили** (frequent access, used in synthesis, accumulated supporting evidence) и переводит их в LTM (убирает `expires_at`). Остальные expire или archive — отбор по тем же hebbian-принципам что в [world-model § Естественный отбор мыслей](world-model.md).

Это закрывает старый Backlog #11 «Оперативная vs долговременная память» (✅ done 2026-04-30 — see memory snapshot) — естественное следствие workspace-as-scope, не отдельная подсистема.

---

## Дневной и ночной циклы — асимметрия по стоимости

**Дневной режим — дешёвый и быстрый.** Много внешних входов (user msg, HRV, sensors, alerts), всё нужно обрабатывать предиктивно по Bayes. Работа с LTM здесь **дорогая**: embedding RAG на каждое user-msg добавляет latency и грузит hot path. Большинство ответов и так не требуют deep context — bayesian update + chem feeders справляются.

**Ночной режим — медленный и thoughtful.** Юзер не ждёт ответа, hot path пустой. Можно позволить per-node integration: сейчас одна workspace-нода, посмотрим где её место в LTM, найдём похожие, сольём или сошлёмся, в процессе **естественно** обнаружим mid-distance связи — это и есть insight'ы.

Параллель — memory replay в hippocampus during sleep (Wilson & McNaughton, 1994): hippocampal neurons reactivate experiences пошагово, transfer in cortex; в процессе reactivation обнаруживаются cross-experience patterns. У Baddle тот же паттерн без необходимости имитировать мозг — просто оказывается, что cheap-day / thoughtful-night = best resource allocation для LLM-based system с asymmetric workloads.

### Дневной режим — минимум LTM

```
user input → workspace.add(immediate)
           → cross-обработка между similar workspace-кандидатами
             (всё in-memory, без LTM hops)
           → select() → broadcast в чат + commit в граф (просто scope mutate,
             без integration с LTM)
           → workspace-нода может оставить «note для ночи»: «I need context
             about X» — query queue
```

LTM **не активируется** на каждое сообщение. Workspace работает с тем что уже в нём (включая ранее активированные ноды) + chem-state RGK. Если ответ требует deep context — это **explicit path**: либо `execute_deep` (юзер запросил deep mode), либо высокий `_check_user_surprise` сигнал — тогда RAG включается explicitly.

«Lazy queue» pattern: workspace может зафиксировать `note: "need context: X"` на committed-ноде. Эти notes — **input для ночного processing**, не immediate side-effect.

### Ночной режим — sequential integration

Юзер спит (или `_idle_multiplier > threshold`). Один проход по workspace-нодам, **по одной**:

```
для каждой ноды N в scope="workspace" с quality (evidence/references/recency):
    если quality < threshold:
        archive (или soft-delete)
        continue

    # Cheap embedding search в LTM один раз
    similar = nodes_near(N.embedding, k=20)

    if есть очень близкая (distance < merge_threshold):
        merge: link N → similar[0], increment evidence
        N сама не promotes, но усиливает existing
    elif есть mid-distance patterns (distance в [merge_th, related_th]):
        # ← здесь рождаются insight'ы естественно
        record edge "related_to" между N и mid-distance neighbors
        если mid-distance пара особо resonant → отдельный insight-кандидат
    else:
        # уникальная мысль
        promote N: scope="graph", expires_at=None

    обработать noted queries (если N имела «need context: X»):
        запросить LTM, повесить answer в next-morning workspace
```

Это **NREM consolidation + REM insight emergence в одном проходе**. Не два отдельных cycle'а — insight'ы **emerge** в integration, не ищутся отдельно. Дешевле и elegantнее.

**Почему mid-distance ноды = insight'ы.** Близкие — уже известно (просто merge). Далёкие — unrelated (просто ignore). Mid-distance — semantically resonant но **не уже соединены** — это значит между ними существует связь, которую система ещё не записала. Запись = **новый edge в графе** + потенциальная карточка «вот здесь есть параллель» в утренний briefing.

### Утренний briefing

После ночного pass workspace warm:
- Promoted-LTM ноды (новые в графе)
- Insight-кандидаты с edges «related_to» (mid-distance discoveries)
- Answer'ы на noted queries из вчера
- Existing morning_briefing logic + раздел «Ночные находки»

Если quality insights высокая — briefing глубже. Если низкая (ничего интересного нашлось) — briefing обычный.

### Циклический поток

```
DAY:
  user input → workspace (in-memory, cheap)
            → cross-обработка similar
            → select → broadcast + commit (scope mutation)
            → опционально: note "need context X"

NIGHT (когда _idle_multiplier > threshold):
  Phase 1 — Sequential integration (memory replay):
    для каждой workspace-ноды:
      embedding search в LTM (cheap для одной ноды)
      merge / mid-distance edge / promote
      insight'ы emerge из mid-distance находок
      process noted queries

  Phase 2 — Cross-batch scout (REM-style remote associations):
    today's batch = свежие promoted-ноды
    pump.scout(today's batch ↔ today's batch + random LTM sample)
    found bridges с quality > threshold → next-morning insight cards

  Phase 3 — Synaptic homeostasis (overall calibration):
    global confidence decay × 0.95 на ВСЕХ LTM-нодах
    touched_today nodes: restore × (1/0.95) — net stable
    rarely-touched: net decay → archive когда упадёт ниже threshold
    эффект: bandwidth освобождается для нового, важное удерживается

NEXT MORNING:
  workspace warm с promoted LTM + insight-кандидаты + answers + cross-batch
  briefing включает «Ночные находки»
```

**Phase 2 — почему важна.** В Phase 1 каждая новая нода смотрит в **существующий** LTM. Но если за день поступили 10 нод на смежные темы — связи между ними самими пропускаются. REM-style scout (Walker, Stickgold) ищет именно «remote associations» — то что днём казалось разным, а ночью оказывается связано.

**Phase 3 — почему важна.** Synaptic homeostasis (Tononi & Cirelli, 2014): sleep balances synaptic strengths which were upregulated during waking, чтобы предотвратить saturation и освободить bandwidth для нового материала. Hebbian decay per-node у нас есть; здесь — **systemic rebalancing**. Net effect: рутинные/часто-используемые ноды стабильны, забытые медленно decay → archive. Это **предотвращает раздувание графа** при долгой работе.

### Прогностическая сила

Схема **предсказывает** наблюдаемые feedback loops:
- Хороший сон (по HRV) → длиннее ночной cycle → больше workspace-нод integrate → утро с глубоким briefing.
- Плохой сон → ночной cycle прерывается → workspace overflow → промахи insights.
- Хроническое overflow workspace днём → archive вместо promotion → потеря потенциальных insights.

Эти связи валидируются через `data/prime_directive.jsonl` aggregate (HRV recovery × overnight insight count × next-day sync_error).

### Что это **не**

- Не имитация мозга. Параллель memory replay — описательная (helps говорить про систему), не цель.
- Не симуляция сна. Ночной cycle — реальная background work, не dream-generation.
- Не предположение что юзер спит. Активируется по `_idle_multiplier > threshold` — независимо от ночь/день. Если юзер работает в 3 утра — продолжается дневной режим.

---

## Селекция и broadcast

Cycle workspace → chat:

1. **Add.** Источник вызывает `workspace.add(candidate)`. Кандидат — нода графа с `scope="workspace"`, `expires_at`, `urgency`, `accumulate` flag, `dedup_key`, `metadata`.

2. **Process** (опционально, periodic). При накоплении similar candidates — scout/SmartDC/consolidation работают над ними как над любыми нодами графа. Результат — новый кандидат с reference на исходные.

3. **Select.** Convergence rule: drop expired → immediate-flag preempts → counter-wave penalty (если `r.user.mode == 'C'` push-style получают −0.3 urgency) → budget per window → urgency-sort → top-K.

4. **Broadcast.** Selected → ноды графа меняют `scope="workspace"` на `scope="graph"`, теряют `expires_at`. Это и есть «commit в LTM». Параллельно — отправка в chat history (UI poll-able через `/chat/recent`).

Источники, по умолчанию:

| Источник | accumulate | urgency | Когда select |
|---|---|---|---|
| User message | False | 1.0 | immediate |
| `/assist` reply | False | 1.0 | immediate (на user-message) |
| Critical alert (zone_overload, plan через 5 мин) | False | 0.85+ | immediate |
| Morning/weekly briefing | True | 0.6 | next select cycle |
| Scout / dmn-bridge | True | 0.4 | budget per hour |
| Observation suggestion | True | 0.5 | budget |
| Sync-seeking | True | 0.3-0.7 | budget, скейлится по silence |

User message проходит через тот же workspace, просто immediate — нет специального path.

---

## Связь с другими каркасами

- [Signal/Dispatcher (Правило 1)](architecture-rules.md#правило-1--любое-событие-к-юзеру-это-signal). Dispatcher остаётся для UI-overlay alerts (баннеры в шапке вне chat-ленты). Workspace — chat-history convergence. Возможна полная унификация — решить после prototype.
- [Action Memory](action-memory-design.md). Workspace-кандидаты могут стать action-нодами при commit (если actor=baddle). Outcome-tracking работает после broadcast (как сейчас).
- [Friston-loop / PE (Правило 5)](architecture-rules.md#правило-5--pe-единственный-драйвер-автономного-поведения). Workspace накопление = форма PE: чем дольше кандидат не пробивается в broadcast, тем выше его pressure (через urgency growth). Можно ввести linear ramp как у silence_pressure.
- [DMN/REM (`pump` + `consolidation`)](world-model.md). Workspace становится их естественным **target**: ночной cycle прогоняет workspace-ноды через те же scout/REM операции, transfer в LTM выживших.

---

## Что это **не**

- **Не messaging queue.** In-process буфер с jsonl persistence для restart-safety.
- **Не замена Signal/Dispatcher.** Dispatcher для UI overlay alerts может остаться (или мигрировать — TBD).
- **Не отдельная подсистема.** Это scope-flag над существующим графом + temporal TTL.
- **Не «всё через граф».** Не повтор neon NAND-experiment 2026-04-24 (TODO Backlog meta-наблюдение). Это конкретное расширение: добавить scope, не унифицировать всё в граф.

---

## Архитектурные решения (отклонения от изначального дизайна)

Реализация W14.1-W14.11 (2026-04-29 → 2026-05-02) показала где исходный дизайн встретил реальность. Сохраняем для понимания «почему так, а не иначе»:

1. **`source` field → `action_kind` taxonomy.** Изначально планировался отдельный `source` field на workspace-нодах. Заменён на единую Action Memory taxonomy (`action_kind`: user_chat / baddle_reply / brief_morning / sync_seeking / observation_suggestion / dmn_bridge / etc.). Согласует с [Правилом 6](architecture-rules.md) — единый taxonomy событий, без parallel taxonomy.

2. **`actor` расширен `baddle` → `baddle | user`.** Изначально workspace был только для baddle-side decisions. Реальность: `user_chat` тоже идёт через workspace для cross-processing над user msgs (3 повторяющихся sync_seeking → один insight). Single path для всех events.

3. **`commit()` не пишет parallel jsonl.** Изначально планировался `data/chat_log.jsonl` для UI delivery. Реальность: scope mutation only — UI читает committed actions через `list_recent_alerts` / `list_recent_bridges` graph queries. Single source of truth (граф). Параллельный `chat_history.jsonl` остаётся для UI presentation (msg + card formatting), но это complementary layer ([src/chat/history.py](../src/chat/history.py)).

4. **Briefings/bridges immediate, не accumulating.** Изначально `accumulate=True, urgency=0.6, ttl=3600` — накопление через select cycle. Реальность: briefings = explicit user POST request (`/assist/morning`, `/assist/weekly`); bridges produced через explicit `pump.scout` calls — нет потока кандидатов для накопления. Immediate `record_committed` adequate. Если позже появится auto-morning brief / background scout каждые 5 мин — переключим на accumulating path.

5. **Generic `synthesize_similar` (W14.5), per-kind strategies deferred.** Изначально per-kind: `pump.scout` для sync_seeking, `consolidation._collapse_cluster_to_node` для observation_suggestion, SmartDC для alerts. Реальность: generic text-aggregation для всех kinds (text concat + max urgency + first source's severity). Per-kind переключение по `action_kind` — work для будущих волн когда будут реальные accumulating flows за пределами `observation_suggestion`. Loop protection через `synthesized_from` + `superseded_by` filters в candidates pool.

6. **Composite quality(N) — все 4 канала, не только urgency.** MVP archive cutoff был `urgency < 0.2`. Replaced 2026-05-02 на weighted composite (см. § Composite quality(N) выше). Power formula closed (Slice 5) → исходный blocker rationale (W15 territory) снят.

7. **W14.9 lazy LTM recall — все 3 wiring закрыты.** Wiring B (execute_deep) и C (assist low-conf) изначально ждали W15 Power.cogload + W16 analogy injection. После Slice 5 closure cogload_pressure доступен через `rgk.capacity()`; uncertainty markers уже детектируются `is_low_confidence_reply` / `text_surprise_score`. Решено не ждать energy-driven retrieval gate — exit_reason достаточен как сигнал «hot path не сошёлся».

---

## Решённые архитектурные вопросы

5 вопросов исходного дизайна — все имеют resolution в живой реализации:

| # | Вопрос | Resolution |
|---|---|---|
| 1 | Workspace vs Dispatcher — слить или раздельно | **Hybrid kept.** Dispatcher остаётся как pre-emit gate (counter-wave/budget/dedup/expired для non-accumulating); accumulating bypass'ят counter-wave+budget (workspace.select их применяет на pending), но keep dedup+expired в Dispatcher. См. W14.3 в git log. |
| 2 | `accumulate=True/False` — hardcoded или driven `r.user.mode` | **Hardcoded per source + push-mute mechanic.** `accumulate` задаётся источником (immediate для critical alerts / chat reply, accumulating для observation suggestions). Mode `C` влияет через `is_push_muted(rgk)` (см. § Push-mute mechanic) — penalty на `_effective_urgency`, не на `accumulate` flag. |
| 3 | Persistence overhead на add/select/commit | **In-memory `_graph` only.** Workspace nodes живут в общем `_graph["nodes"]` с `scope="workspace"`, persistence через consolidation/save flow (как обычные ноды). Нет separate jsonl. |
| 4 | Cross-processing trigger — counter или periodic | **Counter-based.** `_maybe_cross_process(action_kind)` triggers при `add()` если ≥ `THRESHOLD_SIMILAR_CANDIDATES=3` similar accumulating ноды. Не periodic tick — реагирует на actual flow. |
| 5 | Pruning policy для expired без commit | **Soft-delete через scope mutation.** `archive_expired()` (periodic 10 мин) → `scope="archived"` + `archived_at`. Не hard delete — post-hoc trace остаётся в графе. `archive_by_dedup(key)` для probe withdrawal. |

---

**Связано:** [architecture-rules § Правило 3](architecture-rules.md), [universe-as-git § Глава 8 (divergence/convergence)](universe-as-git.md), [world-model § Механика 3+4 (естественный отбор + затухание циклов)](world-model.md).
