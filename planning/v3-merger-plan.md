# V3 merger plan — V2 wave substrate × V1 task-solving

> **Research output 2026-05-13, revised 2026-05-14.** Three audits + Igor's
> external ONN-LLM design chat:
> - **V1 audit** (Agent 1): `v1/src/` 31,992 LOC — what to port concretely
> - **V2 design synthesis** (Agent 2): docs/ — what spec prescribes для task-solving
> - **V1 graph audit** (Agent 3): 90+ graph ops, V2 ~65% coverage
> - **Igor's external chat** (`chat-ONN.txt`, memory
>   `project_onn_llm_cognitive_engine_20260514.md`) — revealed the graph
>   audit MISSED the core: V1's **convergence orchestrator** («Cognitive
>   Engine»). That's the killer feature.
>
> Reconciled plan: **V2's wave substrate is immutable core; V1 contributes
> the Cognitive Engine + UX patterns + task domain; V3 = composition, не
> rewrite**.

---

## Core principle (one-liner)

> **V2 wave substrate physics + V1 task UX patterns + V2 paradigm reframing.**
> Subsume V1 concepts (complexity, capacity zones, deadline pressure) into V2 substrate observables. Preserve V1 UX forms (session threading, suggestion draft/confirm, workspace staging) что V2 stripped.

**What V2 already provides for task-solving:**
| Primitive | Maps к task-solving need |
|---|---|
| `sync_regime` (FLOW/REST/PROTECT/CONFESS) | response tone + suggestion intensity |
| Outcome Hebbian (Layer 4) | task closure reinforces working state |
| `pattern_health_score` × Hebbian | learning gated by current health |
| Power model (`docs/power.md`) | task cost via V/U/interest/contours |
| Loop engine (`docs/loop-engine.md`) | policy_router consumer (V1's POLICY_TABLE) |
| Phase signature (WaveBridge) | similar-task retrieval, cross-subsystem coherence |
| LongPeriodObserver | drift/saturation alerts (week-scale) |
| Q-factor + aperture | response precision + budget |
| System 1/2 (CognitionLoad) | LLM budget gate, `should_defer_llm()` |
| StuckDetector + counter_wave | rumination/abandonment pattern break |

**What V2 lacks (and V1 had — port это):**
| Missing | V1 location | Port plan |
|---|---|---|
| **Cognitive Engine** (convergence loop) | V1 `assistant_exec` + tool chain orchestrator | **CORE.** `process/cognitive_engine.py` — iterative thought-evolution loop «пока не сойдётся». V2 substrate IS the judge/router. Phase 3b. |
| **LLM tool suite** (rephrase/elaborate/think/smartdc) | `v1/src/llm/` + `v1/src/process/` | `process/thought_tools.py` — V2 has collapse/pump partial; missing rephrase/elaborate/think/smartdc. Phase 3a. |
| Workspace (staging suggestions) | `v1/src/memory/workspace.py` ~250 LOC | New `memory/workspace.py` под V2 paradigm — observation_suggestion как card kind с draft/confirm transition |
| Session threading | `v1/src/chat/` + `session_indices` | `/api/chat?session_id=...` + `prev_session_indices=[...]` resume; ActionGraph node store transaction id |
| Tool picker | `v1/src/process/tool_picker/` ~280 LOC | New `process/tools.py` catalog + LLM selector |
| Intent router | `v1/src/process/intent_router.py` ~200 LOC | `/api/chat` prefilter — classify chat / command / task / observation |
| Policy router | `v1/src/capacity/policy_router.py` ~100 LOC | `process/capacity_policy.py` — maps `sync_regime + dominant_loop` → tone/budget/filter |
| Task Power V/U | `v1/src/llm/task_power.py` ~250 LOC | Extend `process/goals.py` — task fields {V, U, interest, contours}; cost projection |
| Daily briefing context | `v1/src/llm/yesterday_summary.py` ~180 LOC | `/api/briefing/context` endpoint, structured Russian template assembly |
| Loop engine (5-contour) | `v1/src/capacity/loop_engine.py` ~150 LOC | Optional — `loop_label` on tick for observability; full 5-loop engine maybe V4 |
| StateGraph audit trail | `v1/src/memory/state_graph.py` ~400 LOC | Optional — V2's `_tick_history` + `_posterior_history` partially covers |

**What NOT to port:**
- ❌ 21 detector classes — V2 Generator + StuckDetector cover. Add 2-3 thin probes (physical_strain, user_surprise) wrapping posteriors if needed.
- ❌ Mode_blender 14 modes — continuous SDE replaces.
- ❌ Cognitive_loop scheduler — Langevin SDE main loop replaces.
- ❌ EMA + RollingBuffer + precision_map LUT — Bayesian posteriors superior.
- ❌ Per-zone hardcoded caps — continuous pressure gate via `pattern_health` × `system2_pressure`.

---

## Merger workflow — как обращаться с V1 / V2

**V3 ≠ отдельная директория. V3 = V2 эволюционирует.** Merger строится
**внутрь `baddle-v2/`**. Каждая фаза = коммиты только в baddle-v2.

- **V1 заморожен как `v1/` референс** на всю дорогу (Phase 3a–3g). Не трогаем.
  Порт = extraction паттернов, не code-move: читаем V1-файл как спеку,
  переписываем под V2-парадигму (ActionGraph / posteriors / wave substrate).
- **«Что перенесли» = чекбоксы в этом плане** + commit messages. НЕ удаление
  V1-файлов по ходу (V1 не запущен; port ratio 8% → 92% файлов дропать
  было бы pointless churn).
- **Эндгейм:** после Phase 3g (validation done) — один коммит `git rm -r
  v1/src v1/static v1/templates v1/tools v1/ui.py`. Оптом. git history
  хранит V1 навсегда если понадобится.
- **`docs/` НЕ трогаем** — V1-эровские дизайн-доки (power.md, loop-engine.md,
  capacity-design.md и т.д.) всё ещё load-bearing для V3 task model.

---

## Phased plan

### Phase 3a — Graph work completeness (~1 week, ~500 LOC + tests)

**Goal:** Port full V1 graph operation suite — user explicit requirement
(«работу с графом полностью надо»). V2 has ~65% coverage; close remaining 35%.

Per audit (memory + separate agent report), V1 had 90+ distinct graph ops.
V2 missing ~15 critical ones. Add:

- [ ] **Action outcome tracking** (`memory/graph.py` + `process/goals.py`):
  - `Node.close_action(outcome_text, delta_sync_error)` — pairs action node с outcome edge
  - `consolidate_actions(graph, age_days, signal_threshold)` — archive old action/outcome pairs with no signal
  - V1: `graph_logic.py:close_action`, `consolidation.py:consolidate_actions` ~92 LOC
  - **Why**: Action memory load-bearing для RL signal. Layer 4 outcome Hebbian extended с per-action RPE.

- [ ] **Evidence edges** (`memory/graph.py`):
  - Edge relations `supports` / `contradicts` / `evidence_for`
  - `bump_evidence(parent_id, supports, strength)` updates parent Bayesian + adds edge
  - V1: `graph_logic.py:_bump_evidence` ~25 LOC
  - **Why**: Bayesian hypothesis refinement currently unused.

- [ ] **Auto-type + auto-evidence on add_node** (`memory/graph.py` optional kwarg):
  - `add_node(..., auto_type=True)` calls LLM classifier → returns (type, confidence)
  - `_auto_evidence_relation(parent_text, child_text)` — LLM verify
  - V1: `graph_logic.py:_auto_type_and_confidence` + `_auto_evidence_relation` ~73 LOC
  - **Why**: Reduces UX friction at book ingest + chat.

- [ ] **sample_in_embedding_space** (`process/scout.py`):
  - Generate vectors w/o text — cheap brainstorm (no LLM call)
  - Novelty gate: reject if cosine(new, existing) > threshold
  - V1: `graph_logic.py:sample_in_embedding_space` ~55 LOC
  - **Why**: 100× cheaper than LLM scout. Use before falling back к LLM.

- [ ] **Pump multi-node bridges** (`process/pump.py`):
  - V1 `pump(node_a, node_b)` finds hidden axis between two — richer чем V2's single-seed `pump_node`
  - Cloud expansion + SmartDC verification + pole analysis
  - V1: `process/pump.py` ~120 LOC (vs V2 65 LOC)
  - **Why**: Multi-node bridges unlock different reasoning pattern.

- [ ] **Chat continuation linking** (`api/runtime.py` chat path):
  - V1's `link_chat_continuation(new_idx, chat_kinds)` — chain new node к prior user_message / baddle_response
  - V2 partially has это (chat creates both nodes + edge), но без graph-aware retrieval
  - V1: `graph_logic.py:link_chat_continuation` ~40 LOC
  - **Why**: Conversation continuity through graph traversal.

- [ ] **⚠ Timewave retrieval metric — `phase_proximity`, NOT `circular_similarity`**
  - Experiment 2026-05-14 (`tools/time_reverse_experiment.py`, commit `353a7d1`)
    proved `circular_similarity = |⟨e^iΔ⟩|` is **shift-invariant** — meряет
    когерентность вектора дельт, не близость моментов. Wrong для time-keyed
    retrieval («утренний» probe вытащил «книга 22:00»). Single-channel version
    вырождена (≡1.0).
  - **Fix:** `phase_proximity(a,b) = mean(cos(a−b))` — пик при Δ→0 per channel.
    Verified: вечерний probe → все вечерние слова, точный момент → 1.00.
  - **Channel weighting:** 3 timewave-канала (24h/90min/7d) нельзя усреднять
    в одну метрику — infradian тянет вниз same-hour-different-day, ultradian
    скачет внутри получаса. Need per-channel weights: circadian-dominant для
    «тот же час суток», infradian для «та же точка недели».
  - **Где применять:** `WaveBridge.find_resonant` register для timewave-source
    + любой retrieval по времени. Семантические 8-d snapshots — `circular_similarity`
    ОСТАВИТЬ (shift-invariance там осмысленна: «та же мысль, сдвинутая фаза»).
  - `phase_proximity` helper готов в эксперименте — портировать в `core/phase_memory.py`
    или `core/wave_bridge.py` рядом с `circular_similarity`.

- [ ] **Action log** (`core/action_log.py` new, ~120 LOC) — **DECIDED 2026-05-14:
  lightweight capped log, NOT full V1 StateGraph.**
  - **Почему не StateGraph:** единственное что отличает full StateGraph —
    DAG/parent-chain структура. Но substrate evolution линейна (continuous
    SDE — каждый tick следует за предыдущим, это линия не дерево). Ветвление
    мыслей живёт в **ActionGraph** (nodes + `branched_from`/`followed_by`
    edges) — он УЖЕ DAG. Дублировать = нарушить feedback_v2_anti_bloat.
  - **Что лог хранит:** capped in-memory deque (cap ~8000, FIFO eviction) +
    эмбеддинги, persisted в `data/baddle.json` bundle. Совпадает с
    существующими паттернами V2 (`_posterior_history` maxlen 300,
    `phase_memory` cap 10000). НЕ отдельный JSONL-файл.
  - Запись per significant tick: `{tick, ts, action, phase_signature,
    sync_regime, pattern_health, outcome_rpe?}`.
  - `query_similar(probe, k, exclude_recent)` — episodic K-NN. Use
    `phase_proximity` для timewave-keyed queries, `circular_similarity`
    для semantic. (см. ⚠-пункт выше).
  - `action_transitions()` / `most_likely_next()` — Markov bigrams
    считаются прямо из лога (поглощает отдельный `policy_analysis.py` пункт
    выше — оба в `action_log.py`).
  - **Роли V1 StateGraph → кто покрывает:** DAG → ActionGraph · append-history
    → этот лог · transitions → лог · episodic query → лог + WaveBridge ·
    most_likely_next → лог. Ничего не теряем.

- [ ] **LLM tool primitives** (`process/thought_tools.py` new) — V1's tool
  suite что V2 partially has. Each = single LLM call mutating graph nodes.
  Confirmed by Igor's external ONN-LLM chat (см. memory
  `project_onn_llm_cognitive_engine_20260514.md`):
  - `rephrase(node)` — перефразировать, убрать ложную семантическую близость
  - `elaborate(node)` — углубить одну ноду (V2 `pump_node` partial — extract single-node variant)
  - `think(node, n=3)` — генерит N похожих мыслей (V2 `scout` adjacent — extract)
  - `smartdc(node)` — тезис / антитезис / нейтраль → **Bayesian-weighted синтез**
    («истина посередине»). Uses Node Beta(α,β) для weighting. V1 had это,
    V2 missing. ~80 LOC.
  - (`collapse` + multi-node `pump` уже covered above)
  - **Why**: These primitives — building blocks для Cognitive Engine (Phase 3b).
    Without полный suite the orchestrator has empty toolbox.

**✅ Decision resolved 2026-05-14:** lightweight capped log (`core/action_log.py`),
NOT full V1 StateGraph. ActionGraph already IS the thought-DAG; substrate
history is linear → flat log suffices. См. Action log item выше.

**Tests:** action lifecycle, evidence edges, auto-type round-trip,
sample_in_embedding_space novelty gate, multi-node pump, action_log
transitions + episodic query, each tool primitive round-trip.

**Deliverables:** V2 ActionGraph has full V1 semantic coverage. Action memory
+ evidence edges + episodic recall restored. Cheap brainstorm primitive +
full LLM tool suite (rephrase/elaborate/think/smartdc/collapse/pump) available.

---

### Phase 3b — Cognitive Engine (convergence orchestrator) (~1 week, ~400 LOC + tests)

**Goal:** Port V1's **core killer feature** — iterative thought-evolution loop
that runs tool primitives «пока не сойдётся». This is what V1-graph-audit
MISSED (found tools, missed the orchestrator). Confirmed essential by Igor's
external design conversation.

> Igor: «суть что я любой запрос мог проводить пайплайном порядка 50
> итераций выявляя сильное, убирая слабое, пока не закончатся идеи у llm и
> так чтобы сошлось в единый текст… не просто 50 итераций, а пока не сойдётся»

**Architecture — substrate IS the judge/router:**

```
hybrid_think(query):
  thought = Thought(text=query, phases=encode(query))
  for i in range(max_iter):           # max_iter = safety cap, не primary stop
    metrics = substrate_observe(thought)   # ← V2 observables (free!)
    action  = decide_action(metrics)       # ← router
    thought = execute(action, thought)     # ← LLM worker (tool primitive)
    if converged(thought, prev): break     # ← V2 convergence observables
  return finalize(thought)
```

- [ ] **`process/cognitive_engine.py`** (new):
  - `Thought` dataclass — text + phases + metadata (history, scores, tags)
  - `decide_action(metrics)` — router. Metrics ARE V2 substrate observables
    (no new logic needed):
    - `sync_regime` → tone bias
    - `pattern_health` low / `stuck_detector` firing → REPHRASE / COLLAPSE
    - high `coherence` + low novelty → converged, stop
    - `cognition_load.should_defer_llm()` → budget gate
  - `execute(action, thought)` — dispatcher → `thought_tools` primitives
  - `converged(thought, prev)` — V2 convergence observables:
    - phase stability: `kuramoto_order_parameter` delta < ε
    - F (free energy) plateau via sync_error
    - semantic: `WaveBridge.find_resonant` self-similarity > 0.95 × 3 ticks
    - posterior variance plateau
  - `hybrid_think(query, max_iter=50)` — the loop. Iteration log surfaced
    для UI («рождение мысли» visible).

- [ ] **Random activation → creative seed** — `spontaneous_recall` z-score
  emission fed как optional creative seed в pump/smartdc (Igor's «декодер
  бреда» idea). Gated — only в creative mode / low-coherence state.

- [ ] **`/api/think` endpoint** — async (long-running). SSE streams iteration
  log. Returns converged text + iteration count + tool sequence.

- [ ] **Tests:** convergence detection (each criterion), router action
  selection per metric, max_iter safety cap, tool sequence e2e,
  Thought lifecycle.

**Litmus:** NOT a `*Engine` class hierarchy — `cognitive_engine.py` =
functions + Thought dataclass. Orchestrator dёргает existing primitives.
Per Igor + external chat: «не усложняй, MVP first».

**Deliverables:** Wave substrate orchestrates LLM tool loop. ONN says
«not converged, think more» / «stop, this is it»; LLM does the work.
V1's Cognitive Engine alive under V2 paradigm.

---

### Phase 3c — Substrate wiring + missing state metrics (~1 week, ~400 LOC + tests)

**Goal:** V2 substrate observables fully composable для task-domain consumers
+ port V1 state metrics что companion paradigm не покрыл. No task-specific code.

- [ ] **policy_router** (`process/capacity_policy.py`):
  - `POLICY_TABLE` keyed by `(sync_regime, dominant_loop?)` → `{tone, budget_mode, filter_urgency_floor}`
  - Consumers: chat path, scout/pump LLM calls, dispatcher
- [ ] **cognition load → LLM gating actually wired**: `should_defer_llm()` checked при curiosity_scout, G4 wave probe. Currently exposed но not enforced.
- [ ] **Loop label** (optional observability): tag tick с dominant_loop label (R1_Flow / R2_Stress / B1 / B4 / B3) — derived from posteriors. Surface в state_snapshot для UI chip.

- [ ] **Missing V1 state metrics** (`core/projections.py` extend). Companion
  paradigm landed named_state / sync_regime / balance / q_factor / aperture /
  pattern_health / sync_error+EMA / posteriors — но V1 имел ещё:
  - **`frequency_regime` / `frequency_proximities`** — несущая частота
    long_wave / short_wave / mixed / flat. HRV+NE-driven. Spec:
    `resonance-model.md § ВНС как переключатель несущей`. Continuous
    proximities (sigmoid blend) + discrete label. **Net new в V2.**
  - **`hrv_surprise`** — `|hrv_coherence − baseline[time_of_day]|` —
    физический PE тела. **TOD-keyed baseline** — прямо связано с
    candidate I (время как ключ). EMA-per-time-of-day. ~40 LOC.
  - **`activity_zone` rich** — V1 = HRV-coherence × activity 4-зоны
    (recovery / stress_rest / healthy_load / overload) + advice + emoji.
    V2 деградировал к chem-L1-norm. Восстановить HRV-aware версию.
  - **`focus_residue`** — cognitive noise carry-over scalar [0,1]. Decays
    per tick, bumped by unresolved dissonance. Feeds policy_router (high
    residue → terse) + breathing-mode trigger (см. `breathing-mode.md`).
  - **`project(domain)`** unified projector pattern — single entry для
    named_state / capacity / frequency проекций (V1 had это, V2 scattered).

- [ ] **Tests:** policy table coverage, dispatcher routing, cognition gating,
  frequency_proximities math, hrv_surprise TOD-baseline, activity_zone 4-zone,
  focus_residue decay.

- [ ] **V1 state-UI metrics** (screenshots 2026-05-14 — V1 «Состояние» tab).
  ⚠ **Paradigm caveat:** V1 state-UI frame = dual resonator (ВХОДЯЩИЙ user /
  ВНУТРЕННИЙ system / СИНХРОН). V2 companion paradigm dropped dual resonator —
  **port metrics, NOT the frame.** Single-resonator reframe each:
  - **4F responses** (Fight / Flight / Freeze / Fawn % — «behavior pending»)
    — trauma-response decomposition. Paradigm-neutral. Net new в V2.
    Projection over posteriors → behavioral-tendency readout. ~50 LOC.
  - **Syndrome shifts** (Hyperarousal-shift / Sensory-lock-shift %) — net new.
  - **3-contour capacity dots** (ФИЗО / ЭМО / КОГН) — live indicator поверх
    Power-model contours (Phase 3e). UI surface = Phase 3g.
  - **ШКАЛЫ БАЛАНСА** 4 биполяра: truth-source (priors↔signals) /
    стресс-реакция (push↔switch = sync_regime PROTECT↔CONFESS) /
    контекст (stable↔switching = mode oscillation) / приоритеты
    (own↔other = companion↔mirror axis). Часть mapи к V2, часть net new.
  - **HORIZON STATE** 8 режимов + RU-описания — richer чем V2 sync_regime
    (4). Возможно sync_regime расширить, или отдельная horizon-проекция.
  - **NAMED STATE Voronoi** 8 регионов + описания — V2 named_state ~4.
    Расширить до 8 (поток/любопытство/стресс/выгорание/апатия/медитация/
    возбуждение/раздражение).
  - **Decision needed:** 4F + syndrome shifts требуют substrate work (новые
    проекции) — это Phase 3c. UI всех — Phase 3g. Решить scope: minimal
    (named_state→8 + 4F) vs full (все 6 групп).

**Deliverables:** policy_router routes LLM behavior per regime. CognitionLoad
enforces budget. **Full V1 state-observable parity** — frequency_regime +
hrv_surprise (TOD-keyed) + rich activity_zone + focus_residue + 4F/syndrome +
8-state maps restored (single-resonator reframe).

---

### Phase 3d — Workspace + session threading (~1 week, ~400 LOC + tests)

**Goal:** Multi-turn deep work + draft/confirm suggestion pipeline.

- [ ] **`memory/workspace.py`** — staging layer above ActionGraph:
  - `stage(kind, content)` → returns draft_id, не commits к graph
  - `commit(draft_id, edits?)` → atomic transition draft → graph node + tag phases
  - `discard(draft_id)`
  - `pending()` for UI surface
- [ ] **Session indices** — `_active_sessions: dict[str, list[int]]` в Runtime. `/api/chat` accepts `session_id?` + `prev_session_indices?`. Resumes context.
- [ ] **Observation suggestion card kind** — substrate detects pattern (e.g. via stuck_detector или LongPeriodObserver) → emits as workspace draft, surfaces в UI как "Draft" card с Confirm/Discard.
- [ ] **Tests:** workspace transitions, session resume, draft lifecycle.

**Deliverables:** Suggestions become user-approvable. Deep work survives across `/api/chat` calls.

---

### Phase 3e — Task model V/U (~1 week, ~300 LOC + tests)

**Goal:** Tasks carry Power vector; cost projected against personal capacity per contour.

- [ ] **Goal/Task schema extension** (`process/goals.py`):
  - Fields `{V: float, U: float, interest: float, contours: dict[contour_name, weight]}`
  - At creation: defaults seeded from prior; LLM-parse optional (parse user description → V/U estimate)
- [ ] **`estimate_task_cost(task, substrate)`** — Power formula: `base = V × (0.5 + 0.5×U) × (2−interest)` projected per contour × `personal_capacity` posterior
- [ ] **`can_take_task(task, rgk)`** — returns `(ok, blocking_contour?)` для UI messaging. Gate respects current sync_regime (PROTECT → stricter).
- [ ] **Task completion → outcome signal already есть в Layer 4**. Extend с per-contour observed cost feedback к posteriors.
- [ ] **Tests:** Power cost computation, gating per regime, posterior update on completion.

**Deliverables:** Task = predictive primitive с Power signature. Capacity gating honest (per-contour pressure, не global zone).

---

### Phase 3f — Briefing + tool catalog (~1 week, ~400 LOC + tests)

**Goal:** Morning briefing intelligent per regime + state. Tool catalog для structured task execution.

- [ ] **`process/briefings.py`**:
  - `select_tasks_for_briefing(state, rgk)` reads `dominant_loop` + `sync_regime`. FLOW → ambitious tasks; PROTECT → decompose к micro-steps; REST → skip briefing.
  - Russian-language template assembly (V1's `yesterday_summary.py` pattern, reframed under V2)
  - `/api/briefing/morning` endpoint
- [ ] **`process/tools.py`** — minimal tool catalog:
  - Each tool: name, schema (input/output), description, cost estimate (V/U)
  - `pick_tool(text, substrate)` → LLM-selected tool OR none
  - Initial catalog: 3-5 tools (e.g. `search_memory`, `decompose_goal`, `schedule_reminder`)
- [ ] **Intent router** — `/api/chat` prefilter: command / chat / observation / task — routes к appropriate handler
- [ ] **Tests:** briefing per regime, tool catalog lookup, intent classification.

**Deliverables:** Morning briefing live с regime-driven shape. Tool catalog foundation. Intent router routes chat input к right pathway.

---

### Phase 3g — Validation + polish (~1 week)

**Goal:** Empirical validation; convergence metrics; edge cases.

- [ ] **Outcome metrics** — sync_error trend vs task completion rate correlation
- [ ] **Phase-tagged action graph (optional)** — extend `_tag_node_phases` to scout/pump/REM outputs
- [ ] **UI integration** — surface new chips (loop_label, can_take_task badge), Tools panel
- [ ] **Edge cases** — task pause/resume, category mismatch (HRV surge during "work" task), interruption recovery

---

## Open architectural questions (resolve before coding each phase)

1. **Deep mode trigger** — independent Signal vs. fifth sync_regime?
   - **Tentative:** phase emission (focus event) suggests, user activates manually. No new regime.

2. **Task-category mismatch handling** — auto-reschedule vs alert-only?
   - **Tentative:** Alert mid-session + log actual contour signature at close. B4 learns category signatures.

3. **Task cost × chem state coupling** — multiplicative vs gate?
   - **Tentative:** Cost stays static. POLICY_TABLE per `sync_regime` is the chem-modulation point.

4. **Reward signal at task completion** — zone-weighted vs flat?
   - **Tentative:** Flat outcome (Layer 4 Hebbian already does this). Separate valence signal via user feedback (👍/👎).

5. **Phase-tagging coverage** — retrospective full migration vs forward-only?
   - **Tentative:** Forward-only. Phase memory ground truth для recent hours; embedding fallback для older nodes.

6. **Cognitive Engine — chat path replacement vs separate endpoint?**
   - Current `/api/chat` = single LLM round. Cognitive Engine = N-iteration loop.
   - **Tentative:** Separate `/api/think` endpoint (async + SSE iteration log).
     `/api/chat` stays fast single-round. User chooses «think deeply» explicitly,
     OR substrate auto-routes к /api/think when stuck_detector / low pattern_health.

7. **Cognitive Engine convergence — which criterion is primary?**
   - 4 candidates: phase stability / F-plateau / semantic self-sim / posterior plateau.
   - **Tentative:** semantic self-similarity primary (`WaveBridge.find_resonant`
     > 0.95 × 3 iters) + max_iter=50 safety. Others as supplementary signals
     в `decide_action`. Empirical tune after first runs (two-stage validation).

8. **Tool selection — substrate-driven vs LLM-driven router?**
   - `decide_action(metrics)` — rules over substrate observables, OR LLM picks tool?
   - **Tentative:** Rules first (cheap, deterministic, debuggable). LLM-pick
     as later upgrade if rules too rigid. Per Igor «не усложняй».

---

## Litmus tests (per phase commit)

Per `feedback_v2_anti_bloat`:
- ❌ New `*Manager` / `*Engine` **class hierarchy** — stop, reuse existing primitive
- ✅ `process/cognitive_engine.py` OK as module name — но содержимое = functions
  + `Thought` dataclass, NOT a class tree. Orchestrator dёргает existing tools.
- ✅ Compose через existing substrate observables + UX layer

Per `feedback_no_backward_compat`:
- Clean breaks OK, no V1 shims

Per `feedback_docs_not_authority`:
- Spec orients, не constrains. If V2 substrate observable doesn't exist yet, defer phase until landed.

Per Igor (external chat) + усталость:
- MVP first — cognitive loop на одном запросе, visible iteration log.
- «Не изобретай велосипед» — orchestrator reuses landed tools.

---

## Estimated total

- Phase 3a: ~650 LOC — graph work completeness (V1 ops + full LLM tool suite)
- Phase 3b: ~400 LOC — **Cognitive Engine (convergence orchestrator)** ← core
- Phase 3c: ~400 LOC — policy_router + cognition gating + missing V1 state metrics
- Phase 3d: ~400 LOC — workspace + session threading
- Phase 3e: ~300 LOC — task Power V/U
- Phase 3f: ~400 LOC — briefing + tool catalog
- Phase 3g: validation + UI integration
- **Total: ~2550 LOC + tests** for V3 layer on top of V2's ~10000 LOC substrate.

V1 had 31,992 LOC. V3 port ratio: ~8% — graph ops + cognitive engine +
UX patterns + task domain. Selective patterns, не bulk code.

**Phase 3a + 3b together = the heart of the merger.** Graph tools (3a)
populate the toolbox; Cognitive Engine (3b) is the orchestrator that runs
them «пока не сойдётся». Everything after (3c-3g) is task-domain surface.

---

## Связь
- [roadmap.md](roadmap.md) — active candidates + companion gap-closure status
- `project_v1_v2_merger_direction.md` (memory) — strategic framing
- `project_v3_merger_research_20260513.md` (memory) — 3-agent audit summary
- `project_onn_llm_cognitive_engine_20260514.md` (memory) — Igor's external
  ONN-LLM chat — Cognitive Engine insight
- `project_v2_companion_paradigm_20260513.md` (memory) — V2 substrate state
- `docs/wave-paradigm.md` + `docs/resonance-model.md` — V2 spec foundation
- `docs/power.md` + `docs/loop-engine.md` + `docs/capacity-design.md` — V1 design docs still load-bearing для task model

---

**Status:** Research complete (3 audits + Igor's external chat). Plan revised
2026-05-14 — Cognitive Engine added as Phase 3b (the core).

**Next:** Phase 3a open decision RESOLVED (lightweight `action_log`, не
StateGraph — ActionGraph уже DAG, substrate history линейна). Ready to
start Phase 3a — graph work completeness + full LLM tool suite. Phase 3a
toolbox → Phase 3b orchestrator. Together = heart of the merger.
