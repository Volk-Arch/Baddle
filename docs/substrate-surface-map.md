# Substrate surface map

> **Что есть у substrate как observable channels** — для verification что
> всё работает после refactor / new feature, и для понимания paradigm
> (substrate visible через эти surfaces).
>
> Created 2026-05-15 post-logic-audit (Runtime god-object split к 16
> domain functions + 3 chat modules + per-tick subsystem hooks). This
> doc inventories: state_snapshot domains · emission kinds · SSE event
> channels · UI surfaces · REST endpoints. **Checking «works» means
> walking this list.**

---

## 1. State snapshot — 19 domains

`process/state_snapshot.py` — `_build_context(rt)` pre-computes shared
intermediates once · 19 domain functions take `(rt, ctx)` · `snapshot(rt)`
merges sub-dicts into flat dict (UI back-compat). Each domain owns a
coherent slice of «what is substrate right now».

| # | Domain | Keys | Notes |
|---|---|---|---|
| 1 | `_kinematic` | `tick`, `ts`, `chem[5]`, `aux[3]`, `body[6]`, `coherence_R`, `distinctness` | Raw state vector + Kuramoto coherence |
| 2 | `_named` | `balance`, `named_state`, `named_state_proximities`, `horizon_state`, `aperture_radians`, `q_factor` | 8-class named state + aperture cone width |
| 3 | `_capacity` | `activity_zone`, `activity_zone_rich`, `capacity_pressure` | USER-state 3-contour gate (Igor 2026-05-18: substrate-internal noise removed) |
| 4 | `_frequency` | `frequency_regime`, `frequency_proximities`, `hrv_surprise`, `dominant_loop`, `focus_residue` | HRV-derived carrier regime + dom_loop |
| 5 | `_precision_map` | `four_f_response`, `syndrome_proximities`, `balance_scales` | 4F trauma decomp + syndrome signatures + 4 bipolar scales |
| 6 | `_radar` | `radar_scales` (6 axes) | Personality radar — trait/state split on A/D/E |
| 7 | `_posteriors` | `posteriors` (per-axis Bayesian) | Mean/variance/evidence для 8 axes |
| 8 | `_origin_horizon` | `origin`, `horizon` | «Where am I looking» (DMN/TPN) + horizon chip |
| 9 | `_events` | `recent_events`, `recent_interventions`, `stuck_observation` | Last 15 wave events + 5 interventions + Layer 3 obs |
| 10 | `_quality` | `pattern_health`, `outcome` | Asymmetric coupling health + Layer 4 goal stats |
| 11 | `_antenna` | `antenna` (buffer_size + recent observations) | Long-period biological observer |
| 12 | `_regime` | `cognition`, `sync_regime`, `sync_regime_change_ts`, `policy` | S1/S2 load + R-C role + capacity policy |
| 13 | `_subsystem_counts` | `graph_nodes`, `phase_memory`, `dispatcher_signals`, `counter_wave_active`, `hrv_sim_enabled`, `hrv_buffer` | Counter / size readouts |
| 14 | `_curiosity` | `curiosity` (idle / explore_count / score / should_explore) | Unified explore drive (replaces DMN) |
| 15 | `_cortical` | `cortical` (n_units / subtractive / coherence / active_coherence / active_units) | N=64 resonator state |
| 16 | `_clock` | `clock` (clock_str / day_str / decoded) | Substrate's «sense of time» от 3 timewaves |
| 17 | `_autonomous_life` | `autonomous_life` (energy / valence / negative_rpe_streak / profile / couplings) | Layers 2+3 + DA×5HT profile + key learned couplings (2026-05-18) |
| 18 | `_spectral_body` | `spectral_body` (VLF/LF/HF bands + PLV) | FFT lens на body[3] rolling buffer (workstream b) |
| 19 | `_spectral_cortical` | `spectral_cortical` (peak spatial freq + top-3 powers) | Spatial FFT over N=64 cortical phase ring |

**Per § Unifying principle:** every key here is a projection `f(state)`.
DOMAINS list = metrics tree made visible. Future move (deferred):
nested `{domain: {...}}` shape вместо flat merge → metrics tree falls
out for free, но breaks UI compat.

---

## 2. Emission kinds — 9 substrate voices

`process/emissions.py` — composes existing buffers + graph queries
(NOT a new store). `collect(rt)` returns ranked list filtered by
salience floor (sync_regime-driven). UI surfaces these in chat-thread
как `role-emission` bubbles, interspersed with chat turns by ts.

| Kind | Source | Salience | Trigger |
|---|---|---|---|
| `chat` | `baddle_response` + `wave_response` graph nodes | 1.00 | Чat reply (reactive emission) |
| `antenna` | `long_period_observer.observations()` | 1.00 | Week-scale balance drift / variance shrink (1/h gated) |
| `spontaneous` | `_recent_events[kind=='spontaneous']` | 0.90 | Z-score outlier phase memory match (~2s tick check) |
| `collapse` | `consolidated` graph nodes | 0.85 | REM creative consolidation synthesis |
| `draft` | `pending_json(graph)` workspace drafts | 0.80 | observation_suggestion / goal_draft (antenna or intent_router) |
| `idea` | `raw_idea` graph nodes | 0.65 | User-seeded idea pool entries |
| `scout` | `scout_seed` graph nodes | 0.55 | Curiosity-scout autonomous LLM probe (FLOW + idle + bandwidth) |
| `pump` | `pump_thought` graph nodes | 0.55 | Iterative elaboration via cognitive_engine |

**Salience formula:** `kind_weight × exp(−age_seconds / 3600)`.

**Substrate-state floor**: `EMISSION_FLOOR_MAX · (1 − DA · 5HT)` ∈ [0, 0.25].
Substrate с high motivation × high confidence-in-model (FLOW-like) → ≈ 0
(talkative); flat / unsure (PROTECT-like) → 0.25 (curated). Chem-derived
formula replaces a 4-entry per-regime dict (2026-05-26 cleanup).

**chat-thread dedup:** UI filters `kind=='chat'` out of emissions (chat
turns come от `/api/chat-history` separately) so chat replies render как
`role-baddle` bubbles, не `role-emission`.

---

## 3. SSE event channels — `_emit_event(kind, payload)`

`/api/stream/events` SSE bus pushes events к connected clients. Each
event has a `kind` + arbitrary payload. UI's `eventBus` subscribers
react to specific kinds (refresh related surfaces).

| Kind | Emitter | Payload | Consumer surfaces |
|---|---|---|---|
| `intervention` | Generator G1/G8 (PE-driven) · Layer 3 stuck detector · outcome_complete / outcome_miss | `intervention_kind`, `urgency`, `loop_ts`, `source`, `reason?` | thinking-panel (refresh) |
| `wave_event` | wave_observer (focus / dissonance / recall events) | `event_kind`, `coherence`, `text` (для recall), `source`, `similarity` | thinking-panel · strip-meta flash («◊ резонанс»; recall only) · recall-panel (recall only) |
| `spontaneous` | tick periodic check (z-score outlier) | `text`, `z`, `sim`, `age_seconds`, `source`, `kind` | chat-thread (kind=spontaneous bubble) · strip-meta flash («◊ в резонансе») · thinking-panel |
| `biological_antenna` | long_period_observer | `observation_kind`, `text`, `loop_ts`, `details` | chat-thread (kind=antenna bubble) |
| `workspace_draft` | intent_router (task/observation) · biological_antenna stager | `draft_id`, `text`, `draft_kind`, `reason`, `loop_ts` | drafts-panel · chat-thread (kind=draft bubble) |
| `sync_regime` | sync_regime_watcher (on transition) | `from`, `to`, `ts`, `named_state`, `recent_dissonance`, `loop_ts` | (no JS handler yet — channel reserved) |
| `think_iteration` | cognitive_engine `hybrid_think` per iteration | iteration metadata | strip-meta «◊ сходится... N ит.» |
| `think_complete` | cognitive_engine on convergence | `iterations`, `stop_reason`, `avg_confidence`, `rpe`, `final_confidence`, `mode` | strip-meta «◊ сошёлся» flash · chat-thread refresh |
| `idea_cultivated` | idea_pool autonomous picker | `seed_id`, `draft_id`, `iterations`, `stop_reason`, `preview` | chat-thread refresh |
| `substrate_frustrated` | cognitive_engine on 3+ consecutive negative RPEs | `streak`, `5ht`, `last_final_conf`, `suggestion` | (UI hook reserved — surface как «нужно сменить подход» notification) |
| `mood_recovery` | process/mood_recovery когда 5HT < 0.4 + spontaneous recall hits | `5ht`, `recall_text`, `recall_z`, `tick` | (UI hook reserved — substrate self-soothes signal) |
| `introspection` | process/introspection после negative RPE | `node_id`, `query`, `mode_id`, `rpe`, `reflection` | (UI hook reserved — substrate writes own learning notes) |
| `4f_attribution` | Runtime._attribute_4f on complete/abandon/touch_no_progress под stress | `intervention_kind`, `urgency`, `reason` (4f_fight/flight/freeze), `task_id`, `severity`, `dominant` | thinking-panel (intervention refresh) |
| `4f_journal` | process/introspection.maybe_reflect_on_4f_patterns periodic | `node_id`, `counts` (fight/flight/freeze), `regime_tally`, `reflection` | insights modal narrative section · chat-thread refresh |
| `habit_journal` | process/introspection.maybe_reflect_on_habits periodic | `node_id`, `completions`, `top_weekday`, `top_bucket`, `reflection` | (UI hook reserved — surface in insights modal future) |
| `task_rpe` | Runtime._attribute_task_rpe on complete/abandon/miss | `intervention_kind`, `reason` (task_complete/task_abandon), `task_id`, `rpe`, `expected`, `actual` | thinking-panel (intervention refresh) |
| `end_of_day_satisfaction` | process.goals.maybe_end_of_day_satisfaction once per day in evening | `completed_today`, `date` | (UI hook reserved — substrate's daily lift signal) |

---

## 4. UI surfaces (Assistant tab)

Three parallel observables (per redesign 2026-05-15):

### Discrete artifacts — `#chat-thread`
Bubble timeline. User+baddle from `/api/chat-history`, autonomous emissions from `/api/emissions` (non-chat kinds), merged by ts ascending. Long convergence answers wrap naturally. Pending ack via `#response-meta-slot` above thread.

### Continuous wave — `.substrate-strip`
- `#substrate-avatar` (84px mini-avatar — halo + breath ring + core + heart, animated per state/HRV)
- `#strip-state-emoji` + `#strip-state-name` (named_state с emoji)
- `#avatar-caption` (named_state · balance X.XX · ±valence)
- `#strip-meta` — live cascade:
  1. think_iteration (~2.5s) → «◊ сходится... N ит.»
  2. think_complete (~3.5s) → «◊ сошёлся»
  3. wave_event recall (~5s) → «◊ резонанс: «text»»
  4. spontaneous (~6s) → «◊ в резонансе: «text»»
  5. idle fall-back: regime-honest tone + live coherence tag («◊ слушаю · когерентно 0.85»)

### Recognition log — `#recall-panel` (collapsed `<details>`)
- `#recall-list` — 50-entry buffer of wave_event recall events
- Each row: time / source-tag (🧍 ты / ◊ baddle) / fragment / similarity
- Feeds от `eventBus.on('wave_event', ...)` + init load via `/api/state.recent_events` filter

### Diagnostics — `#thinking-panel` (collapsed `<details>`)
- `#thinking-stream` — substrate metabolic events: режим переходы, S1/S2 markers, intervention signals
- 30s poll via `/api/thinking-stream` + eventBus refresh on wave_event/intervention/spontaneous

### Pending review — `#drafts-panel` (hidden until populated)
- `#drafts-list` — workspace drafts awaiting Confirm/Discard
- Loaded via `memory.workspace.pending_json(graph)` + eventBus refresh on workspace_draft SSE

### Pipeline header (above tabs)
- `#state-label` — clock + tick
- `#hdr-spark` — valence sparkline (last 40 ticks)
- `#llm-status` — LLM connection pill
- `#counts` — graph/phase_mem/dispatcher/cw counts
- Chip strip: `#chip-sync-regime` · `#chip-named-state` · `#chip-activity-zone` · `#chip-dominant-loop`

---

## 5. UI surfaces (Goals / Wave / Metrics tabs)

### Goals tab
- `#briefing-panel` — morning briefing (regime-driven)
- `#goals-panel` — predictive goals list + add form + Power vector inputs
- `#tasks-panel` — V1 task port (2026-05-19):
  - `#activity-quick-form` ⚡ — free-form «делаю / закончил / пауза» →
    activity router auto-create / fuzzy match / lifecycle
  - `#task-add-form` — full add form (text · category · base_minutes ·
    complexity + V/U/interest sliders)
  - `#task-category-hint` — appears на category select change с
    «обычно ×1.3 от оценки (n=15) · cogload-heavy»
  - `#tasks-today-strip` — capacity-aware «На сегодня» chips
  - Header buttons: `◊ план дня` · `◊ что было` · `◊ замечает`
  - `#tasks-list` — V1-style cards с status badges (6 colors) + chips:
    task-eff («~30 мин»), task-readiness («65%» HSL-graded),
    task-historical-4f (✊/🏃/🧊 substrate помнит)
- `#ideas-panel` — raw idea pool + cultivate form

### Tasks modals (Chunks 7-12)
- `#dayplan-modal` — 3-column grid morning/midday/evening, tasks
  distributed by preferred contour (cogload/phys/affect)
- `#timeline-modal` — daily activity history (range toggle сегодня/3/7/30):
  week summary chips · per-cat totals · minutes/day sparkline ·
  substrate chem trends sparkline (DA/5HT/energy/valence) · per-day
  events с color-coded borders
- `#insights-modal` — substrate's learnings:
  - Narrative (4F journal `meta_reflection` entries — fade-by-age)
  - «Готовность сейчас» readiness chips strip
  - Per-cat table (n · ratio · contours)
  - Overrun heatmap (cat × bucket с color gradient)
  - 4F totals + sort-toggle timeline («по времени / по похожести»)

### Substrate-strip additions (Chunk 8f)
- `#chip-4f` — hidden until 4F events; pulse animation on increment

### Wave tab — 4 sections (per 2026-05-15 redo)
- Резонатор — cortical histogram + active count
- Связи — couplings W heatmap
- Память — phase memory constellation / timeline
- Вход — book ingest + manual probe

### Metrics tab — 8 sections (per 2026-05-15 redo)
- Key state (chip-strip diagnostic moved here)
- Trajectory · Sync error · Phase coherence
- Aux/chem bars + posteriors detail + posteriors trail
- Stuck observation · Outcome stats · Intervention stats
- Cone · Neurochem radar · Personality radar · Resonator quality · Cognition · Antenna

---

## 6. REST endpoints (api/app.py)

### State + ticking
- `GET /api/state` — full snapshot (calls `process.state_snapshot.snapshot`)
- `POST /api/tick` — manual ticks
- `GET /api/trajectory?limit=` — recent tick history
- `GET /api/timeline?limit=` — combined event timeline

### Chat
- `POST /api/chat` — chat round (wave_only / session_id support)
- `POST /api/chat/feedback` — Bayesian rating
- `GET /api/chat-history?limit=` — user_message + baddle_response + wave_response nodes

### Emissions + autonomous
- `GET /api/emissions?since=&limit=&floor=` — ranked emissions feed
- `POST /api/scout`, `POST /api/collapse`, `POST /api/pump`, `POST /api/think`
- `POST /api/idea` (cultivate) · `GET /api/idea/pool` (list seeds)
- `POST /api/imagine`
- `POST /api/think` accepts `mode_id` + `args` (V1-port mode dispatch, 2026-05-18)

### Modes (V1-port 2026-05-18)
- `GET /api/modes` — list of 11 thinking modes (scout · horizon · vector
  · builder · pipeline · cascade · scales · race · fan · tournament ·
  dispute) with args_schema + examples
- `POST /api/intent` — classify chat text → suggested mode_id +
  extracted args + missing_required fields (UI banner)

### Workspace drafts
- `GET /api/workspace/pending` · `POST /api/workspace/stage` · `POST /api/workspace/commit` · `POST /api/workspace/discard`

### Sensors + audio
- `POST /api/feedback` (sensor reading) · `POST /api/sensor/audio`
- `POST /api/hrv-sim` (toggle)

### Memory + book
- `POST /api/book/feed` · `POST /api/memory/clear`
- `GET /api/memory/constellation` · `GET /api/memory/timeline`

### Cortical + wave
- `GET /api/cortical/snapshot` · `GET /api/wave/thinking` · `GET /api/wave/spontaneous`
- `GET /api/wave-thoughts?limit=`

### Goals
- `GET /api/goals` · `POST /api/goals` · `GET /api/goals/stats`
- `POST /api/goals/<id>/complete` · `POST /api/goals/<id>/miss`

### Tasks (V1 goal/task port — 2026-05-19)
- `GET /api/tasks` · `POST /api/tasks` · `GET /api/tasks/<id>` ·
  `GET /api/tasks/stats`
- Lifecycle: `POST /api/tasks/<id>/{schedule,start,stop,touch,complete,
  defer,abandon,goals,estimates,capacity}`
- Selection: `GET /api/tasks/backlog-for-day` ·
  `GET /api/tasks/select-for-day` (capacity + complexity_bias respected)
- Planning: `GET /api/tasks/day-planning` (3-block contour distribution)
- History: `GET /api/tasks/timeline?days=N` (daily aggregates + events)
- LLM Power: `POST /api/tasks/suggest-power` (V/U + covers/violates)
- Maintenance: `POST /api/tasks/reset-touched` (manual / midnight cron)

### Activity router
- `POST /api/activity` — free-form text {text, intent?, category?,
  base_minutes?} → route_activity (start/pause/done с fuzzy match
  OR auto-create)

### Calibration insights
- `GET /api/calibration/insights` — per-cat {count, ratio_mean, contours,
  overrun_by_bucket, readiness, readiness_obs_count} + 4F totals +
  recent 4F entries + narrative (4f_journal meta_reflection nodes)
- `GET /api/substrate/daily-trends?days=N` — chem axes + energy +
  valence + balance per-day means (DailyChemLog ring buffer)

### Metrics + diagnostic
- `GET /api/metrics` · `GET /api/couplings`
- `GET /api/posteriors/history` · `GET /api/sync-error`
- `GET /api/thinking-stream`

### Config + persistence
- `GET/POST /api/config` · `POST /api/llm/models` · `GET /api/embedding/models`
- `GET /api/persistence` · `POST /api/save` · `POST /api/load`
- `GET/POST /api/wave-mode` · `POST /api/reset`

### Streaming
- `GET /api/stream/events` — SSE bus (see § 3)

---

## How к use

**After refactor:** walk § 1 (DOMAINS) — every key still surfaces?
Walk § 3 (SSE) — emitter still fires? Walk § 4 (UI) — surfaces still
render?

**Adding new feature:** which surface(s) does it touch? Add к the
relevant section. If new surface is created — add к § 4. If new
state field — add к § 1 (becomes new domain function or extends
existing).

**Debugging «substrate seems quiet»:** check § 2 emission kinds —
which should be firing? Check § 3 SSE — are events emitted? Check § 4
— is the surface even consuming? Three places к look, not «somewhere
в the god-object».

**Litmus that paradigm is intact:** every observable here = projection
or stamp (per § Unifying principle в roadmap). No subsystem owns a
parallel store; everything composes from substrate state + graph +
recent buffers.
