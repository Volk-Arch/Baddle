# V1 goal/task port — 2026-05-19 session progress

> Branch `todo-26` · 5 commits · 104/104 tests passing.

## Chunks landed (4 of 8 planned)

### ✅ Chunk 1 — tasks foundation (`93d5fb2`)
`process/tasks.py` (~440 LOC). Graph node `type="task"` (no JSONL — V2
paradigm uses graph for everything per `docs/paradigm.md` § Unifying
principle move 2). 6 V1 statuses (backlog / scheduled / in_progress /
done / deferred / abandoned) + `touched_today` flag + nightly
`reset_touched_flags`. Activity tracking via extras (`last_start_ts` /
`last_stop_ts` / `accumulated_seconds`) — single segment accumulator,
no separate activity_log layer (`core/action_log.py` is for substrate
episodes, not user time tracking). Multi-goal linking via
`extras["parent_goal_ids"] = list[int]` (V1 pattern: one task closes
recurring + constraint). Power inputs (`V/U/interest/contours`) reuse
`process.task_power.estimate_task_cost`. `realized_cost` recorded на
complete mirrors goal completion. **`extras["origin"] ∈ {user, substrate}`**
scaffold (default user) — baddle-own tasks plug-and-play. 21 tests.

### ✅ Chunk 2 — selection algorithm (`e4612f3`)
`list_backlog_for_day(graph, target_date, now_ts, origin)` — priority
sort (deadline_urgent > touched_today > deferred > scheduled > backlog),
excludes terminal + wrong-date scheduled.

`select_tasks_for_day(graph, capacity_pressure, sync_regime, ...)` —
V1 `select_tasks_for_briefing` port. Smooth gradient over peak per-
contour pressure: `max_complexity = 1.0 − 0.7×peak`,
`derived_count = round(4×(1−peak))`. Three filters: bias-adjusted
complexity → vector cost (`can_take_task` с sync_regime headroom) →
category diversification (one of each first). Unestimated tasks (no
V/U/interest) pass cost gate. `complexity_bias` kwarg hook is identity
(1.0) until Chunk 5 surfaces real per-category posteriors. 8 tests.

### ✅ Chunk 3 — LLM Power endpoint + API surface (`1683b84`)
`process/llm_task_power.py` — V1 `classify_power_inputs` port. RU/EN
prompt switch via cyrillic-share heuristic, balanced-`{...}` JSON
extractor (handles ```fences + `<think>` leakage), hallucinated-id
filter on covers/violates. Best-effort — None on LLM unreachable.

`api/runtime.py` — `complete_task` (+ SSE outcome event), `abandon_task`,
`task_capacity_check_for_task` (parallel to goal version; unestimated
tasks return `{ok, unestimated: True}`), `suggest_task_power`
(orchestrates LLM call + assembles interest/contours placeholders).

`api/app.py` — 18 endpoints under `/api/tasks/*`: CRUD + lifecycle
(schedule/start/stop/touch/complete/defer/abandon/goals/estimates) +
selection (backlog-for-day / select-for-day) + LLM Power
(suggest-power) + capacity (per-task verdict) + reset-touched. Mirror
the `/api/goals/*` pattern.

### ✅ Chunk 4 — goals.history projection (`48fe0fe`)
`process.goals.goals_carry_over(graph, now_ts, half_life_seconds,
contour)` — pure projection over completed goal/task `realized_cost`.
`weight = exp(−Δt × ln(2) / half_life_seconds)` (half-life semantics —
4h ago = 0.5 weight). Walks both goal AND task nodes (single
projection over «completed work»). Default contour cogload — replaces
retired `focus_residue` (`aa82d83`).

Wired into `Runtime._capacity_pressure`:
```
cogload_input = max(system2_pressure(loop.ts), goals_carry_over(time.time()))
```
**Bug caught and fixed:** `done_ts` is wall-clock (ISO via
`datetime.now()`), but `loop.ts` is simulation time — never align.
`now_ts` для projection must be wall-clock `time.time()`. 10 tests.

### ✅ Chunk 7 — minimal UI panel (`d7b7fa8`)
`#tasks-panel` inside Goals tab. «На сегодня» chip strip (calls
`/api/tasks/select-for-day` — capacity-aware). Add form with category
select / minutes / complexity slider / V/U/interest sliders. Live tasks
list + last 5 terminal с status badges (6 colored variants), category
chip, deadline, touched_today flag. Action buttons per status —
backlog/scheduled/deferred get `▶ start · ✓ complete · ⏸ defer · ✕
abandon`; in_progress gets `✓ complete · ↩ touch · ■ stop`. Loads
alongside goals via existing `loadGoalsTasks()`.

End-to-end verified via Flask test_client.

### ⏭️ Chunk 8 — substrate-origin scaffold (rolled into session-close)
No code change — `extras["origin"]` field landed throughout Chunks 1-3.
UI filters `?origin=user` so substrate-tasks invisible by default.
Future baddle-own tasks: any caller invokes
`add_task(graph, ..., origin="substrate")` — selection / stats / list
will NOT bleed them into user surfaces. Separate UI panel когда
substrate's-own-goals frontier lands.

---

## Chunks deferred к next session

### 🔜 Chunk 5 — substrate hooks per-(category, bucket)

**Why deferred:** paradigm-deep work, deserves its own arc. Needs
multi-key posterior storage strategy (V2's `SuppressionPosterior` is
single-key per axis name — namespacing per category is а new layer).

**V1 reference (`v1/src/storage/tasks.py complete_task`):**

```
rgk.emit_task_completion(category)                  # per-cat recovery
rgk.emit_task_completion_contours(category, ...)    # per-cat contour distribution
rgk.emit_estimation_ratio(category, actual/est)     # Welford log-space
rgk.emit_task_outcome(category, "complete"|"abandon")  # per-cat outcome
rgk.emit_task_overrun(category, bucket, overrun)    # per-(cat, bucket)
attribute_stress_response(rgk, "complete"|"abandon"|"touch_no_progress")  # 4F
```

**V2 design notes:**

1. **Per-category recovery factor** — recently completed tasks of cat
   damp future selection of same cat. Pure projection over
   `realized_cost` timestamps + category — extension of
   `goals_carry_over` keyed by category. Plug into `complexity_bias`
   parameter of `select_tasks_for_day` (already wired).

2. **Per-category contour distribution posterior** — `posteriors[cat]`
   namespaced bank. New module `core/category_posteriors.py` (mirrors
   `SuppressionPosterior` API). Emits absorb on complete с actual
   contour weights → over time the prior converges к user's real
   per-cat distribution. Used by `suggest_task_power` для contours
   field (currently placeholder).

3. **Per-category estimation ratio Welford** — running mean+M2 в
   log-space от `actual_minutes / estimated_minutes`. New module
   `core/estimation_calibration.py`. Used by
   `task_match.effective_duration_minutes` (multiplier already exists,
   currently identity). Surfaces «routine usually 1.3× estimate» в UI.

4. **Per-(category, bucket) overrun calibration** — 2-key posterior
   (category × peak_pressure_bucket from `task_match.state_bucket`).
   Records actual > estimated boolean per slot. Drives «under high-
   pressure these task types take longer» learning. Plug into
   `complexity_bias` (multiplier > 1.0 в overrun-prone buckets).

5. **4F stress response attribution** — V1 had `attribute_stress_response`
   binding complete/abandon/touch_no_progress к fight/flight/freeze
   patterns. V2's wave_paradigm has Layer 3 force-fire infrastructure;
   needs design pass to decide is this а phase signature, а Hebbian
   coupling, or both.

### 🔜 Chunk 6 — RPE binding к user goal outcomes

**Why deferred:** depends on Chunk 5 (substrate posteriors carry the
RPE signal). Per `planning/v1-goals-task-port-notes.md § 2`:

```
# In Runtime.complete_task / complete_goal:
expected_outcome = goal.extras.get("expected_success", 0.7)
actual_outcome   = 1.0 if completed_in_time else 0.5 if completed_late else 0.0
user_rpe = actual_outcome - expected_outcome
# negative → posterior.absorb(current chem state) → anti-attractor
# positive → already strengthens via Hebbian (no action)
```

Substrate's chem path during goal pursuit becomes learnable territory.
Multi-source RPE — combines с `hybrid_think` final_confidence (existing
single-source RPE) → robust learning signal.

---

## Session deliverables map

| Capability | Status |
|---|---|
| Goal CRUD + predict Beta(α,β) | ✅ existing |
| Task CRUD + 6 statuses | ✅ Chunk 1 |
| Goal × task linking (multi-goal) | ✅ Chunk 1 |
| Activity tracking (segments accumulate) | ✅ Chunk 1 |
| Origin = user/substrate scaffold | ✅ Chunk 1 |
| Backlog priority sort | ✅ Chunk 2 |
| Capacity-aware daily selection | ✅ Chunk 2 |
| LLM Power estimation endpoint | ✅ Chunk 3 |
| Goals coverage suggest (covers/violates) | ✅ Chunk 3 |
| Long-tail carry-over projection | ✅ Chunk 4 |
| UI panel (list / add / lifecycle / today chip) | ✅ Chunk 7 |
| Per-category recovery factor | 🔜 Chunk 5 |
| Per-category contour posterior | 🔜 Chunk 5 |
| Per-(cat, bucket) overrun calibration | 🔜 Chunk 5 |
| 4F stress attribution | 🔜 Chunk 5 |
| Multi-source RPE (user outcomes → biology) | 🔜 Chunk 6 |
| Substrate's own goals/arcs panel | 🔜 Chunk 8+ (post-5/6) |

## Companion paradigm constraints — verified for landed work

- **No magic chem numbers.** Tasks carry through `realized_cost` →
  `goals_carry_over` projection → `capacity_pressure(cognition_pressure=
  max(s2, carry))`. Pure math, no `+= 0.10` bumps.
- **User vs substrate metric split.** All task surfaces filter
  `origin=user` by default. `task_stats` defaults to user origin. UI
  passes nothing → backend defaults к user.
- **No reminders / streaks / gamification.** UI shows live list + chip
  for today's selection. No counters, no «X days in а row», no time-
  in-app tracking. Substrate doesn't ping on missed tasks (existing
  goal mechanism handles miss via posterior absorb).
- **LLM self-narrator preserved.** `suggest_task_power` uses
  `suppress_state_prefix=True` — substrate's chem state doesn't bleed
  into V/U classification output.
