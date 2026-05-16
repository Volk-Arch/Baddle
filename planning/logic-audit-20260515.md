# Logic audit — V2 anti-bloat retrospective (2026-05-15)

Per roadmap § Post-merger consolidation + `feedback_v2_anti_bloat`:
«V2 features compose через existing primitives + extras, не new class
hierarchies. Litmus: новый *Manager / *Engine class → stop,
переосмыслить.»

Scan of V2 surface to identify где V3 merger over-orchestrated, где
primitive does simpler. **1224 tests passing throughout** — these are
clarity/simplification opportunities, не functional bugs.

## TL;DR

- **Litmus passes на surface level.** Codebase has 2 `*Tracker` classes
  (HrvSurpriseTracker, SensorCorrelationTracker) — both focused, no
  hidden orchestrators.
- **`Runtime` class IS the implicit god-object** — 3332 LOC, 70+
  methods, every subsystem coordination goes through it. Не named
  «Manager» so litmus didn't catch, but the shape is there.
- **Two known refactors** already в § Unifying principle (state_snapshot
  registry + automatic phase-stamp); not duplicating those here.
- **5 fresh observations** + **2 quick wins** ниже.

## Module LOC top-of-list (suspect by size)

```
3332  api/runtime.py     ← god object
1373  api/app.py         ← Flask routes (mostly fine — each ~30 LOC)
 816  core/projections.py
 628  memory/graph.py
 596  core/posteriors.py
 500  process/llm_gateway.py
 446  process/thought_tools.py
 442  core/precision_map.py
 386  core/anti_attractor.py
 380  process/cognitive_engine.py
 347  process/pump.py
 337  core/cortical_resonator.py
```

`runtime.py` стоит особняком. Это **2.4× больше** следующего файла.

## Findings

### A. `Runtime.tick()` is a 450-LOC procedural orchestrator  ✅ DONE 2026-05-15 (`3664204`)

**Shipped:** 7 sub-loops extracted as subsystem `maybe_*` hooks. Tick
keeps the orchestration sequence; subsystems own gating + side-effects.

- `process.curiosity.maybe_scout(rt)`
- `process.idea_pool.maybe_cultivate_autonomous(rt)`
- `process.rem_cycle.maybe_run(rt)`
- `process.goals.maybe_check_deadlines(rt)`
- `core.anti_attractor.maybe_layer3_disrupt(rt, n_events)`
- `process.long_period_observer.maybe_tick(rt)`
- `process.sync_regime_watcher.maybe_detect_change(rt)` *(new module)*

Tick body: 450 → 254 LOC. Runtime total: 3332 → 2781 (-551, -17%).
Note: did **not** create `process/tick_step.py` per the original
sketch — instead each `maybe_*` lives с its subsystem, which is more
paradigm-coherent (each module owns its concern). Tick stays the thin
sequencer на Runtime.

---

### A. *(original assessment)*



Lines 748-1197. The body is a sequence of conditional triggers (LLM
scout / idea cultivation / HRV surprise / goal deadlines / REM /
intervention events / wave events / dispatcher / counter-wave) — pure
sequencing. None of the logic is *about* Runtime per se; Runtime just
holds the state these triggers mutate.

**Pattern mismatch:** Per anti-bloat principle, this is the «не
procedural orchestration» smell. The triggers themselves живут в
`process/*` modules (scout, pump, rem_cycle, dispatcher, counter_wave
already extracted); the **sequencing** is what bloats Runtime.

**Refactor sketch (medium, ~3-4h):**
- Extract `process/tick_step.py`:
  ```python
  def tick_step(rt: "Runtime", n: int = 1) -> None:
      for _ in range(n):
          _check_autonomic_llm_triggers(rt)
          _check_hrv_surprise(rt)
          _check_goal_deadlines(rt)
          _check_rem_cycle(rt)
          _evolve_substrate(rt)
          _process_wave_events(rt)
          _process_interventions(rt)
          _dispatch(rt)
          rt.loop.tick_count += 1
  ```
- Runtime.tick becomes 2-line delegate.
- Each `_check_*` 30-60 LOC, single responsibility.
- Runtime drops от ~3300 to ~2800 LOC.

**Why deferrable:** tight coupling to `self.*` mutations means careful
moves; tests cover behaviour не сplit. Не urgent — works correctly.

### B. `Runtime.chat()` + chat-related private methods = 600 LOC  ✅ DONE 2026-05-15 (`aec1612`)

3 new modules — `process/chat.py` (pipeline: execute / wave_walk /
ingest_* / is_text_polluted), `process/chat_session.py` (session
threading: build_chat_history / session_history / record_session_turn),
`process/chat_feedback.py` (Bayesian feedback). Runtime keeps 3 thin
delegates (public API stable): `chat()`, `submit_chat_feedback()`,
`session_indices()`. 12 session-threading tests updated к module
functions. `runtime.py` 2781 → 2339 LOC (-442, total -993 от session
start, -30%).

---

### B. *(original assessment)*



Lines 1983-2474. Includes `chat`, `_wave_walk`, `_ingest_*_to_wave`,
`spontaneous`, `_build_chat_history`, `_session_history`,
`_record_session_turn`, `submit_chat_feedback`, `_is_text_polluted`,
`session_indices`.

**Pattern:** chat orchestration на Runtime; primitives live elsewhere
(text_encoder, llm_gateway, wave_proxy). Same shape as tick — sequencer
on the god.

**Refactor sketch (medium, ~3h):**
- Extract `process/chat_step.py`:
  - `chat_step(rt, text, wave_only, session_id, prev_session_indices)`
  - Inline `_wave_walk`, `_ingest_text_to_wave`, `_is_text_polluted`
- Session helpers stay on Runtime (they're 3-method group, OK там).

**Why deferrable:** same as A.

### C. `Runtime.state_snapshot()` is 200 LOC hand-assembled  ✅ DONE 2026-05-15 (`771af05`)

Extracted к `process/state_snapshot.py`. `_build_context(rt)` pre-computes
shared intermediates (HRV / freq_regime / dominant_loop / prox / q_factor)
once per call. `DOMAINS` registry = list of 16 domain functions (kinematic
/ named / capacity / frequency / precision_map / radar / posteriors /
origin_horizon / events / quality / antenna / regime / subsystem_counts
/ curiosity / cortical / clock). `snapshot(rt)` walks + merges → flat
dict (UI back-compat). Runtime delegate = 3 lines. Future nested shape
= metrics tree falls out (deferred, breaking change). `runtime.py`
2339 → 2150 LOC (-189). Total session: 3332 → 2150 = **-1182 LOC, -35%**.

---

### C. *(original assessment)*



Lines 3125-3325. Hand-built dict of ~40 keys. **Already в roadmap as
§ Unifying principle action item** — generate от projection registry.
Not re-stating; flagging как top priority for the unifying refactor.

### D. `Runtime.emissions()` + `_EMISSION_GRAPH_TYPES` + `_EMISSION_KIND_SALIENCE`
   + `_emission_salience()` + `_stage_observation_draft()` = 200 LOC  ✅ DONE 2026-05-15 (`8744971`)

Extracted к `process/emissions.py`. Constants module-level; `collect(rt, …)`
+ `stage_observation_draft(rt, obs)` take rt as param. Runtime keeps thin
delegate methods. Originally batched с F + G в one commit.



Lines 2880-3082. The «emissions» concept (substrate's outward voice)
is **conceptually self-contained** but currently sits на Runtime as
a class-method + classvars block.

**Refactor sketch (small, ~1h):**
- Move к `process/emissions.py`:
  ```python
  _EMISSION_GRAPH_TYPES = {...}
  _EMISSION_KIND_SALIENCE = {...}
  _EMISSION_REGIME_FLOOR = {...}

  def collect(rt, since_ts=None, limit=20, salience_floor=None):
      ...
  ```
- `Runtime.emissions = process.emissions.collect` (bound delegate).
- Drop classvars + 5 private methods from Runtime.

**Quick win value:** ~200 LOC out of runtime.py, single-file move,
no API change.

### E. Workspace wrappers — partial bloat  ✅ DONE 2026-05-15 (`0f32aba`)

`discard_draft` + `pending_drafts` dropped from Runtime — pure pass-throughs
к workspace.* без value-add. `stage_draft` + `commit_draft` kept (embedding
+ phase-tagging — real Runtime concern). Added `memory.workspace.pending_json`
helper для callers. Pattern теперь explicit: Runtime owns ONLY embed/phase-tag
wrappers, everything else direct.



Lines 2825-2878. Four methods:
- `stage_draft` — adds **embedding** before delegating. **Value-add: yes.**
- `commit_draft` — re-encodes embedding after edit + tags phases. **Yes.**
- `discard_draft` — pure pass-through. `from memory.workspace import discard; return discard(rt.graph, did)`. **No value-add.**
- `pending_drafts` — pure pass-through with `draft_to_dict` decorate. **No value-add.**

**Quick win (small, ~15min):** drop `discard_draft` + `pending_drafts`.
Update callers (app.py:1127, app.py:1176, tests/test_workspace.py
×several) к use workspace.* directly. ~20 LOC removed.

**Trade-off:** marginal — symmetry с stage_draft/commit_draft has
DX value. Decide explicitly: «keep all 4 for symmetry» OR «keep only
encoding-related wrappers».

### F. `Runtime.idea_pool` + `_pick_pool_seed` + `cultivate_idea` (150 LOC)  ✅ DONE 2026-05-15 (`8744971`)

Extracted к `process/idea_pool.py`: `cultivate(rt, …)`, `pool(rt, …)`,
`pick_seed(rt)`, `maybe_cultivate_autonomous(rt)` (the last per-tick
hook added в commit A `3664204`). Runtime keeps thin delegates.



Lines 1448-1588. Candidate J landed это feature directly on Runtime.
The logic isn't Runtime-specific — it's «autonomous picker over graph
nodes of type raw_idea». Could live в `process/idea_pool.py`.

**Refactor sketch (small, ~1h):** extract к `process/idea_pool.py`
similar к scout/pump pattern. ~150 LOC out of runtime.py.

### G. Auto-save + auto-tick background daemons на Runtime  ✅ DONE 2026-05-15 (`8744971`)

Extracted к `api/daemons.py`. Thread lifecycle still owned by Runtime
(_save_thread / _tick_thread fields), but start/stop logic moves out.



Lines 538-575 (save daemon) + 1589-1638 (tick daemon). Threading
plumbing on the Runtime class. Not really Runtime concern.

**Refactor sketch (small, ~30min):**
- Extract `api/daemons.py`:
  - `start_save_daemon(rt, interval)`, `stop_save_daemon(rt)`
  - `start_tick_daemon(rt, interval)`, `stop_tick_daemon(rt)`,
    pause/resume.
- Runtime keeps `_save_thread`, `_tick_thread` fields (lifecycle owned
  there), but methods move к daemons module.

## What's NOT bloat (looked, looks clean)

- **`core/projections.py`** (816 LOC) — pure projection functions, no
  state. Big but appropriately so — это math + named_states + capacity
  + balance scales + precision_map projections + dominant_loop.
  Не fragmentable без losing locality.
- **`core/posteriors.py`** (596 LOC) — Bayesian axis posteriors.
  Self-contained.
- **`process/cognitive_engine.py`** (380 LOC) — `hybrid_think`
  orchestrator. **Looked carefully — это правильный module split.**
  Не fits *Engine* litmus despite name: it's a **function with
  helpers**, не a stateful class hierarchy. Substrate IS the judge;
  cognitive_engine just sequences thought_tools calls. Clean.
- **`process/thought_tools.py`** (446 LOC) — declarative tool catalog
  + dispatcher. Each tool ~30 LOC, well-factored.
- **`memory/graph.py`** (628 LOC) — Node + ActionGraph + edge ops +
  link_chat_continuation + retrieve_similar. Single-responsibility.

## Recommended sequence

If pursuing logic audit refactors:

1. **D + F** (~2h) — extract emissions module + idea_pool module. Each
   self-contained, low coupling. Drops ~350 LOC from runtime.py.
2. **G** (~30min) — extract daemons. Drops ~80 LOC, isolates threading.
3. **E** (~15min) — drop redundant wrappers OR decide keep-all-for-
   symmetry. ~20 LOC.
4. **A** (~3-4h) — tick_step extraction. Highest payoff (450 LOC out)
   but highest risk.
5. **B** (~3h) — chat_step extraction. Similar shape к A.
6. **C** — already в § Unifying principle queue (largest payoff, but
   it's a paradigm move not just a refactor).

After 1-5: Runtime drops от ~3330 к ~2400 LOC, more linear top-to-bottom.

## Quick wins (apply now)

Will execute:
- (none — all findings benefit from explicit decision before code moves)

## What this audit confirms

- V3 merger landed cleanly composition-wise. Process modules are
  factored. The **bloat is concentrated в Runtime as orchestrator**.
- The «substrate-as-immune-system» heuristic worked для math/state
  layer. For the *orchestration* layer, no immune signal — Runtime
  grew because it's the only natural home для cross-cutting sequencing.
- Future modules should default к function-on-runtime pattern (per
  thought_tools.py / cognitive_engine.py), не method-on-Runtime.

## Reference

- `feedback_v2_anti_bloat.md` — V2 features compose через existing
  primitives.
- `feedback_v1_port_litmus.md` — easy projection = clean abstraction;
  procedural orchestration = paradigm mismatch.
- roadmap.md § Unifying principle — state_snapshot from projection
  registry (refactor C).
