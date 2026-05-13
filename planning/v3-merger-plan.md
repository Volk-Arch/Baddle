# V3 merger plan — V2 wave substrate × V1 task-solving

> **Research output 2026-05-13.** Two parallel audits:
> - **V1 audit** (Agent 1): `v1/src/` 31,992 LOC — what to port concretely
> - **V2 design synthesis** (Agent 2): docs/ — what spec prescribes для task-solving under wave paradigm
>
> Both reports preserved в commit message + git log. This doc is the
> reconciled plan: **V2's wave substrate is immutable core; V1 contributes
> UX patterns + task domain knowledge; V3 = composition, не rewrite**.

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

## Phased plan

### Phase 3a — Substrate wiring (~1 week, ~300 LOC + tests)

**Goal:** V2 substrate observables fully composable для task-domain consumers.
No task-specific code yet.

- [ ] **policy_router** (`process/capacity_policy.py`):
  - `POLICY_TABLE` keyed by `(sync_regime, dominant_loop?)` → `{tone, budget_mode, filter_urgency_floor}`
  - Consumers: chat path, scout/pump LLM calls, dispatcher
- [ ] **cognition load → LLM gating actually wired**: `should_defer_llm()` checked при curiosity_scout, G4 wave probe. Currently exposed но not enforced.
- [ ] **Loop label** (optional observability): tag tick с dominant_loop label (R1_Flow / R2_Stress / B1 / B4 / B3) — derived from posteriors. Surface в state_snapshot для UI chip.
- [ ] **Tests:** policy table coverage, dispatcher routing, cognition gating wires.

**Deliverables:** Sub-policy_router routes LLM behavior per regime. CognitionLoad enforces budget. Substrate observables exposed для downstream task logic.

---

### Phase 3b — Workspace + session threading (~1 week, ~400 LOC + tests)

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

### Phase 3c — Task model V/U (~1 week, ~300 LOC + tests)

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

### Phase 3d — Briefing + tool catalog (~1 week, ~400 LOC + tests)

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

### Phase 3e — Validation + polish (~1 week)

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

---

## Litmus tests (per phase commit)

Per `feedback_v2_anti_bloat`:
- ❌ New `*Manager` / `*Engine` class — stop, reuse existing primitive
- ✅ Compose через existing substrate observables + UX layer

Per `feedback_no_backward_compat`:
- Clean breaks OK, no V1 shim shims

Per `feedback_docs_not_authority`:
- Spec orients, не constrains. If V2 substrate observable doesn't exist yet, defer phase until landed.

---

## Estimated total

- Phase 3a: ~300 LOC
- Phase 3b: ~400 LOC
- Phase 3c: ~300 LOC
- Phase 3d: ~400 LOC
- Phase 3e: validation
- **Total: ~1400 LOC + tests** for V3 task-solving layer on top of V2's ~10000 LOC substrate.

V1 had 31,992 LOC. V3 port ratio: ~4% — selective patterns + UX, not bulk code.

---

## Связь
- [roadmap.md](roadmap.md) — active candidates + companion gap-closure status
- `project_v1_v2_merger_direction.md` (memory) — strategic framing
- `project_v2_companion_paradigm_20260513.md` (memory) — V2 substrate state
- `docs/wave-paradigm.md` + `docs/resonance-model.md` — V2 spec foundation
- `docs/power.md` + `docs/loop-engine.md` + `docs/capacity-design.md` — V1 design docs still load-bearing для task model

---

**Status:** Research complete. Awaiting decision: start Phase 3a (substrate wiring / policy_router), or pause + review plan?
