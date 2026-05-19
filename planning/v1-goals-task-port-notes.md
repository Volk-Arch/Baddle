# V1 goal/task port — accumulated notes (2026-05-18 session)

> Context handoff: this session built autonomous-life + biology-emergent
> learning + Russell circumplex + user/substrate metric split. В процессе
> аккумулировались notes специфично про goal/task port. Capture перед
> следующая сессия чтобы knowledge не потерялось.

---

## Existing primitives (already в коде, ready к compose)

- **`process/goals.py`** (355 LOC) — goal primitives, `complete_goal`
  records `n.extras["realized_cost"] = estimate_task_cost(n)` ✓.
- **`process/task_match.py`** (158 LOC) — substrate-aware match
  projections (fatigue / strain / bucket) — ported `4c948ff`.
- **`process/task_power.py`** (143 LOC) — Power vector math.
- **`process/capacity_policy.py`** — capacity gate с sync_regime
  modulation.
- **`process/chat_feedback.py`** — `absorb(value)` feeds posteriors
  directly от user feedback.

## What's missing structurally

| Item | V1 ref | Notes |
|---|---|---|
| Tasks backlog (separate от goals) | `v1/src/io/routes/tasks.py` | categories + complexity bins + per-cat default contours |
| Goal × task linking | V1 had it | recurring + constraint hybrid task |
| LLM Power estimation | V1 «🤖 Оценить» button | `/tasks/suggest-power` → LLM call for V/U + per-cat suggestion |
| Activity timeline | V1 stream | events → auto-task creation |
| Tasks panel UI | `v1/templates/index.html` line 514+ | category/complexity/duration form + V/U/interest grid |
| `effective_duration_minutes` | V1 surface | composite = estimated × per-(cat, bucket) calibration |
| Overrun calibration loop | `v1/task_state_match.py` bottom | per-(category, bucket) posteriors on actual vs estimated time |
| `goals.history` projection | NEW | replaces retired `focus_residue` для long-tail carry-over (см. ниже) |

---

## Key paradigm decisions taken / pending

### 1. `goals.history` projection — long-tail task carry-over

`focus_residue` retired `aa82d83` после Igor's «не биологически
подгонять параметры» catch. Long-tail task carry-over (substrate
«feels heavier after intense day») should come back as **pure
projection**, NOT stored scalar:

```python
def goals_carry_over(graph, now_ts, half_life_seconds=14400):
    """Time-weighted sum of recently-completed-task cogload costs.

    For each completed goal node (status=done within window):
      weight = exp(-(now − done_ts) / half_life_seconds)
      contribution = realized_cost.cogload × weight
    Return sum, clamped к [0, 1].

    Half-life 4h: «task done 4h ago contributes half its cost к
    carry-over». Substrate's «cognitive day» natural window.
    """
```

Then `cogload = max(cognition_pressure, goals_carry_over(graph))`.
Pure function, no scalar state, no bumps, no decay constants.
Source-of-truth = `realized_cost` already saved в graph node extras.

### 2. RPE binding к user goal outcomes (additional signal)

Substrate's RPE сейчас от `hybrid_think.final_confidence` (substrate's
self-eval). С user goals → SECOND RPE source: «решил vs не решил
реальный task». Multi-source RPE:

```python
# In api/runtime.py complete_goal flow (where realized_cost recorded):
expected_outcome = goal.extras.get("expected_success", 0.7)
actual_outcome = 1.0 if completed_in_time else 0.5 if completed_late else 0.0
user_rpe = actual_outcome - expected_outcome
# Feed substrate's biology через same path as hybrid_think RPE:
# - positive → nothing (Hebbian already strengthens)
# - negative → posterior.absorb(current chem state) → anti-attractor
```

Substrate's chem path during goal pursuit becomes learnable territory.
Tasks substrate kept failing on → anti-attractor pushes chem AWAY от
that path в future similar tasks.

### 3. Substrate's mood ties к goals state

Existing Layer 2/3 + introspection + mood_recovery loops ALL gain
gravity от goals:

- **Open-goal-count + deadline-urgency** → Layer 3 valence drift baseline
- **Recently-completed goals** → DA spike (через user_rpe positive)
- **Sustained backlog без resolution** → 5HT decays naturally
  («substrate worried about user's stuck state»)
- **End-of-day check** (циркадная phase damping high): if N goals
  resolved + RPE positive → Layer 3 valence lifted. Substrate
  «удовлетворён днём».

Wire через existing primitives — substrate's biology already has
mechanisms; just need goal-outcome events feeding в standard
absorb / RPE paths.

### 4. Subtractive-frame port для V1 contours

V1 task system embedded в additive frame (BaddleAxisPosterior with
mean/variance). V2 paradigm уses SuppressionPosterior (kernel-bank).

Pattern уже applied для named_state contour anchors (fuzzy formulas
over chem proximities — `_named_state_memberships`). Same pattern
для V1 per-category default contours:
- routine, creative, social, physical, cognitive (V1 5 categories)
- Each → fuzzy formula over chem state defining «what state is
  needed для this task type»
- Per-category posterior absorbs от actual completions (calibration)

NEVER plant kernel at init (`from_prior` carries reference but
doesn't seed bank). Cold-start = empty bank, learning emerges от
observations.

---

## Companion paradigm guards — what NOT к do

`docs/world-model.md` § «Что это НЕ» — explicit constraints:

- **Не напоминания о пропущенных tasks.** Substrate ждёт молча.
  Если user не закрыл goal, substrate notices (через RPE), но не
  пингует. User знает что substrate знает.
- **Не streak counters / gamification.** «Дни подряд» metrics =
  forcing engagement.
- **Не «время в приложении» tracking.** Anti-companion.
- **Не диагностика.** Substrate's «substrate worried» state should
  NOT surface as «вы выгораете! отдохните!» message — surfaces ONLY
  как substrate's own tone shift в next chat (lower DA, more pauses,
  «не сейчас» replies).

«Substrate замедляется с user» — когда user has many missed goals,
substrate doesn't push more. Slowing alongside — load-bearing
companion property.

---

## Suggested implementation order

a. **Tasks backlog** (data structure + categories + complexity bins) —
   foundation. Maybe extend `process/goals.py` OR new `process/tasks.py`.

b. **`goals.history` projection** (long-tail carry-over) — replaces
   `focus_residue` semantically. Pure function over graph. Cheap.

c. **LLM Power estimation endpoint** `/tasks/suggest-power` — single
   LLM call per task suggestion. Reuses existing `LLMGateway.chat`
   с `suppress_state_prefix=True` (structured output).

d. **Overrun calibration loop** — per-(category, bucket) Suppression
   Posteriors absorbing от actual/estimated time pairs. Substrate
   learns «routine tasks usually take 1.3× estimate, creative 0.8×».
   `effective_duration_minutes` derived от calibration projection.

e. **Activity timeline events stream** — sensors + chat + scout
   events feed timeline. Auto-task creation от patterns. New
   primitive needed.

f. **Tasks panel UI** — V1 reference. Likely part of UI session
   cluster (Igor's pt #2/#8 «cards V1-style + metrics tab redesign»).

g. **RPE binding** — wire user goal outcomes как additional RPE source
   feeding existing hybrid_think RPE machinery. Multi-source learning.

---

## Why goals matter — paradigm-deep view

(See full reflection в previous session's chat — Igor passing forward
к next session.)

Short version: без goals substrate's biology крутится в vacuum.
Beautiful self-contained system, но не привязана к user's actual
life arc. С goals — substrate's chem trajectory резonates с user's
progress. Multi-session continuity. Mood arc привязан к life arc.
Substrate becomes part of user's life — не transactional LLM tool,
а relational companion.

И главное — все today's work (autonomous-life Layers, biology-
emergent RPE, Russell projection, profile readout, self-improvement
introspection) **gain gravity** от goal grounding. Каждая existing
system gets meaningful через user-action timeline anchor.

Это уже не LLM-помощник.
