# Loop engine — Slice 5 closed spec

> **Status:** реализован 2026-05-01 (Phases A-D done, Phase E audit-only).
> **Closed wave** — этот документ = compact arch reference после реализации.
>
> **Где код:**
> - [src/capacity/loop_engine.py](../src/capacity/loop_engine.py) — 5 петель + `select_dominant` + `is_calibrating`
> - [src/capacity/policy_router.py](../src/capacity/policy_router.py) — POLICY_TABLE / BUDGET_MAP / FILTER_URGENCY_FLOOR
> - [src/process/signals.py](../src/process/signals.py) — `Dispatcher.dispatch(..., policy=...)`
> - [src/storage/tasks.py](../src/storage/tasks.py) — `_project_task_cost` / `can_take_task` / `select_tasks_for_briefing(rgk=)`
>
> **Где tests:**
> - [test_loop_engine.py](../tests/test_loop_engine.py) — 12 tests
> - [test_policy_router.py](../tests/test_policy_router.py) — 9 tests
> - [test_loop_dispatcher_integration.py](../tests/test_loop_dispatcher_integration.py) — 10 tests
> - [test_task_cost_projection.py](../tests/test_task_cost_projection.py) — 17 tests
>
> **Deferred items** — см. [continuous-substrate.md § Slice 5 deferred](continuous-substrate.md).

---

## Главная мысль

**5 stateless петель** определяют доминирующий «режим» substrate. POLICY_TABLE мапит петлю на dispatcher policy `{filter, tone, suggest, budget_mode}`. Decision layer читает loops через `select_dominant(activate_loops(rgk))`; Power inputs (V/U/interest/contours) консумируется per-task для cost projection.

Никаких stored loop activations — пересчитываются каждый tick. Decay петель **emerges** от substrate drift (Rule 9 § Slice 0g+: substrate axes уже personal, posteriors сами дрейфуют к personal baseline когда стимул исчезает).

`B4_Calibration` встроена как петля — пропорциональна `sync_error_slow`. V1 = static seeds; B4 trend → adaptive weights = future Slice 5b.

---

## 5 петель — semantic

| Петля | Driver | Policy budget | Filter | Tone | Suggest |
|---|---|---|---|---|---|
| **R1_Flow** | positive drift + interest + long-wave + low capacity_pressure + low sync_err | expanded (8) | loose (0.3) | focused | deep_work |
| **R2_Stress** | short_wave + arousal + sync_err + ns_overload − recovery | minimal (1) | strict (0.75) | gentle | decompose |
| **B1_Homeostasis** | inverse — peaks при отсутствии deviations | derived (5) | adaptive (0.5) | neutral | maintain |
| **B3_Recovery** | capacity_pressure + burnout + low balance + ns_burnout/apathy | recovery (0) | rest_only (0.9) | calm | motor |
| **B4_Calibration** | proportional к `sync_err_slow` | parallel (не маппится в Policy) | — | — | — |

`B4_Calibration` не competing — `select_dominant` исключает; параллельный always-on signal через `is_calibrating(activations) > 0.5`.

`select_dominant`: argmax с lateral inhibition (gap < 0.10 → fallback B1) + dominance floor 0.45 (top < 0.45 → fallback B1).

---

## Substrate observables (inputs к activations)

`_read_substrate(rgk)` читает per tick:

- **Personal posteriors:** `drift = agency.mean - 0.5`, `interest_drive = gain.mean`, `stability = hyst.mean`, `arousal = aperture.mean`, `plasticity = plasticity.mean`, `recovery = damping.mean`, `valence/agency/burnout` (8 axes, Rule 9)
- **Capacity (Slice 1):** `capacity_pressure / phys_pressure / affect_pressure / cogload_pressure`
- **Frequency (Slice 2):** `short_wave_p / long_wave_p`
- **Named-state (Slice 3):** `ns_overload / ns_apathy / ns_burnout / ns_flow / ns_focus`
- **Sync error:** `sync_err_slow / sync_err_fast` (Friston PE driver)
- **Balance:** `rgk.user.balance()`

Все ∈ [0, 1] кроме `drift` ∈ [-0.5, +0.5] и `balance` ~[0.1, 3.0].

---

## Activation math

Все activations = `0.5 + 0.5 × tanh(raw / scale)` ∈ [0, 1]. Centered 0.5 при raw=0 (neutral).

Conventional веса (initial bio-prior seeds — calibration через B4 future Slice 5b):

```
R1_Flow:  raw = 2.0×drift + 2.0×(interest-0.5) + 1.5×lw_p − 1.0×cap_p − 1.5×min(1,sync_slow) + 1.0×ns_flow
          / scale=3.0
R2_Stress: raw = 1.5×sw_p + 3.0×(arousal-0.5) + 2.0×min(1,sync_slow) + 1.5×ns_overload − 1.0×recovery
          / scale=3.0
B1:       raw = 2.5 − 1.5×(|balance-1| + cap_p + min(1,sync_slow) + 2|drift|)
          / scale=2.5
B3:       raw = 1.5×cap_p + 1.0×burnout + 1.5×max(0, 0.5-balance) + 1.0×ns_burnout + 1.0×ns_apathy − 0.5×recovery
          / scale=2.5
B4:       raw = 2.5×min(1,sync_slow) − 0.5
          / scale=1.5
```

См. [src/capacity/loop_engine.py](../src/capacity/loop_engine.py) для exact формы.

---

## Dispatcher policy integration

`Dispatcher.dispatch(candidates, now, push_muted=..., policy=policy)`:

- `policy=None` → backward-compat default (budget=5, no urgency_floor)
- `policy=Policy{...}` → 
  - `BUDGET_MAP[policy.budget_mode]` overrides budget per call
  - `FILTER_URGENCY_FLOOR[policy.filter]` filters non-critical (critical ≥0.9 bypass)

Drop reasons в `throttle_drops.jsonl`: `expired / dedup / budget / counter_wave / urgency_floor`.

`cognitive_loop._loop` tick:
1. `activations = activate_loops(rgk)` — 1 call
2. `dominant = select_dominant(activations)` + `policy = get_policy(dominant)`
3. Cache `_latest_dominant_loop` + `_latest_loop_activations` для bookkeeping snapshot
4. `dispatcher.dispatch(..., policy=policy)`
5. Snapshot pickup → `prime_directive.record_tick(dominant_loop=..., loop_activations=...)`

---

## Power inputs cost projection

`_project_task_cost(task)` math:

```
base = V × (0.5 + 0.5×U) × (2.0 - interest)   clamp [0, 1]
cost_phys    = base × contours.phys
cost_affect  = base × contours.affect
cost_cogload = base × contours.cogload
```

Defaults: V=0.5, U=0.3, interest=0.5 (median-person). Contours fallback per category в `_DEFAULT_CONTOURS_PER_CATEGORY` (work cogload-heavy 0.80, health phys-heavy 0.70, etc.).

`can_take_task(task, rgk)` per-contour gate: `cost > (1 - pressure_per_contour)` → block + return blocking contour name.

`select_tasks_for_briefing(rgk=...)` filter после complexity-based filter.

---

## prime_directive observability

`record_tick` accepts:
- `dominant_loop: str | None` — name {R1_Flow, R2_Stress, B1_Homeostasis, B3_Recovery}
- `loop_activations: dict | None` — все 5 петель {name → float}

`aggregate()` exposes `dominant_loop_counts` distribution. После 7-30d use → analyze distribution per time-of-day, sync_error trend per loop. Validates loop dynamics в реальном usage.

---

## Связь

- [continuous-substrate.md § Slice 5 row](continuous-substrate.md) — closed migration table entry
- [continuous-substrate.md § Slice 5 deferred](continuous-substrate.md) — все open items (Slice 5b/c/d/e + audit decisions)
- [docs/power.md](../docs/power.md) — Power concepts preserved (V/U/P/interest/contours/daily_spent); форма реализации = loop activation + per-task cost projection
- [docs/architecture-rules.md § Правило 8](../docs/architecture-rules.md) — discrete decision layer как долг (loop engine = главный consumer continuous substrate)
- [docs/architecture-rules.md § Правило 9](../docs/architecture-rules.md) — substrate posteriors fed personal-aware inputs в activations
