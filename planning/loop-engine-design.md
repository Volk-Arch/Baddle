# Loop engine — Slice 5 design spec

> **Status:** план 2026-05-01. Не реализован.
> **Триггер:** [continuous-substrate.md § Slice 5](continuous-substrate.md), [docs/architecture-rules.md § Правило 8](../docs/architecture-rules.md).
> **Заменяет:** Power formula (multiplicative chain), `dispatcher.budget = 5/hour` magic, `_capacity_reason_text` decision branches.
> **Зависит от:** Slice 0a-g (PersonalState), Slice 1 (capacity_pressure), Slice 2 (frequency_proximities), Slice 3 (named_state proximities), Slice 4 (silence severity score), Slice 0e (per-category posteriors), Power inputs data layer (commit `1b8b8b4`).
> **Не зависит от:** Slice 9 final audit (можно делать после).

---

## Главная мысль

**5 stateless петель** определяют доминирующий «режим» substrate. POLICY_TABLE мапит петлю на dispatcher policy `{filter, tone, suggest, budget_mode}`. Decision layer читает loops через `select_dominant(activate_loops(rgk))`; Power inputs (V/U/interest/contours) консумируется per-task для cost projection.

Никаких stored loop activations — пересчитываются каждый tick. Decay петель **emerges** от substrate drift (Rule 9 § Slice 0g+: substrate axes уже personal, posteriors сами дрейфуют к personal baseline когда стимул исчезает).

`B4_Calibration` встроена как петля — пропорциональна `sync_error_slow`. Future: weights в loop activations калибруются от B4 trend, но v1 — initial seeds из bio prior без adaptation.

---

## Архитектура файлов

**Создать:**
- `src/capacity/loop_engine.py` (~150 LOC)
- `src/capacity/policy_router.py` (~50 LOC)
- `src/capacity/__init__.py`
- `tests/test_loop_engine.py` (~150 LOC)
- `tests/test_policy_router.py` (~50 LOC)

**Изменить:**
- `src/process/signals.py` — Dispatcher принимает `policy` (BUDGET_MAP[mode] вместо hardcoded `budget_per_window=5`)
- `src/process/cognitive_loop.py` — `_loop` tick вычисляет dominant_loop + policy перед dispatch
- `src/storage/prime_directive.py` — log dominant_loop + activations dict
- `src/process/detectors.py` — `detect_capacity_red_state` / `detect_low_capacity_heavy` могут читать loop вместо `pressure >= 0.66` threshold
- `src/process/briefings.py` — `_briefing_tasks` использует `policy["filter"]` вместо `select_tasks_for_briefing(pressure)`
- `src/storage/tasks.py` — `select_tasks_for_briefing` принимает policy + cost projection per Power inputs

**Удалить:**
- `dispatcher.budget_per_window = 5` constant (становится derived от policy)

---

## 5 петель — точные input/output

Все activations ∈ `[0, 1]` через `tanh((linear sum)/2 + 0.5)` чтобы center'ить в 0.5 и получить gradient.

### Substrate observables (inputs)

```python
def _read_substrate(rgk):
    p = rgk.personal
    cap = rgk.project("capacity")
    freq = rgk.frequency_proximities()
    ns = rgk.project("named_state").get("proximities") or {}
    return {
        # Personal posteriors (mean values)
        "drift":         p["agency"].mean - 0.5,        # [-0.5, +0.5]
        "interest_drive": p["gain"].mean,               # [0, 1]
        "stability":     p["hyst"].mean,                # [0, 1]
        "arousal":       p["aperture"].mean,            # [0, 1]
        "plasticity":    p["plasticity"].mean,          # [0, 1]
        "recovery":      p["damping"].mean,             # [0, 1]
        "valence":       p["valence"].mean,             # [0, 1] (0.5 = neutral)
        "agency":        p["agency"].mean,              # [0, 1]
        "burnout":       p["burnout"].mean,             # [0, 1]
        # Capacity (Slice 1)
        "capacity_pressure": cap["pressure"],           # [0, 1] aggregate
        "phys_pressure":     cap["phys_pressure"],
        "affect_pressure":   cap["affect_pressure"],
        "cogload_pressure":  cap["cogload_pressure"],
        # Frequency (Slice 2)
        "short_wave_p":  freq["short_wave"],            # [0, 1]
        "long_wave_p":   freq["long_wave"],
        # Named-state dominant (Slice 3)
        "ns_overload":   ns.get("overload", 0.0),       # [0, 1]
        "ns_apathy":     ns.get("apathy", 0.0),
        "ns_burnout":    ns.get("burnout", 0.0),
        "ns_flow":       ns.get("flow", 0.0),
        "ns_focus":      ns.get("focus", 0.0),
        # Sync error (Friston PE driver)
        "sync_err_slow": rgk.sync_slow.value,           # [0, ~1.7]
        "sync_err_fast": rgk.sync_fast.value,
        # User-side balance (от projection)
        "balance":       rgk.user.balance(),            # ~[0.1, 3.0]
    }
```

### R1_Flow — стабильный прогресс + ресурс + долгий горизонт

```python
def _activate_r1_flow(s):
    # Driver: positive drift + high interest + low capacity pressure +
    #         long-wave proximity + low sync error
    raw = (
        2.0 * s["drift"]                          # [-1, +1]
      + 1.0 * (s["interest_drive"] - 0.5) * 2     # [-1, +1]
      + 1.5 * s["long_wave_p"]                    # [0, 1.5]
      - 1.0 * s["capacity_pressure"]              # [-1, 0]
      - 1.5 * min(1.0, s["sync_err_slow"])        # [-1.5, 0]
      + 1.0 * s["ns_flow"]                        # [0, 1]
    )
    # Range ~[-4.5, +4.5] → tanh → [-1, +1] → shift к [0, 1]
    return 0.5 + 0.5 * math.tanh(raw / 3.0)
```

Peaks при flow state (positive drift, high engagement, calm ВНС).

### R2_Stress — узкая апертура + рассинхрон

```python
def _activate_r2_stress(s):
    raw = (
        1.5 * s["short_wave_p"]                  # [0, 1.5]
      + 1.5 * (s["arousal"] - 0.5) * 2           # [-1.5, +1.5]
      + 2.0 * min(1.0, s["sync_err_slow"])       # [0, 2]
      + 1.5 * s["ns_overload"]                   # [0, 1.5]
      - 1.0 * s["recovery"]                      # [-1, 0]
    )
    return 0.5 + 0.5 * math.tanh(raw / 3.0)
```

Peaks при acute stress: high arousal, tunnel attention, growing PE.

### B1_Homeostasis — default attractor

```python
def _activate_b1_homeostasis(s):
    # Inverse of all extremes — peak when nothing dominant.
    deviation_sum = abs(s["balance"] - 1.0) + s["capacity_pressure"] \
                  + min(1.0, s["sync_err_slow"]) + abs(s["drift"]) * 2
    raw = 2.5 - 1.5 * deviation_sum
    return 0.5 + 0.5 * math.tanh(raw / 2.5)
```

Peaks при «всё спокойно» — никаких extreme deviations.

### B3_Recovery — истощение зоны или падение баланса

```python
def _activate_b3_recovery(s):
    raw = (
        1.5 * s["capacity_pressure"]              # [0, 1.5]
      + 1.0 * (s["burnout"])                      # [0, 1]
      + 1.5 * max(0.0, 0.5 - s["balance"])        # [0, ~0.75] (low balance)
      + 1.0 * s["ns_burnout"]                     # [0, 1]
      + 1.0 * s["ns_apathy"]                      # [0, 1]
      - 0.5 * s["recovery"]                       # [-0.5, 0]
    )
    return 0.5 + 0.5 * math.tanh(raw / 2.5)
```

Peaks при exhaustion / burnout / low balance.

### B4_Calibration — пропорциональна sync_error

```python
def _activate_b4_calibration(s):
    # Always proportional to sync_error_slow — runs alongside main loop.
    raw = 2.5 * min(1.0, s["sync_err_slow"]) - 0.5
    return 0.5 + 0.5 * math.tanh(raw / 1.5)
```

Не competing с other loops для dominance — runs as parallel adjustment signal.

### `select_dominant`

```python
def select_dominant(activations: dict) -> str:
    # B4 не competing — always-on signal, not «mode»
    main = {k: v for k, v in activations.items() if k != "B4_Calibration"}
    sorted_acts = sorted(main.items(), key=lambda kv: -kv[1])
    if not sorted_acts:
        return "B1_Homeostasis"
    top, top_v = sorted_acts[0]
    second_v = sorted_acts[1][1] if len(sorted_acts) > 1 else 0.0
    # Lateral inhibition: ambiguous winner (close to runner-up) → fallback B1
    if top_v - second_v < 0.10:
        return "B1_Homeostasis"
    if top_v < 0.45:
        # No loop activated significantly above neutral → B1 default
        return "B1_Homeostasis"
    return top
```

`B4_Calibration` отдельный — `is_calibrating(activations) → bool` (`activations["B4_Calibration"] > 0.5`) для caller integration.

---

## POLICY_TABLE и BUDGET_MAP

```python
# policy_router.py

from typing import TypedDict, Literal

FilterMode = Literal["loose", "adaptive", "strict", "rest_only"]
ToneMode = Literal["focused", "neutral", "gentle", "calm"]
SuggestMode = Literal["deep_work", "maintain", "decompose", "motor", "observe"]
BudgetMode = Literal["expanded", "derived", "minimal", "recovery", "adaptive"]

class Policy(TypedDict):
    filter: FilterMode
    tone: ToneMode
    suggest: SuggestMode
    budget_mode: BudgetMode

POLICY_TABLE: dict[str, Policy] = {
    "R1_Flow": {
        "filter": "loose",      # less suppression — let the user develop
        "tone": "focused",
        "suggest": "deep_work",
        "budget_mode": "expanded",
    },
    "R2_Stress": {
        "filter": "strict",     # urgency floor higher — drop noise
        "tone": "gentle",
        "suggest": "decompose",
        "budget_mode": "minimal",
    },
    "B1_Homeostasis": {
        "filter": "adaptive",   # default
        "tone": "neutral",
        "suggest": "maintain",
        "budget_mode": "derived",
    },
    "B3_Recovery": {
        "filter": "rest_only",  # only restorative content
        "tone": "calm",
        "suggest": "motor",
        "budget_mode": "recovery",
    },
    # B4 не маппится в Policy — runs parallel; affects calibration only
}

BUDGET_MAP: dict[str, float] = {
    "expanded":  8.0,    # R1 flow — больше signals в час
    "derived":   5.0,    # B1 homeostasis — current default
    "minimal":   1.5,    # R2 stress — почти silent
    "recovery":  0.5,    # B3 recovery — только critical
    "adaptive":  4.0,    # B4 mode (если станет dominant transient)
}

FILTER_URGENCY_FLOOR: dict[str, float] = {
    "loose":     0.3,    # admit lower-urgency signals
    "adaptive":  0.5,
    "strict":    0.75,
    "rest_only": 0.9,    # almost critical-only
}

def get_policy(loop_name: str) -> Policy:
    return POLICY_TABLE.get(loop_name, POLICY_TABLE["B1_Homeostasis"])

def get_budget(loop_name: str) -> float:
    return BUDGET_MAP[get_policy(loop_name)["budget_mode"]]

def get_urgency_floor(loop_name: str) -> float:
    return FILTER_URGENCY_FLOOR[get_policy(loop_name)["filter"]]
```

---

## Power inputs cost projection

Per-task: V/U/interest/contours → vector cost. Используется Dispatcher для emission decision когда сигнал = task-related (briefing suggest, recurring lag).

```python
# tasks.py — после select_tasks_for_briefing уже filter'ит по pressure (Slice 1).
# Slice 5: добавить cost projection per task до filter:

def _project_task_cost(task, rgk) -> tuple[float, float, float]:
    """Returns (phys_cost, affect_cost, cogload_cost) ∈ [0, 1] each.
    
    V (volume), U (uncertainty), interest comb'ятся в base scalar; contours
    распределяют его по 3 контурам.
    """
    V = task.get("volume") or 0.5
    U = task.get("uncertainty") or 0.3
    interest = task.get("interest") or 0.5
    
    # Base scalar: V × U × (2 - interest) — high V high U + low interest = costly
    base = V * (0.5 + 0.5 * U) * (2.0 - interest)
    base = max(0.0, min(1.0, base))
    
    contours = task.get("contours") or _default_contours_for_category(task.get("category"))
    return (
        base * contours.get("phys", 0.2),
        base * contours.get("affect", 0.3),
        base * contours.get("cogload", 0.5),
    )

def _default_contours_for_category(category: str) -> dict:
    """Median-person prior. Из docs/power.md historical reference."""
    DEFAULTS = {
        "work":     {"phys": 0.05, "affect": 0.15, "cogload": 0.80},
        "health":   {"phys": 0.70, "affect": 0.10, "cogload": 0.20},
        "food":     {"phys": 0.60, "affect": 0.10, "cogload": 0.30},
        "social":   {"phys": 0.10, "affect": 0.70, "cogload": 0.20},
        "learning": {"phys": 0.00, "affect": 0.20, "cogload": 0.80},
    }
    return DEFAULTS.get(category, {"phys": 0.20, "affect": 0.30, "cogload": 0.50})


def can_take_task(task, rgk) -> tuple[bool, str | None]:
    """Vector capacity check. Returns (ok, blocking_contour_or_None)."""
    cost = _project_task_cost(task, rgk)
    cap = rgk.project("capacity")
    pressure_per_contour = (
        cap["phys_pressure"], cap["affect_pressure"], cap["cogload_pressure"],
    )
    contour_names = ("phys", "affect", "cogload")
    for name, c, p in zip(contour_names, cost, pressure_per_contour):
        if c > (1.0 - p):  # cost exceeds available headroom
            return False, name
    return True, None
```

`select_tasks_for_briefing` дополняется vector check после complexity-based filter:

```python
# Existing: filter by adjusted_complexity ≤ derived_max_complexity
# New (Slice 5): затем filter by can_take_task
filtered = [t for t in filtered if can_take_task(t, rgk)[0]]
```

---

## Dispatcher integration

**Был:**
```python
dispatcher = Dispatcher(budget_per_window=5, window_s=3600.0)
emitted = dispatcher.dispatch(candidates, now, push_muted=...)
```

**Станет:**
```python
# In cognitive_loop._loop tick:
from .capacity.loop_engine import activate_loops, select_dominant
from .capacity.policy_router import get_policy, get_budget, get_urgency_floor

activations = activate_loops(rgk)
dominant_loop = select_dominant(activations)
policy = get_policy(dominant_loop)

dispatcher.budget_per_window = get_budget(dominant_loop)  # dynamic
urgency_floor = get_urgency_floor(dominant_loop)
candidates = [c for c in candidates if c.urgency >= urgency_floor]

emitted = dispatcher.dispatch(candidates, now, push_muted=...)

# Log to prime_directive.jsonl:
prime_directive.record_tick(
    ..., dominant_loop=dominant_loop,
    loop_activations={k: round(v, 3) for k, v in activations.items()},
)
```

`Dispatcher.budget_per_window` становится mutable per tick. Альтернатива: pass policy в dispatch() per call. Cleanest — second option.

---

## prime_directive logging

```python
# prime_directive.py record_tick — add 2 fields:
def record_tick(..., dominant_loop: str | None = None,
                loop_activations: dict | None = None, ...):
    ...
    if dominant_loop is not None: entry["dominant_loop"] = dominant_loop
    if loop_activations: entry["loop_activations"] = loop_activations
```

После 7-30d data — analyze distribution loop dominance per time-of-day, sync_error trend per loop. Validates Loop dynamics в реальной usage.

---

## B4_Calibration — minimum viable

V1: B4 не adaptive — просто signal «high sync_error mode active». Logged для observability. Future Slice 5b: использовать B4 trend для adjusting weights в `_activate_r1_flow` etc.

Sketch для future Slice 5b:
```python
# loop_weights stored per-loop; updated when B4 high
class LoopWeights:
    r1_drift_w: float = 2.0
    r1_interest_w: float = 1.0
    ...
    
    def calibrate_step(self, sync_error_trend: float, loop_active: dict):
        # Active loop's weights drift down if sync_error rising
        if sync_error_trend > 0:
            for loop_name, active in loop_active.items():
                if active > 0.5:
                    # Reduce weights of contributing inputs
                    ...
```

V1 = static seeds. Adaptive V2 = когда после 30+ days data есть baseline для compare.

---

## Migration plan

**Phase A: build standalone (~3-4ч)**
- Create `src/capacity/` package + `__init__.py`
- Implement `loop_engine.py` activate_loops + select_dominant
- Implement `policy_router.py` POLICY_TABLE / BUDGET_MAP / get_*
- Tests:
  - `test_loop_engine.py` — synthetic substrate states → expected dominant
    - Granny calm → B1 dominant
    - Active flow → R1 dominant
    - Acute stress → R2 dominant
    - Burnout → B3 dominant
    - High sync_error → B4 always-on
  - `test_policy_router.py` — POLICY_TABLE shape, get_budget, get_urgency_floor
- No consumers — pure unit-level.

**Phase B: parallel run (~1ч)**
- Add dominant_loop + loop_activations поля в prime_directive.record_tick
- В cognitive_loop._loop вычислять loop dominance + log, но dispatcher остаётся на budget=5 default
- Run 1-3 days, observe distribution dominant_loop в jsonl

**Phase C: dispatcher loop-aware (~1.5ч)**
- Modify Dispatcher.dispatch signature to accept policy (or budget override)
- cognitive_loop._loop передаёт policy с dominant_loop
- Tests: dispatcher integration smoke

**Phase D: select_tasks_for_briefing vector cost (~1.5ч)**
- Add `_project_task_cost`, `_default_contours_for_category`, `can_take_task` в tasks.py
- Filter в select_tasks_for_briefing: после complexity + после vector cost check
- Tests: synthetic high-cogload task в R2_Stress → blocked

**Phase E: existing detector cleanup (~1ч)**
- `detect_capacity_red_state` / `detect_low_capacity_heavy` могут опираться на `dominant_loop == "B3_Recovery"` instead of `pressure >= 0.66`. Optional simplification.

**Total: ~8-12ч.**

---

## Tests structure

`tests/test_loop_engine.py`:
- `test_b1_dominates_at_neutral_substrate` — все personals 0.5, capacity 0, sync 0 → B1 wins
- `test_r1_dominates_in_flow` — drift>0, interest>0.7, capacity_pressure<0.2, sync<0.1
- `test_r2_dominates_in_stress` — short_wave>0.7, arousal>0.7, sync_err>0.3
- `test_b3_dominates_in_burnout` — capacity_pressure>0.7, burnout>0.5, balance<0.5
- `test_b4_always_active_proportional_to_sync_error`
- `test_select_dominant_lateral_inhibition` — close runners-up → fallback B1
- `test_granny_vs_guy_loop_transitions` — same code paths, different posteriors → different dominant transitions

`tests/test_policy_router.py`:
- `test_policy_table_covers_4_main_loops`
- `test_get_budget_for_each_loop`
- `test_get_urgency_floor_for_each_loop`

`tests/test_loop_dispatcher_integration.py`:
- `test_dispatcher_uses_loop_budget` — R2_Stress → only critical signals emit
- `test_dispatcher_admits_low_urgency_in_flow` — R1_Flow loose filter

`tests/test_task_cost_projection.py`:
- `test_project_task_cost_uses_contours`
- `test_can_take_task_blocks_overload_contour`
- `test_default_contours_for_known_category`

---

## Что НЕ делается в Slice 5 (отложено)

- **B4 adaptive weight calibration** — stay seeds, drift не applied. См. Slice 5b future.
- **Per-axis personal_τ consumption** в loop weights — uses substrate posterior means, не τ. Future если loops станут time-aware (например urgency decay rate per emission proportional к personal_τ).
- **Power inputs UI** — frontend chips/sliders для V/U/interest/contours. Backend ready (commit `1b8b8b4`); UI отдельная wave.
- **Action attribution reverse engineering** — «какая петля dominated когда action была успешной» для long-term per-loop calibration. Future Slice 5c.
- **Dispatcher rewrites accumulating signals path** — accumulating workspace sigтals bypass dispatcher per Rule 7. Loop policy не меняет accumulating path в v1.
- **Per-task `personal_τ_recovery` integration** — task scheduling может учитывать «через какое время user обычно recovers после похожей задачи». Future Slice 5d.

---

## Открытые вопросы

1. **Тест-данные для weights tuning.** Initial seeds (`2.0 * drift + 1.5 * lw_p + ...`) — bio-обоснованы но конкретные коэффициенты произвольны. Calibration через B4 future. До тестирования на realistic data — не знаем какие dominant_loop будут реалистичными per real usage.

2. **B4 как loop vs always-on signal.** В spec выше — отдельный (`select_dominant` исключает B4). Альтернатива: B4 может быть dominant если `sync_error > 0.6`, transitioning user в «calibration mode» с conservative budget. Текущий choice — параллельный signal, не competing.

3. **Push-mute interaction.** Существующий `is_push_muted(rgk)` (mode=='C' OR balance>1.5) уже понижает urgency. С dominant_loop policy — может быть redundant. Возможно push-mute деривируется от dominant_loop (B3_Recovery + R2_Stress → push-mute on). Деferred decision.

4. **Workspace integration.** Workspace.select() имеет own selection logic. Dominant_loop policy может влиять на workspace selection (e.g., promote ratio в R1, suppress в B3). v1 не trogaем.

5. **Loop transition smoothness.** Sharp transition R1 → R2 при one substrate observation pulse может cause UX whiplash (sudden tone shift). EMA на dominant_loop переход (require sustained N ticks before switch) — defer to v2.

---

## Связь

- [continuous-substrate.md § Slice 5 row](continuous-substrate.md) — entry point
- [docs/power.md](../docs/power.md) — Power concepts (V/U/P/interest/contours/daily_spent) — preserved, форма реализации = loop activation
- [docs/architecture-rules.md § Правило 8](../docs/architecture-rules.md) — discrete decision layer как долг
- [src/process/signals.py](../src/process/signals.py) — Dispatcher to be modified
- [src/storage/tasks.py](../src/storage/tasks.py) — select_tasks_for_briefing to be augmented
