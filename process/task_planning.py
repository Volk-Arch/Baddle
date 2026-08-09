"""Task planning — split a big task across days по ритму пользователя.

A task carries an effort estimate (`base_minutes`), but nothing distributed it
across days. Flat «2h/day» ignores that the user has good days and slumps. This
module forecasts the user's productive-drive rhythm FORWARD (via the same
timewaves + autonomous_baseline the substrate lives by) and distributes the
task's minutes proportionally — heavier on high-drive days, lighter on dips,
near-zero on the weekend trough (which emerges от the infradian wave, not от a
hardcoded `if weekend`).

Pure functions over time — no graph / no state mutation. The caller stores the
returned plan on the task (`extras["day_plan"]`) and surfaces today's session.
"""

from __future__ import annotations

import datetime as _dt
import math
import time as _time

import numpy as np

from core.diffusion_dynamics import autonomous_baseline
from core.timewaves import TimeWaves
from utils.swallow import swallowed


# Minutes of focused work a peak-drive day can hold. The ONE absolute knob —
# everything else is relative to the forecast rhythm. Auto-calibratable later
# от the user's realized accumulated_seconds history (per auto-calibration
# pattern). Domain default ≈ 4h of deep work on a best day.
PEAK_DAY_FOCUS_MIN = 240.0
# Below this a day is skipped — baddle's «выходной» / deep slump.
MIN_DAY_FOCUS_MIN = 20.0
# Rhythm contrast — exponent amplifying the (subtle) infradian gain signal into
# a visible good-day/slump spread. 1 = proportional к raw drive; higher =
# sharper peaks & lighter troughs. Tuning knob, not paradigm.
RHYTHM_CONTRAST = 8.0
# Days whose drive-ratio (vs the window's best day) falls below this are REST
# days — no work scheduled. Weekends fall here naturally от the infradian
# trough (NOT hardcoded `if weekend` — Igor's emergent-rhythm principle). Only
# a deadline that can't otherwise be met unlocks them (deadline override).
WORKDAY_DRIVE_FLOOR_RATIO = 0.85
# Work-hours window sampled for a day's drive (avg over waking hours).
_WORK_START_H, _WORK_END_H, _WORK_STEP_H = 9, 21, 3

# Ultradian rhythm — max continuous focus a human sustains is ~90 min, then a
# ~20-min refractory dip (BRAC). We already carry an ultradian (90-min) wave in
# core/timewaves. A day's focus budget is realized as ≤90-min blocks с 20-min
# breaks drawn between them — not one unbroken slab.
BLOCK_FOCUS_MAX = 90.0
BLOCK_BREAK_MIN = 20

_WEEKDAY_RU = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]


def rebuild_plan(sessions_in: list[dict], total_minutes: float) -> dict:
    """Rebuild a day_plan dict от user-edited sessions ([{date, minutes}]).
    Recomputes weekday + ultradian blocks per session, re-sorts by date, and
    stamps `user_adjusted` so auto-replan won't clobber it. Used by the plan-
    edit endpoint — the user can adjust minutes / remove / move (change date)."""
    out: list[dict] = []
    for s in sessions_in or []:
        try:
            mins = int(s.get("minutes") or 0)
            d = _dt.date.fromisoformat(str(s["date"]))
        except (ValueError, KeyError, TypeError):
            continue
        if mins <= 0:
            continue
        out.append({
            "date": d.isoformat(),
            "weekday": _WEEKDAY_RU[d.weekday()],
            "minutes": mins,
            "blocks": split_into_blocks(mins),
            "label": "выходной" if d.weekday() >= 5 else "вручную",
            "drive": None,
        })
    out.sort(key=lambda x: x["date"])
    planned = sum(s["minutes"] for s in out)
    total = int(total_minutes or planned)
    return {
        "total_minutes": total,
        "planned_minutes": planned,
        "fits": bool(planned >= total),
        "days": len(out),
        "weekend_override": False,
        "user_adjusted": True,
        "sessions": out,
    }


def split_into_blocks(minutes: float, block_max: float = BLOCK_FOCUS_MAX) -> list[int]:
    """Split a day-session's focus minutes into ≤block_max ultradian blocks,
    distributed evenly (e.g. 240 → [80,80,80], 170 → [85,85], 60 → [60]). A
    20-min refractory break sits between consecutive blocks (caller draws it)."""
    m = int(round(minutes))
    if m <= 0:
        return []
    n = max(1, math.ceil(m / block_max))
    per = m / n
    blocks = [int(round(per / 5.0) * 5) for _ in range(n)]
    blocks[-1] += m - sum(blocks)  # last absorbs rounding remainder
    return blocks


def _week_seconds(dt: _dt.datetime) -> float:
    """Week-relative offset (Monday 00:00 = 0) — the timewaves' time base."""
    return float(dt.weekday() * 86400 + dt.hour * 3600 + dt.minute * 60)


def forecast_day_drive(date: _dt.date) -> float:
    """Predicted productive-drive (gain baseline) for a calendar date, averaged
    over work hours. Rhythm-only — energy/felt held neutral so the variation
    comes purely от the circadian + infradian waves. Weekend damping + mid-week
    peak emerge naturally (infradian modulates gain)."""
    samples: list[float] = []
    for hour in range(_WORK_START_H, _WORK_END_H + 1, _WORK_STEP_H):
        t = _week_seconds(_dt.datetime(date.year, date.month, date.day, hour))
        circ, ultra, infra = TimeWaves.phases_at(t)
        base = autonomous_baseline(
            circ, energy=0.5,
            ultradian_phase=ultra, infradian_phase=infra,
        )
        samples.append(float(base[0]))  # gain axis (DA / drive)
    return float(np.mean(samples)) if samples else 0.5


def _day_label(weight_ratio: float) -> str:
    """Human label for a day's relative drive (ratio to the window's best day)."""
    if weight_ratio >= 0.85:
        return "сильный день"
    if weight_ratio >= 0.55:
        return "норма"
    if weight_ratio > 0.0:
        return "просадка"
    return "выходной"


def plan_task_across_days(
    total_minutes: float,
    start_date: _dt.date | None = None,
    deadline_ts: float | None = None,
    max_days: int = 21,
    peak_day_focus_min: float = PEAK_DAY_FOCUS_MIN,
    rhythm_contrast: float = RHYTHM_CONTRAST,
    weekend_ok: bool = False,
) -> dict:
    """Distribute `total_minutes` across upcoming days, weighted by each day's
    forecast drive. Heavier on strong days, lighter on slumps, ~skipped on the
    weekend trough. Caps each day at its drive-scaled ceiling; if the horizon
    can't hold the total (deadline too tight / max_days), `fits=False`.

    Returns {"sessions": [{date, weekday, minutes, label, drive}],
             "total_minutes", "planned_minutes", "fits", "days"}.
    """
    total = max(0.0, float(total_minutes))
    start = start_date or _dt.date.today()
    # Horizon: до дедлайна (inclusive) либо max_days.
    horizon = max_days
    if deadline_ts is not None:
        try:
            dl_date = _dt.datetime.fromtimestamp(float(deadline_ts)).date()
            horizon = min(max_days, (dl_date - start).days + 1)
        except (OverflowError, OSError, ValueError):
            swallowed()
    horizon = max(1, horizon)

    # Per-day forecast drive + ratio к the window's best day.
    drives = [forecast_day_drive(start + _dt.timedelta(days=i))
              for i in range(horizon)]
    peak_drive = max(drives) if drives else 1.0
    meta: list[dict] = []
    for i, drive in enumerate(drives):
        d = start + _dt.timedelta(days=i)
        meta.append({
            "date": d.isoformat(),
            "weekday": _WEEKDAY_RU[d.weekday()],
            "drive": round(drive, 4),
            "ratio": (drive / peak_drive) if peak_drive > 0 else 0.0,
        })

    def _build(floor_ratio: float) -> tuple[list[dict], float]:
        """Greedy fill earliest-first up to each day's drive-scaled ceiling.
        Days below `floor_ratio` are rest days (skipped). Concentrates work
        into substantial front-loaded sessions; slump days hold less."""
        out: list[dict] = []
        remaining = total
        for m in meta:
            if remaining <= 0:
                break
            if m["ratio"] < floor_ratio:
                continue  # rest day (weekend trough) — no work
            ceil_m = (m["ratio"] ** rhythm_contrast) * peak_day_focus_min
            if ceil_m < MIN_DAY_FOCUS_MIN:
                continue
            minutes = round(min(ceil_m, remaining) / 5.0) * 5
            if minutes < MIN_DAY_FOCUS_MIN:
                continue
            override = m["ratio"] < WORKDAY_DRIVE_FLOOR_RATIO
            out.append({
                "date": m["date"],
                "weekday": m["weekday"],
                "minutes": int(minutes),
                "blocks": split_into_blocks(minutes),
                "label": "выходной·дедлайн" if override else _day_label(m["ratio"]),
                "drive": m["drive"],
            })
            remaining -= minutes
        if 0 < remaining < MIN_DAY_FOCUS_MIN and out:
            out[-1]["minutes"] += int(round(remaining / 5.0) * 5)
        return out, sum(s["minutes"] for s in out)

    # Default: weekdays only (weekends in the trough get NO work). A
    # weekend_ok task uses weekends from the start; otherwise only a deadline
    # that can't otherwise be met unlocks rest days (override).
    primary_floor = 0.0 if weekend_ok else WORKDAY_DRIVE_FLOOR_RATIO
    sessions, planned = _build(primary_floor)
    weekend_override = False
    if not weekend_ok and planned < total and deadline_ts is not None:
        s2, p2 = _build(0.0)
        if p2 > planned:
            sessions, planned, weekend_override = s2, p2, True

    return {
        "total_minutes": int(total),
        "planned_minutes": int(planned),
        "fits": bool(planned >= total or total == 0.0),
        "days": len(sessions),
        "weekend_override": weekend_override,
        "sessions": sessions,
    }


# ── Portfolio scheduler — many tasks share a rhythm-shaped daily budget ─────
# The atom (plan_task_across_days) splits ONE task. The portfolio distributes a
# day's TOTAL focus budget across MANY competing tasks. Concentrate-vs-spread
# («сосредоточиться на одной или нет») comes от the substrate regime, not a
# fixed rule: FLOW/task-absorbed → deep-focus one before next; diffuse → spread
# across a few. Same rhythm budget (weekends off + deadline override).

SPREAD_MAX_TASKS = 3   # in spread mode, up to N tasks share one day


def _deadline_urgency(deadline_ts, now: float, horizon_days: int) -> float:
    """0 (no/far deadline) → 1 (overdue). Drives scheduling priority."""
    if not deadline_ts:
        return 0.0
    days = (float(deadline_ts) - now) / 86400.0
    if days <= 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - days / max(1, horizon_days)))


def plan_portfolio(
    tasks: list[dict],
    concentrate: bool = False,
    start_date: _dt.date | None = None,
    horizon_days: int = 14,
    peak_day_total_min: float = PEAK_DAY_FOCUS_MIN,
    rhythm_contrast: float = RHYTHM_CONTRAST,
    now_ts: float | None = None,
) -> dict:
    """Allocate a rhythm-shaped daily focus budget across MANY tasks.

    `tasks`: [{id, text, remaining_minutes, deadline_ts?, interest?}].
    `concentrate`: True → pour the day into the top task(s), finishing one
    before the next (FLOW / task-absorbed); False → spread across up to
    SPREAD_MAX_TASKS/day (diffuse). Priority = deadline urgency, then interest.
    Weekends off unless deadline pressure forces them (override, like the atom).

    Returns {schedule:[{date, weekday, label, total, items:[{id,text,minutes}]}],
             at_risk:[{id,text,remaining,deadline_ts}], concentrate,
             weekend_override, horizon_days}.
    """
    now = float(now_ts if now_ts is not None else _time.time())
    start = start_date or _dt.date.today()
    live = [t for t in tasks if float(t.get("remaining_minutes", 0) or 0) > 0]
    drives = [forecast_day_drive(start + _dt.timedelta(days=i))
              for i in range(horizon_days)]
    peak = max(drives) if drives else 1.0

    def _run(weekend_ids: set) -> tuple[list[dict], dict]:
        remaining = {t["id"]: float(t["remaining_minutes"]) for t in live}
        sched: list[dict] = []
        for i in range(horizon_days):
            if not any(v > 0 for v in remaining.values()):
                break
            ratio = (drives[i] / peak) if peak > 0 else 0.0
            is_weekend = ratio < WORKDAY_DRIVE_FLOOR_RATIO
            budget = round((ratio ** rhythm_contrast) * peak_day_total_min / 5) * 5
            if budget < MIN_DAY_FOCUS_MIN:
                continue
            date = start + _dt.timedelta(days=i)
            # Weekend days are usable only by weekend_ok (or deadline-override)
            # tasks — work tasks rest. Weekdays: all eligible.
            cands = [t for t in live if remaining[t["id"]] > 0
                     and (not is_weekend or t["id"] in weekend_ids)]
            if not cands:
                continue
            cands.sort(key=lambda t: (
                -_deadline_urgency(t.get("deadline_ts"), now, horizon_days),
                -float(t.get("interest", 0.5)),
            ))
            items: list[dict] = []
            if concentrate:
                b = budget
                for t in cands:
                    if b <= 0:
                        break
                    give = round(min(remaining[t["id"]], b) / 5) * 5
                    if give < MIN_DAY_FOCUS_MIN:
                        continue
                    items.append({"id": t["id"], "text": t["text"],
                                  "minutes": int(give),
                                  "blocks": split_into_blocks(give)})
                    remaining[t["id"]] -= give
                    b -= give
            else:
                topk = cands[:SPREAD_MAX_TASKS]
                if topk:
                    per = budget / len(topk)
                    for t in topk:
                        give = round(min(remaining[t["id"]], per) / 5) * 5
                        if give < MIN_DAY_FOCUS_MIN:
                            continue
                        items.append({"id": t["id"], "text": t["text"],
                                      "minutes": int(give)})
                        remaining[t["id"]] -= give
            if items:
                label = "выходной" if is_weekend else _day_label(ratio)
                sched.append({
                    "date": date.isoformat(),
                    "weekday": _WEEKDAY_RU[date.weekday()],
                    "label": label,
                    "total": sum(x["minutes"] for x in items),
                    "items": items,
                })
        return sched, remaining

    def _at_risk(remaining: dict) -> list[dict]:
        out = []
        for t in live:
            r = remaining.get(t["id"], 0)
            dl = t.get("deadline_ts")
            if r > 0 and dl and (float(dl) - now) / 86400.0 <= horizon_days:
                out.append({"id": t["id"], "text": t["text"],
                            "remaining": int(r), "deadline_ts": dl})
        return out

    base_weekend = {t["id"] for t in live if t.get("weekend_ok")}
    sched, remaining = _run(base_weekend)
    at_risk = _at_risk(remaining)
    weekend_override = False
    if at_risk:  # deadline pressure → also allow at-risk tasks on weekends
        s2, r2 = _run(base_weekend | {a["id"] for a in at_risk})
        if len(_at_risk(r2)) < len(at_risk):
            sched, remaining, weekend_override = s2, r2, True
            at_risk = _at_risk(r2)

    return {
        "schedule": sched,
        "at_risk": at_risk,
        "concentrate": bool(concentrate),
        "weekend_override": weekend_override,
        "horizon_days": horizon_days,
    }
