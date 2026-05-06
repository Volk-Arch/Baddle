"""Briefings — morning briefing section builders + bridge status helpers.

Extracted из cognitive_loop.py (W14.7 split). 12 free functions
(_briefing_sleep / checkin / recovery / capacity / bridges / yesterday /
open_goals / pattern / schedule / food) + 2 status helpers
(_bridges_for_status / _last_bridge_for_status) + _BRIEFING_SECTIONS
registry для render order.

Все функции принимают `loop` (CognitiveLoop) для shared state access —
get_active_activity / plans_today / etc. Не имеют собственного state.
"""
import logging
import time
from typing import Optional

from ..substrate.horizon import get_global_state

log = logging.getLogger(__name__)


# ── Morning briefing section builders (Wave 3 cleanup A5) ────────────
# Каждый builder: (CognitiveLoop) -> dict | None. None = section skipped.
# Try/except + fallback централизован в `_build_morning_briefing_sections`.


def _briefing_sleep(loop) -> Optional[dict]:
    from ..storage.activity_log import estimate_last_sleep_hours
    sleep = estimate_last_sleep_hours()
    if not sleep or not sleep.get("hours"):
        return None
    hrs = sleep["hours"]
    src = "из трекера" if sleep.get("source") == "explicit" else "из пауз активности"
    if hrs >= 7:
        sub, kind = f"Полноценный сон · {src}", "info"
    elif hrs >= 5:
        sub, kind = f"Короткий сон · береги ресурс · {src}", "warn"
    else:
        sub, kind = f"Сильно недоспал · сложные задачи позже · {src}", "warn"
    return {"emoji": "💤", "title": f"Сон {hrs}ч", "subtitle": sub, "kind": kind}


def _briefing_checkin(loop) -> Optional[dict]:
    from ..storage.checkins import latest_checkin
    ci = latest_checkin(hours=36)
    if not ci:
        return None
    parts = []
    if ci.get("energy") is not None:  parts.append(f"E {int(ci['energy'])}")
    if ci.get("focus")  is not None:  parts.append(f"F {int(ci['focus'])}")
    if ci.get("stress") is not None:  parts.append(f"S {int(ci['stress'])}")
    surprise_part = None
    if ci.get("expected") is not None and ci.get("reality") is not None:
        s = ci["reality"] - ci["expected"]
        surprise_part = f"Δ{'+' if s >= 0 else ''}{int(s)}"
    bits = []
    if parts:          bits.append(" · ".join(parts))
    if surprise_part:  bits.append(f"вчера ожидание vs реальность: {surprise_part}")
    if ci.get("note"): bits.append(f"«{ci['note'][:50]}»")
    if not bits:
        return None
    kind = "warn" if (ci.get("stress") or 0) > 70 else "info"
    return {"emoji": "📝", "title": "Последний check-in",
            "subtitle": " · ".join(bits), "kind": kind}


def _briefing_recovery(loop) -> Optional[dict]:
    from ..sensors.manager import get_manager as get_hrv_mgr
    recovery_pct = None
    named_label = None
    try:
        mgr = get_hrv_mgr()
        if mgr.is_running:
            rec = (mgr.get_baddle_state() or {}).get("energy_recovery")
            if rec is not None:
                recovery_pct = int(rec * 100)
        ns = (get_global_state().get_metrics().get("user_state") or {}).get("named_state") or {}
        named_label = ns.get("label") or ns.get("key")
    except Exception:
        pass
    if recovery_pct is None and not named_label:
        return None
    title = "Восстановление"
    if recovery_pct is not None:
        title += f" {recovery_pct}%"
    kind = "neutral"
    subtitle = f"Состояние: {named_label.lower()}" if named_label else ""
    if recovery_pct is not None:
        if recovery_pct >= 80:
            subtitle = (subtitle + " · хороший день для сложного") if subtitle else "Хороший день для сложного"
            kind = "info"
        elif recovery_pct >= 60:
            subtitle = (subtitle + " · начни с важного") if subtitle else "Начни с важного"
        else:
            subtitle = (subtitle + " · лёгкие задачи первыми") if subtitle else "Лёгкие задачи первыми"
            kind = "warn"
    return {"emoji": "⚡", "title": title, "subtitle": subtitle or "—", "kind": kind}


_CAPACITY_REASON_TO_CONTOUR: dict[str, tuple[str, str]] = {
    # raw_reason → (contour_key, human_phrase_ru)
    "hrv_coherence_low": ("phys",    "HRV coherence низкое"),
    "burnout_high":      ("phys",    "burnout высокий"),
    "serotonin_low":     ("affect",  "серотонин просел"),
    "dopamine_low":      ("affect",  "дофамин низкий"),
    "cogload_high":      ("cogload", "перегруз задач"),
}

_CAPACITY_CONTOUR_LABEL_RU: dict[str, str] = {
    "phys":    "тело",
    "affect":  "эмоции",
    "cogload": "когнитивная нагрузка",
}


def _capacity_causal_explanation(reasons: list[str]) -> str:
    """Group raw `capacity_reason` strings by contour + render human phrase.

    «hrv_coherence_low + burnout_high + cogload_high» →
    «тело: HRV coherence низкое, burnout высокий · когнитивная нагрузка:
    перегруз задач».

    Если reasons empty — вернуть «все три контура ok». Unknown reason
    кодов проходят как-есть в свой grouping bucket "other".
    """
    if not reasons:
        return "все три контура ok"

    by_contour: dict[str, list[str]] = {}
    for r in reasons:
        contour, phrase = _CAPACITY_REASON_TO_CONTOUR.get(r, ("other", r))
        by_contour.setdefault(contour, []).append(phrase)

    parts: list[str] = []
    for contour in ("phys", "affect", "cogload", "other"):
        labels = by_contour.get(contour) or []
        if not labels:
            continue
        contour_label = _CAPACITY_CONTOUR_LABEL_RU.get(contour, contour)
        parts.append(f"{contour_label}: {', '.join(labels)}")

    return " · ".join(parts) if parts else "все три контура ok"


def _briefing_capacity(loop) -> Optional[dict]:
    user = get_global_state().get_metrics().get("user_state") or {}
    cap_zone = user.get("capacity_zone")
    if not cap_zone:
        return None
    emoji = {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(cap_zone, "⚪")
    reasons = user.get("capacity_reason") or []
    kind = "info" if cap_zone == "green" else "warn" if cap_zone == "yellow" else "alert"
    # Capacity полишинг: causal explanation — какой контур провисает + почему,
    # а не просто список raw reason кодов.
    sub = _capacity_causal_explanation(reasons)
    return {"emoji": emoji, "title": f"Capacity {cap_zone}", "subtitle": sub, "kind": kind}


BRIDGES_LOOKBACK_SECONDS = 10 * 3600  # окно для briefing «ночные мосты»


def _briefing_bridges(loop=None) -> Optional[dict]:
    """Briefing section: bridges за BRIDGES_LOOKBACK_SECONDS из workspace.list_recent_bridges (W14.5c)."""
    from ..memory import workspace
    cutoff = time.time() - BRIDGES_LOOKBACK_SECONDS
    recent = workspace.list_recent_bridges(since_ts=cutoff, limit=10)
    if not recent:
        return None
    first = (recent[0].get("text") or "")[:80]
    if len(recent) == 1:
        return {"emoji": "🌙", "title": "Scout нашёл 1 мост",
                "subtitle": f"«{first}»", "kind": "highlight"}
    return {"emoji": "🌙", "title": f"Scout нашёл {len(recent)} мостов",
            "subtitle": f"Первый: «{first}»", "kind": "highlight"}


def _bridges_for_status(limit: int = 5) -> list:
    """Helper для get_status — UI shape contract:
    [{ts, text, source, quality}] из committed bridge actions
    (read frontend через /loop/status).
    """
    from ..memory import workspace
    nodes = workspace.list_recent_bridges(since_ts=0.0, limit=limit)
    return [{
        "ts": float(n.get("committed_at") or 0),
        "text": n.get("text") or "",
        "source": n.get("source") or n.get("action_kind"),
        "quality": n.get("quality"),
    } for n in nodes]


def _last_bridge_for_status() -> Optional[dict]:
    """Last bridge для DMN gate diagnostics (UI shape contract)."""
    items = _bridges_for_status(limit=1)
    return items[0] if items else None


def _briefing_yesterday(loop) -> Optional[dict]:
    """Richer yesterday card: items list of done/abandoned tasks +
    recurring instances + constraint violations. Each item — short label
    (2-3 words) с emoji marker. Tap item / button → LLM summary
    через `/briefings/yesterday-summary` (on-demand, не call'им здесь).
    """
    from .yesterday_stats import collect_yesterday_stats, has_meaningful_data
    stats = collect_yesterday_stats()
    if not has_meaningful_data(stats):
        return None

    act = stats["activity"]
    tasks_st = stats["tasks"]
    goals_st = stats["goals"]

    # Compact subtitle: hours by category + switches (одна строка контекста).
    parts: list = []
    cat_h = act.get("by_category_h") or {}
    top = sorted(cat_h.items(), key=lambda kv: kv[1], reverse=True)[:2]
    by_cat = ", ".join(f"{c} {h}ч" for c, h in top if h > 0.1)
    if by_cat:
        parts.append(by_cat)
    sw = act.get("switches", 0)
    if sw:
        parts.append(f"{sw} переключений")
    subtitle = " · ".join(parts) if parts else "—"
    total_h = act.get("total_h") or 0
    title = f"Вчера: {total_h}ч" if total_h else "Вчера"

    # Items list — short labels per task / goal event. Order by priority:
    # violations (warning) → done (positive) → abandoned → recurring →
    # deferred. Cap = 10 items total чтобы card не разрастался.
    def _short(s: str, n: int = 28) -> str:
        s = (s or "").strip()
        if len(s) <= n:
            return s
        return s[:n - 1].rstrip() + "…"

    items: list = []
    # Violations first (the most actionable signal)
    for d in (goals_st.get("details") or []):
        if d.get("role") != "violated":
            continue
        cnt = d.get("count", 1)
        suffix = f" ×{cnt}" if cnt > 1 else ""
        items.append({"kind": "violation", "emoji": "⚠",
                       "label": _short(d.get("goal_text") or "") + suffix})
    # Done tasks
    for t in (tasks_st.get("done") or []):
        items.append({"kind": "done", "emoji": "✓",
                       "label": _short(t.get("text") or "")})
    # Abandoned
    for t in (tasks_st.get("abandoned") or []):
        items.append({"kind": "abandoned", "emoji": "✕",
                       "label": _short(t.get("text") or "")})
    # Recurring instances (covered) — после tasks потому что often noisy
    for d in (goals_st.get("details") or []):
        if d.get("role") != "covered":
            continue
        cnt = d.get("count", 1)
        suffix = f" ×{cnt}" if cnt > 1 else ""
        items.append({"kind": "covered", "emoji": "♻",
                       "label": _short(d.get("goal_text") or "") + suffix})
    # Deferred
    for t in (tasks_st.get("deferred") or []):
        items.append({"kind": "deferred", "emoji": "⏭",
                       "label": _short(t.get("text") or "")})

    if len(items) > 10:
        items = items[:10]

    return {
        "emoji": "📊",
        "title": title,
        "subtitle": subtitle,
        "items": items,
        "kind": "neutral",
        "actions": [{"label": "📝 Подробнее", "action": "yesterday_summary"}],
    }


def _briefing_open_goals(loop) -> Optional[dict]:
    from ..storage.goals_store import list_goals
    open_goals = list_goals(status="open", limit=3)
    if not open_goals:
        return None
    first = (open_goals[0].get("text") or "")[:70]
    return {"emoji": "🎯",
            "title": f"Открытых целей: {len(open_goals)}",
            "subtitle": f"Первая: «{first}»", "kind": "neutral"}


def _briefing_pattern(loop) -> Optional[dict]:
    from .patterns import patterns_for_today
    today_patterns = patterns_for_today()
    if not today_patterns:
        return None
    today_patterns.sort(key=lambda p: p.get("detected_at", 0), reverse=True)
    hint = today_patterns[0].get("hint_ru") or ""
    if not hint:
        return None
    return {"emoji": "💡", "title": "Паттерн на сегодня",
            "subtitle": hint, "kind": "highlight"}


def _briefing_schedule(loop) -> Optional[dict]:
    from ..storage.plans import schedule_for_day
    sched = schedule_for_day()
    if not sched:
        return None
    todo = [s for s in sched if not s.get("done") and not s.get("skipped")]
    recurring = [s for s in sched if s.get("kind") == "recurring"]
    n_todo, n_total, n_rec = len(todo), len(sched), len(recurring)
    import datetime as _dt
    preview_parts = []
    for it in sorted(todo, key=lambda x: x.get("planned_ts") or 0)[:3]:
        t = _dt.datetime.fromtimestamp(it.get("planned_ts") or 0).strftime("%H:%M")
        preview_parts.append(f"{t} {it.get('name', '')[:30]}")
    preview = "; ".join(preview_parts) if preview_parts else "все выполнено"
    title = f"План: {n_todo}/{n_total}"
    if n_rec > 0:
        title += f" · {n_rec} привычек"
    kind = "highlight" if n_todo > 0 else "info"
    return {"emoji": "📋", "title": title, "subtitle": preview, "kind": kind}


def _briefing_food(loop) -> Optional[dict]:
    from ..storage.user_profile import load_profile, get_category
    from ..storage.plans import schedule_for_day
    import datetime as _dt
    food_cat = get_category("food", load_profile())
    has_prefs = bool(food_cat.get("preferences") or food_cat.get("constraints"))
    if not has_prefs:
        return None
    has_morning_food = any(
        s for s in schedule_for_day()
        if s.get("category") == "food"
        and (s.get("planned_ts") or 0)
        and _dt.datetime.fromtimestamp(s["planned_ts"]).hour < 11
    )
    if has_morning_food:
        return None
    prefs = food_cat.get("preferences") or []
    cons = food_cat.get("constraints") or []
    pref_str   = " · любишь: " + ", ".join(prefs[:2]) if prefs else ""
    constr_str = " · избегай: " + ", ".join(cons[:2]) if cons else ""
    return {"emoji": "🍳", "title": "Завтрак?",
            "subtitle": f"Нет плана на утро{pref_str}{constr_str}.",
            "kind": "info",
            "actions": [{"label": "Выбери для меня", "action": "food_suggest"}]}


def _briefing_tasks(loop=None) -> Optional[dict]:
    """Slice 1 (Rule 8): continuous capacity-aware briefing.

    Algorithm: capacity_pressure ∈ [0, 1] → select_tasks_for_briefing →
    up to N tasks (smooth gradient, ниже pressure меньше budget) priority-
    sorted + diversified by category.
    """
    from ..substrate import get_global_rgk
    rgk = get_global_rgk()
    cap = rgk.project("capacity")
    pressure = float(cap.get("pressure", 0.0))

    from ..storage import tasks as tasks_module
    # Slice 5 Phase D: pass rgk → per-contour vector cost filter после complexity.
    candidates = tasks_module.select_tasks_for_briefing(pressure, rgk=rgk)
    if not candidates:
        # High-pressure rest hint (pressure >= OVERLOAD_PRESSURE_HIGH ≈ 2 of 3 contours overloaded)
        from ..capacity.cognitive_load import OVERLOAD_PRESSURE_HIGH
        if pressure >= OVERLOAD_PRESSURE_HIGH:
            return {"emoji": "🔴", "title": "Сегодня — отдых",
                    "subtitle": f"capacity pressure {pressure:.2f} — задачи не предлагаю",
                    "kind": "warn"}
        return None

    # Format: «N задач сегодня». Per-task action label теперь показывает
    # ⚠ если cognitive_strain_warning + effective duration если available.
    from .task_state_match import (
        cognitive_strain_warning, effective_duration_minutes,
    )
    n = len(candidates)
    first_text = (candidates[0].get("text") or "")[:60]
    title = f"{n} {'задача' if n == 1 else 'задач'} на сегодня"
    subtitle = f"начни с «{first_text}»" if n == 1 else \
               f"первая: «{first_text}»"

    actions = []
    items: list = []
    for t in candidates:
        text = (t.get("text") or "")[:40]
        warn = cognitive_strain_warning(t, rgk)
        eff = effective_duration_minutes(t, rgk)
        base = t.get("estimated_duration_min")
        prefix = "⚠ " if warn["warn"] else ""
        suffix = ""
        if eff and base and eff > base:
            suffix = f" · {base}→{eff}мин"
        actions.append({
            "label": f"{prefix}{text}{suffix}",
            "action": f"task_start:{t['id']}",
        })
        if warn["warn"]:
            reason = (warn["reasons"] or ["state×task mismatch"])[0]
            # Compact chip — short task name только. Reason живёт в action
            # button label / tooltip; chip держит chip-shape consistent с
            # yesterday recap (✓ X / ✕ X — 2-3 слова max).
            items.append({
                "kind": "violation",   # reuse red-amber chip styling
                "emoji": "⚠",
                "label": text[:28],
                "tooltip": reason,
            })
    section: dict = {
        "emoji": "📋",
        "title": title,
        "subtitle": subtitle,
        "kind": "highlight",
        "actions": actions,
    }
    if items:
        section["items"] = items[:5]
    return section


def _briefing_touched_yesterday(loop=None) -> Optional[dict]:
    """W12 part А: «работал но не закончил» (touched_today из вчера) —
    приоритет в morning briefing для продолжения сегодня."""
    from ..storage import tasks as tasks_module
    touched = tasks_module.get_touched_today()
    if not touched:
        return None
    n = len(touched)
    first = (touched[0].get("text") or "")[:60]
    title = (f"Не закончил вчера: «{first}»" if n == 1
             else f"{n} незавершённых вчера")
    actions = [
        {
            "label": (t.get("text") or "")[:40],
            "action": f"task_start:{t['id']}",
        }
        for t in touched[:5]
    ]
    return {
        "emoji": "🔄",
        "title": title,
        "subtitle": "продолжить или абандонить",
        "kind": "info",
        "actions": actions,
    }


# ── W16.4 — Adiabatic adjustment (thin glue над W16.2 + W16.5) ──────────
# Briefing section про top axis drift — context для interactive probe который
# отдельно эмитится через detect_axis_mismatch_probe (если drift > 0.4).
# Адиабатика = медленная настройка: morning context — лучшее время для
# re-tuning ткани перед активным днём.

_AXIS_LABELS_RU = {
    "dopamine_gain":            "мотивация (DA)",
    "serotonin_hysteresis":     "терпение (5-HT)",
    "norepinephrine_aperture":  "фокус (NE)",
    "acetylcholine_plasticity": "обучение (ACh)",
    "gaba_damping":             "границы (GABA)",
}


def _briefing_resonance_check(loop) -> Optional[dict]:
    """W16.4 adiabatic adjustment — interactive probe в morning briefing.

    «Адиабатика» = медленная re-настройка ткани в low-pressure окне (утро).
    Spec: при drift по axis генерируем analogy probe прямо в briefing — у
    юзера есть слот на ответ перед активным днём.

    Двухуровневая логика:
      - drift < 0.3                → skip (нет существенного дрейфа)
      - drift в [0.3, 0.4)         → info-only section, без probe (heads-up)
      - drift >= 0.4               → kind="probe" с inline textarea + submit

    Probe pulls вопрос через `pick_analogy("axis", axis_name=max_axis)` и
    тут же `mark_emitted` — это **rate-limit coordination** с W16.2:
    detect_axis_mismatch_probe в течение дня не дублирует тот же probe
    (pick_analogy вернёт None из-за cooldown 24h).

    Если сегодня тот axis уже был эмитнут (cooldown active) — pick_analogy
    возвращает None, section deвgrades в info-only.
    """
    try:
        from ..substrate.rgk import get_global_rgk
        rgk = get_global_rgk()
        wave = rgk.sync_error_wave()
        max_val = float(wave.get("max_value") or 0)
        if max_val < 0.3:
            return None
        max_axis = wave.get("max_axis") or ""
        label = _AXIS_LABELS_RU.get(max_axis, max_axis)

        # Tier 1 — info-only при умеренном drift
        if max_val < 0.4:
            return {
                "emoji":    "📡",
                "title":    f"Слежу: {label}",
                "subtitle": f"Drift {max_val:.2f} — в коридоре, мягкая настройка.",
                "kind":     "info",
            }

        # Tier 2 — interactive probe при существенном drift
        from ..transfer.analogies import pick_analogy, mark_emitted
        question = pick_analogy("axis", axis_name=max_axis) if max_axis else None

        if question is None:
            # Rate-limited (already emitted today для этого axis) — info fallback
            return {
                "emoji":    "📡",
                "title":    f"Drift: {label}",
                "subtitle": f"{max_val:.2f} — probe сегодня уже был. Завтра следующий.",
                "kind":     "info",
            }

        # Mark emitted — detect_axis_mismatch_probe в течение дня не дублирует
        mark_emitted(question)
        return {
            "emoji":           "📡",
            "title":           question.text_ru,
            "subtitle":        f"axis {label} · drift {max_val:.2f} → target {question.target_state_key}",
            "kind":            "probe",
            "question_key":    question.key,
            "deficit_kind":    question.deficit_kind,
            "target_state_key": question.target_state_key,
        }
    except Exception as e:
        log.debug(f"[briefing_resonance_check] failed: {e}")
        return None


# Order = render order. Skip section'у легко: убрать строку из registry.
_BRIEFING_SECTIONS: list = [
    ("sleep",      _briefing_sleep),
    ("checkin",    _briefing_checkin),
    ("recovery",   _briefing_recovery),
    ("capacity",   _briefing_capacity),
    ("resonance",  _briefing_resonance_check),   # W16.4 — после capacity factual
    ("touched",    _briefing_touched_yesterday),
    ("bridges",    _briefing_bridges),
    ("yesterday",  _briefing_yesterday),
    ("open_goals", _briefing_open_goals),
    ("pattern",    _briefing_pattern),
    ("schedule",   _briefing_schedule),
    ("tasks",      _briefing_tasks),
    ("food",       _briefing_food),
]
