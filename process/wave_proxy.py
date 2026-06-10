"""Wave proxy — first-responder for HABITUAL time-pattern recall.

  - **Time-anchored** (Role 4) — «обычно по утрам», «в это время дня»
    → resonant_at_time(now) surfaces nodes created at a similar circadian
    phase in past sessions. The cyclic timewave signature IS the right
    primitive for a HABITUAL question (what usually happens at this hour).

Two intents used to live here too, each later subsumed by gateway grounding
(the regex first-responder dissolves once a recognition-based channel covers it):

  - Semantic «помнишь когда…» (Role 1) → wave-grounding in llm_gateway: the LLM
    ALWAYS verbalizes, grounded in adaptive_resonance_threshold outliers — by
    recognition, not keyword.
  - Chronological «вчера / N дней назад» (Role 5, removed 2026-06-10) → the
    process channel: `parse_time_filter` + `ActionLogEntry.wall_ts` window the
    substrate's lived acts by CALENDAR time and the LLM verbalizes (honest-empty
    note when the window is blank). The timewave card here matched the CYCLIC
    moment instead (same circadian phase ≈ «вчера»), so a calendar question
    surfaced seconds-old items at «74% по фазе времени» — raw card, no LLM,
    wrong semantics for a calendar ask. Cyclic matching stays for the habitual
    intent above, where it is the correct reading.

Pattern в chat handler:

    handled = try_handle(rt, message)
    if handled is not None:
        return handled  # wave answered (time-anchored)
    # else: continue к LLM chat
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Optional


# ── Age formatting (shared by the time-keyed cards below) ──────────────────


def _format_age(age_seconds: float) -> str:
    """Seconds → human-readable RU age."""
    age = max(0.0, float(age_seconds))
    if age < 60:
        return f"{int(age)}с назад"
    if age < 3600:
        return f"~{int(age // 60)} мин назад"
    if age < 86400:
        return f"~{int(age // 3600)} ч назад"
    return f"~{int(age // 86400)} дн назад"


def try_handle(runtime, message: str) -> Optional[str]:
    """Main entry. Returns a chat response string if wave-handled, else None.

    The time-anchored path clears `runtime._last_wave_proxy_snap_refs` to empty
    (it surfaces graph nodes via the timewave source, not LTP/LTD-tracked
    phase_memory snaps). Chronological «вчера» recall is NOT handled here —
    that is a CALENDAR question, owned by the gateway process channel
    (parse_time_filter + wall_ts over the action_log, LLM verbalizes).
    """
    # Time-anchored — habitual same-time-of-day pattern («обычно по утрам»)
    anchored = try_time_anchored(runtime, message)
    if anchored is not None:
        runtime._last_wave_proxy_snap_refs = []
        return anchored
    return None


# ── Time-anchored recall (Role 4) — «обычно по утрам / в это время» ──────


# V1 proxy.py:209-223. Patterns deliberately tight — match «утром» only
# when paired с «обычно / по / каждое», so casual «утром пил кофе»
# (chronological «сегодня утром» implied) doesn't trigger time-anchored.
_TIME_ANCHOR_PATTERNS = (
    r"\bобычно\s+(в\s+это\s+время|по\s+утрам|по\s+вечерам|по\s+ночам)\b",
    r"\bв\s+это\s+время\s+дня\b",
    r"\bв\s+это\s+время\b",
    r"\bчто\s+обычно\b",
    r"\bпо\s+утрам\b",
    r"\bпо\s+вечерам\b",
    r"\bпо\s+ночам\b",
    r"\bкаждое\s+утро\b",
    r"\bкаждый\s+(вечер|день)\b",
    r"\bкажду[юь]\s+ночь\b",
    # EN
    r"\busually\s+(at\s+this\s+time|in\s+the\s+morning|in\s+the\s+evening)\b",
    r"\bevery\s+(morning|evening|night)\b",
)


def is_time_anchored_query(message: str) -> bool:
    """Deterministic intent — regex match for «обычно по утрам»-style."""
    if not message:
        return False
    msg = message.strip().lower()
    return any(
        re.search(p, msg, flags=re.IGNORECASE) for p in _TIME_ANCHOR_PATTERNS
    )


def try_time_anchored(runtime, message: str) -> Optional[str]:
    """If query matches a time-anchored pattern, surface nodes at similar
    circadian phase. Returns formatted card or None.

    Uses `Runtime.resonant_at_time(week_offset_seconds=None)` — the now
    branch — which weights phase_proximity across 3 timewaves; same-time-
    of-day nodes from past sessions surface naturally.
    """
    if not is_time_anchored_query(message):
        return None
    try:
        results = runtime.resonant_at_time(
            week_offset_seconds=None, top_k=5,
        )
    except Exception:
        return None
    return _format_time_card(results, header="Похожие моменты суток:")




def _format_time_card(results: list[dict], header: str) -> Optional[str]:
    """Format timewave-source results as chat-friendly response card."""
    if not results:
        return None
    lines = [header]
    for r in results[:3]:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        sim_pct = int(round(float(r.get("similarity", 0.0)) * 100))
        age_suffix = _format_age_suffix(r.get("ts"))
        lines.append(f"🕰️ {text} — {sim_pct}% по фазе времени{age_suffix}")
    return "\n".join(lines) if len(lines) > 1 else None


def _format_age_suffix(iso_ts: Optional[str]) -> str:
    """Iso ts → « (~N дн назад)». Empty if unparseable / not provided."""
    if not iso_ts:
        return ""
    try:
        ts = _dt.datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return ""
    if ts.tzinfo is None:
        now = _dt.datetime.now()
    else:
        now = _dt.datetime.now(_dt.timezone.utc)
    age = max(0.0, (now - ts).total_seconds())
    return f" ({_format_age(age)})"
