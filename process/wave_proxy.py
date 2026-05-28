"""Wave proxy — first-responder для memory-query intents.

Wave architecture не replacement, а **proxy** между user и LLM. Берёт на
себя семантические классы где её substrate натурально fit:

  - **Semantic recall** (Role 1) — «помнишь когда…», «вспомни», «было ли…»
    → PhaseMemory matches current substrate state.
  - **Time-anchored** (Role 4) — «обычно по утрам», «в это время дня»
    → resonant_at_time(now) surfaces nodes created at similar circadian
    phase in past sessions.
  - **Chronological** (Role 5) — «вчера», «N дней/часов назад», «на
    прошлой неделе» → resonant_at_time(target_offset) surfaces nodes
    from the target moment's circadian/weekly signature.

All three skip the LLM round-trip — substrate-native answers.

Pattern в chat handler:

    handled = WaveProxy.try_handle(rt, message)
    if handled is not None:
        return handled  # wave answered
    # else: continue к LLM chat

См. v1/src/wave_engine/proxy.py (lines 1-200 = Role 1; 196-605 = Roles
4 & 5) — same intent-gate + retrieval flow, ported к V2 runtime API
backed by `b4bcb8d` timewave-source.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Optional

import numpy as np


# ── Intent detection ─────────────────────────────────────────────────────


_MEMORY_QUERY_PATTERNS = (
    r"\bпомнишь\b",
    r"\bне\s+помнишь\b",
    r"\bвспомни\b",
    r"\bвспомните\b",
    r"\bбыло\s+ли\b",
    r"\bбыло\s+такое\b",
    r"\bприпомни\b",
    r"\bкогда\s+я\s+.*\?",       # «когда я делал X?»
    r"\bпохоже\s+на\s+",          # «похоже на …»
    # English fallback
    r"\bremember\s+when\b",
    r"\bdo\s+you\s+remember\b",
    r"\bwas\s+there\s+a\s+time\b",
)


def is_memory_query(message: str) -> bool:
    """Deterministic intent detection — regex match. Не LLM call."""
    msg = (message or "").strip().lower()
    if not msg:
        return False
    return any(re.search(p, msg, flags=re.IGNORECASE) for p in _MEMORY_QUERY_PATTERNS)


# ── Recall handler ──────────────────────────────────────────────────────


# V1 conventions (proxy.py:86-89)
RECALL_TOP_K = 5
RECALL_MIN_MEMORY = 5     # sub-this — substrate too sparse, passthrough
RECALL_MIN_AGE_SECONDS = 5.0   # skip «just now» entries — recall есть memory, не echo
RECALL_MIN_WORD_LEN = 3   # skip filler/single chars
RECALL_MAX_SURFACES = 3   # top-3 в reply card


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


def try_recall(runtime) -> Optional[list[dict]]:
    """Run recall на current phase config. Returns substantive matches list
    (sim, age, text, source, _snap) или None если memory too sparse.

    Each dict carries `_snap` — direct PhaseSnapshot reference for downstream
    dialog-RPE LTP/LTD tracking (F3 closure, Igor 2026-05-28). Display
    formatters ignore underscore-prefixed keys.

    Filters:
      - min_age_seconds — skip только-что записанные snapshots
      - text exists в context — only word/sentence-bound entries
      - text len ≥ RECALL_MIN_WORD_LEN — drop filler
    """
    memory = runtime.substrate.phase_memory
    if len(memory) < RECALL_MIN_MEMORY:
        return None

    body = runtime.loop.state.body
    tw_phases = runtime.substrate.timewaves.phases()
    combined = np.concatenate([body, tw_phases])
    now = runtime.loop.ts

    # V1 circular_similarity-based retrieve, с age + text filters
    results = memory.retrieve(
        combined, top_k=RECALL_TOP_K * 3,  # over-fetch к compensate filter
        min_similarity=0.0,
        min_age_seconds=RECALL_MIN_AGE_SECONDS, now=now,
    )

    substantive: list[dict] = []
    for _idx, sim, snap in results:
        text = (snap.context or {}).get("text") if snap.context else None
        if not text or len(str(text).strip()) < RECALL_MIN_WORD_LEN:
            continue
        source = str((snap.context or {}).get("source", ""))
        substantive.append({
            "similarity": float(sim),
            "age_seconds": float(max(0.0, now - snap.ts)),
            "text": str(text)[:300],
            "source": source,
            "kind": str((snap.context or {}).get("kind", "")),
            "_snap": snap,
        })
        if len(substantive) >= RECALL_MAX_SURFACES:
            break

    return substantive if substantive else None


def _format_card(matches: list[dict]) -> str:
    """Format recall matches as chat-friendly response card."""
    lines = ["Из памяти:"]
    for m in matches:
        sim_pct = int(round(m["similarity"] * 100))
        age = _format_age(m["age_seconds"])
        prefix = ""
        if m["kind"] == "word":
            prefix = "🔹 «"
            suffix = "»"
        else:
            prefix = "📌 "
            suffix = ""
        src = f" [{m['source']}]" if m["source"] else ""
        lines.append(f"{prefix}{m['text']}{suffix}{src} — {sim_pct}% совпадение, {age}")
    return "\n".join(lines)


def try_handle(runtime, message: str) -> Optional[str]:
    """Main entry. Returns chat response string если wave-handled, иначе None.

    Stashes the snaps it actually used to `runtime._last_wave_proxy_snap_refs`
    when the semantic-recall path fires — so caller's dialog-RPE tracking
    targets the right LTP/LTD snaps, не whatever earlier side-effect left
    in `_last_chain_snap_refs` (F3 audit close, Igor 2026-05-28). Other
    paths (chronological / time-anchored) clear the stash к empty.

    Pipeline (priority order — most specific first):
      1. Chronological («вчера / N дней назад») → resonant_at_time(target)
      2. Time-anchored («обычно по утрам / в это время») → resonant_at_time(now)
      3. Semantic recall («помнишь / вспомни») → PhaseMemory match
      4. Otherwise None — chat pipeline continues к LLM.
    """
    # 1. Chronological — explicit past moment («вчера», «N дней назад»)
    chrono = try_chronological(runtime, message)
    if chrono is not None:
        runtime._last_wave_proxy_snap_refs = []
        return chrono

    # 2. Time-anchored — same-time-of-day pattern («обычно по утрам»)
    anchored = try_time_anchored(runtime, message)
    if anchored is not None:
        runtime._last_wave_proxy_snap_refs = []
        return anchored

    # 3. Semantic recall — current phase pattern («помнишь когда…»)
    if not is_memory_query(message):
        return None
    matches = try_recall(runtime)
    if not matches:
        return None
    runtime._last_wave_proxy_snap_refs = [
        m["_snap"] for m in matches if m.get("_snap") is not None
    ]
    return _format_card(matches)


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


# ── Chronological recall (Role 5) — «вчера / N дней назад» ───────────────


# (regex, fixed offset in seconds, label). `None` offset signals «parse
# group(1) as integer and multiply by the unit-specific scale».
_CHRONOLOGICAL_PATTERNS: tuple[tuple[str, Optional[float], str, float], ...] = (
    # (pattern, fixed_offset_s, label, parse_scale_s)
    (r"\bпозавчера\b", -2 * 86400.0, "позавчера", 0.0),
    (r"\bвчера\b", -1 * 86400.0, "вчера", 0.0),
    (r"\bна\s+прошлой\s+неделе\b", -7 * 86400.0, "на прошлой неделе", 0.0),
    (r"\b(\d+)\s+дн[еияй]+\s+назад\b", None, "N дней назад", 86400.0),
    (r"\b(\d+)\s+час[ао]?в?\s+назад\b", None, "N часов назад", 3600.0),
    (r"\byesterday\b", -1 * 86400.0, "yesterday", 0.0),
    (r"\blast\s+week\b", -7 * 86400.0, "last week", 0.0),
    (r"\b(\d+)\s+days?\s+ago\b", None, "N days ago", 86400.0),
    (r"\b(\d+)\s+hours?\s+ago\b", None, "N hours ago", 3600.0),
)


def parse_chronological_offset(message: str) -> tuple[Optional[float], Optional[str]]:
    """Parse «вчера», «N дней/часов назад», «на прошлой неделе» → (offset_s,
    label). Returns (None, None) if no chronological pattern matches.

    Offset is **negative seconds** from now (past moment). Label is the
    matched phrase for UI («вчера» / «3 дня назад» / …).
    """
    if not message:
        return None, None
    msg = message.strip().lower()
    for pattern, fixed_offset, label, scale in _CHRONOLOGICAL_PATTERNS:
        m = re.search(pattern, msg, flags=re.IGNORECASE)
        if not m:
            continue
        if fixed_offset is not None:
            return fixed_offset, label
        try:
            n = int(m.group(1))
        except (ValueError, IndexError):
            continue
        if n <= 0:
            continue
        return -float(n) * scale, label.replace("N", str(n))
    return None, None


def try_chronological(runtime, message: str) -> Optional[str]:
    """If query references a specific past moment, surface nodes from
    that moment's timewave signature. Returns formatted card or None.

    The week-offset wraps modulo a week — «3 дня назад» from Wednesday
    lands on Sunday; the timewave-source matches nodes created on a
    Sunday at the same time-of-day, NOT exactly 72 hours back. That is
    correct: the substrate's «memory address» is the cyclic moment.
    """
    offset_s, label = parse_chronological_offset(message)
    if offset_s is None or label is None:
        return None
    try:
        from core.timewaves import week_seconds_from_iso
        now_dt = _dt.datetime.now()
        target_dt = now_dt + _dt.timedelta(seconds=offset_s)
        target_secs = week_seconds_from_iso(target_dt.isoformat())
        if target_secs is None:
            return None
        results = runtime.resonant_at_time(
            week_offset_seconds=target_secs, top_k=5,
        )
    except Exception:
        return None
    return _format_time_card(results, header=f"Из «{label}»:")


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
