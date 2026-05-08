"""state_prefix.py — Group A1 wave-mediated interaction (LLM prompt prefix).

Collect substrate state markers и format их в short prompt prefix string
для injection в LLM system prompts. Closes companion paradigm на passthrough
path: wave proxy handles select message classes (memory recall / time-anchor
/ chrono recall), LLM picks up the rest BUT с substrate context injected —
не blind anymore.

## What goes в prefix

- **named_state** — flow / overload / focus / explore / ... (РГК projection)
- **time-of-day** — humanized circadian phase (утро/день/вечер/ночь)
- **coherence** — R level (физический показатель «насколько в синхроне»)
- **capacity zone** — recovery / normal / heavy (substrate energy level)
- **recent recall** — последняя auto-spontaneous emission (если <60s)
- **today's consolidation** — `last_consolidation_summary.replays` (если today)

Skip lines где данные missing — graceful degradation. Empty prefix если
wave engine не active.

## Design

Одноразовый build на каждый LLM call (cost negligible). Не cached потому
что substrate state changes continuously. Prefix language-aware (RU/EN).

## Format example (RU)

    [контекст]
    Состояние: flow (утро ~9ч).
    Wave coherence 0.42, capacity normal.
    Недавно всплыло: «рабочий ритм».

LLM gets это в начале system prompt. Tone shifts based on state markers
(LLM responds shorter when overload, etc.) — без explicit instruction.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Optional

logger = logging.getLogger(__name__)


def _humanize_circadian(phase: float, lang: str = "ru") -> str:
    """Phase [0, 2π] → time-of-day label."""
    hour = (phase / (2 * math.pi)) * 24.0
    h = int(hour) % 24
    if lang == "ru":
        if 5 <= h < 12: return f"утро ~{h}ч"
        if 12 <= h < 17: return f"день ~{h}ч"
        if 17 <= h < 22: return f"вечер ~{h}ч"
        return f"ночь ~{h}ч"
    if 5 <= h < 12: return f"morning ~{h}h"
    if 12 <= h < 17: return f"day ~{h}h"
    if 17 <= h < 22: return f"evening ~{h}h"
    return f"night ~{h}h"


def wave_state_prefix(lang: str = "ru") -> str:
    """Collect substrate state markers + format as multi-line prefix string.

    Returns empty string если wave engine не active OR insufficient state.
    Каллер должен gracefully handle empty prefix (skip injection, normal flow).
    """
    try:
        from .bridge import WaveBridge
        bridge = WaveBridge.get()
        if bridge._session is None:
            return ""
        s = bridge._session
    except Exception as e:
        logger.debug(f"[wave_state_prefix] bridge unavailable: {e}")
        return ""

    lines: list[str] = []

    # Line 1: named_state blend (A2 mode blending) + time-of-day
    # Continuous named_state proximities (softmax weights над 8 anchors) —
    # blend top-N regions взвешенно вместо binary one-of-14 mode pick.
    # Если 70% flow + 20% overload + 10% rest — взвешенный template, не
    # binary pick. Closes wave-overlay Group A2.
    state_blend_str: Optional[str] = None
    primary_advice: Optional[str] = None
    try:
        from ..substrate.rgk import get_global_rgk
        rgk = get_global_rgk()
        named = rgk.project("named_state")
        proximities = named.get("proximities") or {}
        if proximities:
            # Top-N regions by weight (filter out trivial < 8% — noise)
            sorted_regs = sorted(proximities.items(), key=lambda kv: -kv[1])
            top = [(k, w) for k, w in sorted_regs if w >= 0.08][:3]
            if top:
                # Build labels от list_named_states (RU labels канонические)
                from ..substrate.user_state_map import list_named_states
                states = {s_["key"]: s_ for s_ in list_named_states()}
                if lang == "ru":
                    parts = [f"{int(round(w*100))}% {states.get(k, {}).get('label', k)}"
                              for k, w in top]
                    state_blend_str = " + ".join(parts)
                else:
                    parts = [f"{int(round(w*100))}% {k}" for k, w in top]
                    state_blend_str = " + ".join(parts)
                # Primary region's advice — short tone hint (capped)
                primary_advice = states.get(top[0][0], {}).get("advice")
                if primary_advice:
                    primary_advice = primary_advice[:100]
    except Exception as e:
        logger.debug(f"[wave_state_prefix] proximities projection failed: {e}")

    try:
        circadian = float(s.time_waves.phases()[0])
        tod_label = _humanize_circadian(circadian, lang)
    except Exception:
        tod_label = None

    if state_blend_str and tod_label:
        if lang == "ru":
            lines.append(f"Состояние: {state_blend_str} ({tod_label}).")
        else:
            lines.append(f"State: {state_blend_str} ({tod_label}).")
    elif state_blend_str:
        lines.append(f"{'Состояние' if lang=='ru' else 'State'}: {state_blend_str}.")
    elif tod_label:
        lines.append(f"{'Время' if lang=='ru' else 'Time'}: {tod_label}.")

    # Line 2: wave coherence + capacity zone (physical substrate)
    try:
        coh = float(s.resonator.coherence())
    except Exception:
        coh = None
    capacity_zone = None
    try:
        cap = rgk.project("capacity")
        capacity_zone = cap.get("zone")
    except Exception:
        pass
    if coh is not None and capacity_zone:
        if lang == "ru":
            lines.append(f"Wave coherence {coh:.2f}, capacity {capacity_zone}.")
        else:
            lines.append(f"Wave coherence {coh:.2f}, capacity {capacity_zone}.")
    elif coh is not None:
        if lang == "ru":
            lines.append(f"Wave coherence {coh:.2f}.")
        else:
            lines.append(f"Wave coherence {coh:.2f}.")

    # Line 3: recent recall (auto-spontaneous emission в last 60 ticks)
    try:
        # Recent recall — peek most recent 'recall' event
        recent_recall = None
        for e in reversed(s.events[-30:]):
            if e.kind == "recall":
                age = s.tick - e.tick
                if age <= 60:  # ~last minute
                    recent_recall = e.note
                break  # first recall (most recent) only
        if recent_recall:
            if lang == "ru":
                lines.append(f"Недавно всплыло (wave): {recent_recall}.")
            else:
                lines.append(f"Recently surfaced (wave): {recent_recall}.")
    except Exception:
        pass

    # Line 4: today's consolidation (если ran in last 24h)
    try:
        last_ts = bridge._last_consolidation_ts
        summary = bridge._last_consolidation_summary
        if last_ts and summary and (time.time() - last_ts) < 86400:
            replays = summary.get("replays", 0)
            if replays > 0:
                if lang == "ru":
                    lines.append(f"Сегодня ночью wave консолидировал {replays} паттернов.")
                else:
                    lines.append(f"Wave consolidated {replays} patterns last night.")
    except Exception:
        pass

    # Optional tone hint от primary state's advice (A2 — top region's advice
    # surfaces чтобы LLM tone'ил accordingly без explicit instruction).
    if primary_advice:
        if lang == "ru":
            lines.append(f"Тон: {primary_advice}")
        else:
            lines.append(f"Tone: {primary_advice}")

    if not lines:
        return ""

    header = "[контекст состояния]" if lang == "ru" else "[state context]"
    return header + "\n" + "\n".join(lines) + "\n"


# ── A3 simple — response length budget ─────────────────────────────────

def target_response_length(rgk=None) -> int:
    """Compute target max response length из substrate state.

    A3-simple (length budget): wave determines «сколько LLM should say»
    based на user's current capacity. Overload state → terse; flow → fuller.
    Closes Group A3 simplest variant.

    Returns: max char count для LLM response. Used by `_handler_fastpath_chat`
    post-LLM truncation (graceful at sentence boundary if exceeded).
    """
    if rgk is None:
        try:
            from ..substrate.rgk import get_global_rgk
            rgk = get_global_rgk()
        except Exception:
            return 200  # fallback default

    try:
        cap = rgk.project("capacity")
        zone = (cap.get("zone") or "").lower()
        named = rgk.project("named_state")
        ns_key = (named.get("key") or "").lower()
    except Exception:
        return 200

    # Mapping: substrate state → response budget
    # Overload / heavy → terse (capacity protection)
    if zone in ("heavy", "red") or ns_key in ("overload", "burnout"):
        return 80
    # Apathy / низкое arousal → short, не overwhelm
    if ns_key in ("apathy",):
        return 120
    # Flow / explore / insight → fuller depth allowed
    if ns_key in ("flow", "explore", "insight"):
        return 400
    # Stable / focus — middle ground
    return 200


def truncate_at_sentence_boundary(text: str, max_chars: int) -> str:
    """Graceful truncation — cut at last sentence boundary before max_chars.

    Falls back к max_chars char hard cut + «…» если нет sentence boundary
    в budget. Preserves коротких responses unchanged.
    """
    if not text or len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    # Find last sentence terminator
    for terminator in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
        idx = truncated.rfind(terminator)
        if idx > max_chars * 0.5:  # don't truncate < половины budget
            return truncated[: idx + len(terminator)].rstrip()
    # No good boundary — hard cut с ellipsis
    return truncated.rstrip() + "…"
