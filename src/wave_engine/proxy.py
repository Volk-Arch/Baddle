"""Wave proxy — first-responder layer для select message classes.

Wave architecture не replacement, а **proxy** между user и main pipeline
(LLM/tool_picker/etc). Берёт на себя семантические классы где её substrate
натурально fit (memory recall, time-anchored patterns, chronological recall);
остальное — passes через к chat-commands → tool_picker → LLM.

Pattern в `/assist` endpoint:

    wave_handled = WaveBridge.get().try_handle(message, lang)
    if wave_handled is not None:
        return jsonify(wave_handled)  # skip rest of pipeline
    # else: continue chat-commands → tool_picker → LLM

## Roles wave currently owns

- **Role 1 — Memory recall queries** — «помнишь когда...», «было ли», «вспомни»
  → PhaseMemory.recall surfaces past entries с context, no LLM call.
- **Role 4 — Time-anchored patterns** — «обычно в это время», «по утрам»,
  «каждый вечер» → filter memory by circadian phase proximity, surface
  pattern across past days.
- **Role 5 — Chronological recall** — «как я был вчера», «3 дня назад»,
  «на прошлой неделе» → wave reconstructs time-attractor для target moment
  через `Session.reconstruct_phases_for_time` (`[35]` резонатор настраивается),
  затем wall-clock filter discriminates конкретный day. Combine wave-native
  resonance со chronological discrimination.

## Design principles

1. **Graceful passthrough** — если wave не уверена что responds well,
   возвращает None. LLM/pipeline handle. Wave never breaks pipeline.
2. **Deterministic detection** — keyword/regex для intent gate, не LLM call
   (otherwise wave proxy спавнит ещё один LLM round-trip).
3. **Substantive filter** — recall returns past entries только когда
   memory accumulated meaningful content. Empty/sparse memory → passthrough.
4. **No magic thresholds** — z-score outlier conventions из generator
   (already proven), не hand-tuned constants.
"""
from __future__ import annotations

import logging
import math
import re
import time
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .bridge import WaveBridge

log = logging.getLogger(__name__)


# ── Memory query intent detection ────────────────────────────────────────

_MEMORY_QUERY_PATTERNS = (
    r"\bпомнишь\b",
    r"\bне\s+помнишь\b",
    r"\bвспомни\b",
    r"\bбыло\s+ли\b",
    r"\bбыло\s+такое\b",
    r"\bприпомни\b",
    r"\bпохож[еа].*\?$",      # «похоже это на…?» — match с question mark
    r"\bкогда\s+я\s+.*\?$",   # «когда я делал X?»
    r"\bпохоже\s+на\s+",       # «похоже на …»
    # English (defer per TD #1, but cheap to include):
    r"\bremember\s+when\b",
    r"\bdo\s+you\s+remember\b",
    r"\bwas\s+there\s+a\s+time\b",
)


def _is_memory_query(message: str) -> bool:
    """Deterministic intent detection — keyword/regex match.

    Не LLM call (proxy goal — short-circuit before LLM round-trip).
    """
    msg = message.strip().lower()
    if not msg:
        return False
    return any(re.search(p, msg, flags=re.IGNORECASE) for p in _MEMORY_QUERY_PATTERNS)


# ── Memory recall handler ────────────────────────────────────────────────

# Конвенции из generator.py — z-score 2σ outlier (universal stats convention).
RECALL_TOP_K = 5
RECALL_MIN_MEMORY = 10  # below this — wave не имеет оснований surface anything
RECALL_RECENCY_TICK_THRESHOLD = 60  # skip entries < 60 ticks ago (~1 min)
RECALL_MIN_WORD_LEN = 3  # skip filler/single chars


def _format_age(age_ticks: int) -> str:
    """Tick count → human-readable age (assuming ~1 tick/sec sustained)."""
    if age_ticks < 60:
        return f"{age_ticks}s назад"
    if age_ticks < 3600:
        return f"~{age_ticks // 60} мин назад"
    if age_ticks < 86400:
        return f"~{age_ticks // 3600} ч назад"
    return f"~{age_ticks // 86400} дн назад"


def _handle_memory_query(bridge: "WaveBridge", message: str,
                          lang: str) -> Optional[dict]:
    """Recall top-K substantive past entries via phase coherence similarity.

    Returns None если memory too sparse OR no substantive matches —
    passthrough к LLM который может handle conversational «помнишь...»
    через text generation.
    """
    sess = bridge.session  # triggers lazy init if needed
    if len(sess.memory) < RECALL_MIN_MEMORY:
        log.debug("[wave_proxy] memory too sparse (%d < %d), passthrough",
                   len(sess.memory), RECALL_MIN_MEMORY)
        return None

    matches = sess.memory.recall(sess.resonator.phases, top_k=RECALL_TOP_K)
    if not matches:
        return None

    # Filter substantive entries
    substantive = []
    for sim, entry in matches:
        # Skip too-recent (could be just-said, не «memory»)
        age_ticks = sess.tick - entry.tick
        if age_ticks < RECALL_RECENCY_TICK_THRESHOLD:
            continue
        # Skip filler words
        word = (entry.word or "").strip()
        if len(word) < RECALL_MIN_WORD_LEN:
            continue
        meta = entry.metadata or {}
        source = meta.get('source')
        # Prefer user/assistant text + meaningful event kinds
        if source in ('user', 'assistant') or entry.kind in (
                'event', 'feedback', 'thinking_action', 'consolidation'):
            substantive.append((sim, entry))

    if not substantive:
        log.debug("[wave_proxy] no substantive matches, passthrough")
        return None

    # Top 3 для UI density
    top = substantive[:3]

    # Format card sections
    sections = []
    for sim, entry in top:
        age_ticks = sess.tick - entry.tick
        meta = entry.metadata or {}
        source = meta.get('source', entry.kind)
        emoji = {
            'user':            '🗣️',
            'assistant':       '🤖',
            'feedback':        '👍',
            'thinking_action': '🧠',
            'consolidation':   '💤',
            'event':           '📌',
        }.get(source, '🔹')
        title = f"«{entry.word}»" if source in ('user', 'assistant') else entry.word
        subtitle_bits = [_format_age(age_ticks)]
        subtitle_bits.append(f"R={entry.coherence:.2f}")
        subtitle_bits.append(f"sim {sim:.2f}")
        if source not in ('user', 'assistant'):
            subtitle_bits.append(source)
        sections.append({
            "emoji": emoji,
            "title": title,
            "subtitle": " · ".join(subtitle_bits),
            "kind": "highlight",
        })

    intro = ("🌊 Память отзывается:" if lang == "ru"
             else "🌊 Memory resonates:")

    return {
        "text":      intro,
        "intro":     intro,
        "mode":      "wave_recall",
        "mode_name": "Память",
        "cards": [{
            "type":     "wave_memory_recall",
            "sections": sections,
        }],
        "graph_updated": False,
        "chat_command":  "wave_memory_recall",
        # Provenance — debug visibility
        "wave_recall": {
            "top_similarity": float(top[0][0]) if top else 0.0,
            "n_substantive":  len(substantive),
            "memory_size":    len(sess.memory),
        },
    }


# ── Time-anchored pattern surfacing (Role 4) ────────────────────────────
#
# TimeWaves substrate (`circadian` 24h, `ultradian` 90min, `infradian` 7d)
# с `sync_to_now=True` wires phases к wall-clock через `dt.datetime.now()`.
# Memory entries store `time_phases` snapshot в metadata (см. Session.
# process_text + Bridge.observe_event). Это дает wave натуральную ability
# surface «обычно в это время дня» patterns без hand-coded morning_briefing.
#
# Filter window CIRCADIAN_PHASE_WINDOW = 0.3 rad ≈ 17° ≈ ~1.1 hour матч
# вокруг current circadian phase. Достаточно tight чтобы «утром» не
# accidentally захватывало вечер, но достаточно wide чтобы early-morning
# vs mid-morning entries shared.

_TIME_ANCHOR_PATTERNS = (
    r"\bобычно\s+(в\s+это\s+время|по\s+утрам|по\s+вечерам|по\s+ночам)",
    r"\bв\s+это\s+время\s+дня\b",
    r"\bв\s+это\s+время\s+(утром|вечером|днём|ночью)?",
    r"\bчто\s+обычно\b",
    r"\bпо\s+утрам\b",
    r"\bпо\s+вечерам\b",
    r"\bпо\s+ночам\b",
    r"\bкаждое\s+утро\b",
    r"\bкаждый\s+(вечер|день)\b",
    r"\bкажду[юь]\s+ночь\b",
    # English (cheap addition):
    r"\busually\s+(at\s+this\s+time|in\s+the\s+morning|in\s+the\s+evening)\b",
    r"\bevery\s+(morning|evening|night)\b",
)

CIRCADIAN_PHASE_WINDOW = 0.3      # rad — ~17° ~ 1.1 hour для 24h period
TIME_ANCHOR_MIN_MEMORY = 20        # больше чем recall чтобы patterns смогли cluster


def _is_time_anchored_query(message: str) -> bool:
    msg = message.strip().lower()
    if not msg:
        return False
    return any(re.search(p, msg, flags=re.IGNORECASE)
                for p in _TIME_ANCHOR_PATTERNS)


def _circular_distance(a: float, b: float) -> float:
    """Smallest angular distance between phases на ring [0, 2π]."""
    d = abs(float(a) - float(b)) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


def _humanize_circadian(phase: float) -> str:
    """0 rad → midnight, π/2 → 6am, π → noon, 3π/2 → 6pm. Coarse hour mark."""
    hour = (phase / (2 * math.pi)) * 24.0
    hour_int = int(hour) % 24
    if 5 <= hour_int < 12:
        return f"утром (~{hour_int}ч)"
    if 12 <= hour_int < 17:
        return f"днём (~{hour_int}ч)"
    if 17 <= hour_int < 22:
        return f"вечером (~{hour_int}ч)"
    return f"ночью (~{hour_int}ч)"


def _handle_time_anchored_query(bridge: "WaveBridge", message: str,
                                  lang: str) -> Optional[dict]:
    """Surface memory entries что произошли в same circadian phase в past."""
    sess = bridge.session
    if len(sess.memory) < TIME_ANCHOR_MIN_MEMORY:
        log.debug("[wave_proxy] time_anchor: memory too sparse (%d < %d)",
                   len(sess.memory), TIME_ANCHOR_MIN_MEMORY)
        return None

    current_tw = sess.time_waves.phases()
    current_circadian = float(current_tw[0])

    # Filter memory by circadian phase proximity + substantive
    candidates = []
    for entry in sess.memory.entries:
        meta = entry.metadata or {}
        tp = meta.get('time_phases')
        if not tp or len(tp) < 1:
            continue  # entry без time anchor — skip (saved before this code landed)
        entry_circadian = float(tp[0])
        dist = _circular_distance(current_circadian, entry_circadian)
        if dist > CIRCADIAN_PHASE_WINDOW:
            continue
        word = (entry.word or '').strip()
        if len(word) < RECALL_MIN_WORD_LEN:
            continue
        source = meta.get('source')
        if (source not in ('user', 'assistant')
                and entry.kind not in (
                    'event', 'feedback', 'thinking_action', 'consolidation')):
            continue
        # Skip too-recent — same-day entries don't qualify as «обычно»
        age_ticks = sess.tick - entry.tick
        if age_ticks < RECALL_RECENCY_TICK_THRESHOLD:
            continue
        candidates.append((entry, dist))

    if not candidates:
        log.debug("[wave_proxy] time_anchor: no past entries в circadian window")
        return None

    # Rank by phase similarity (resonance match) within time-filtered set
    scored = [
        (sess.memory.circular_similarity(sess.resonator.phases,
                                           e.phases_snapshot), e, d)
        for e, d in candidates
    ]
    scored.sort(key=lambda x: -x[0])
    top = scored[:3]

    # Format
    sections = []
    for sim, entry, time_dist in top:
        meta = entry.metadata or {}
        source = meta.get('source', entry.kind)
        emoji = {
            'user':            '🗣️',
            'assistant':       '🤖',
            'feedback':        '👍',
            'thinking_action': '🧠',
            'consolidation':   '💤',
            'event':           '📌',
        }.get(source, '🔹')
        title = (f"«{entry.word}»" if source in ('user', 'assistant')
                  else entry.word)
        # Time distance в минутах (circadian window ~1.1h max)
        time_min = (time_dist / (2 * math.pi)) * 24 * 60
        subtitle_bits = [
            _format_age(sess.tick - entry.tick),
            f"±{int(time_min)}мин от текущего часа",
            f"sim {sim:.2f}",
        ]
        sections.append({
            "emoji": emoji,
            "title": title,
            "subtitle": " · ".join(subtitle_bits),
            "kind": "highlight",
        })

    intro_when = _humanize_circadian(current_circadian)
    intro = (f"🕐 Обычно {intro_when}:" if lang == 'ru'
              else f"🕐 Usually around this time ({intro_when}):")

    return {
        "text":      intro,
        "intro":     intro,
        "mode":      "wave_time_anchor",
        "mode_name": "Ритм",
        "cards": [{
            "type":     "wave_time_anchored",
            "sections": sections,
        }],
        "graph_updated": False,
        "chat_command":  "wave_time_anchor",
        "wave_time_anchor": {
            "current_circadian":  current_circadian,
            "matches_in_window":  len(candidates),
            "memory_size":        len(sess.memory),
            "time_of_day_label":  intro_when,
        },
    }


# ── Chronological recall (Role 5) ───────────────────────────────────────
#
# Combines wave reconstruction (Игорь intuition: drive resonator с target
# time waves → settled phases capture past moment's attractor) c wall-clock
# filter discriminating конкретный day.
#
# Без wall-clock filter, pure wave reconstruction surfaces ВСЕ entries в
# same time-attractor across all past days — same что Role 4 делает
# (broader pattern). Wall-clock filter narrows к specific day.

# Patterns: relative-day modifiers. Capture group возвращает int (days_back)
# OR None (для built-in modifiers like «вчера»).
# Format: (regex, days_back_or_None, window_seconds)
_RELATIVE_DAY_PATTERNS = (
    # (pattern, fixed_days_back, window_sec)
    (r"\bвчера\b",                     1,  1800),   # ±30 min
    (r"\bпозавчера\b",                 2,  1800),
    (r"\bтри\s+дня\s+назад\b",         3,  1800),
    (r"\b(\d+)\s+дн[яеи]\s+назад\b",   None, 1800),  # captured digit
    (r"\b(\d+)\s+дне[йя]\s+назад\b",   None, 1800),
    (r"\bна\s+прошлой\s+неделе\b",     7,  7200),   # ±2 hours
    (r"\bнеделю\s+назад\b",            7,  7200),
    (r"\bмесяц\s+назад\b",             30, 14400),  # ±4 hours
    (r"\bтри\s+недели\s+назад\b",      21, 7200),
    (r"\bдве\s+недели\s+назад\b",      14, 7200),
    # English
    (r"\byesterday\b",                  1,  1800),
    (r"\b(\d+)\s+days?\s+ago\b",        None, 1800),
    (r"\blast\s+week\b",                7,  7200),
    (r"\b(\d+)\s+weeks?\s+ago\b",       None, 7200),
    (r"\ba\s+month\s+ago\b",            30, 14400),
)

CHRONO_RECALL_MIN_MEMORY = 20  # need accumulated past чтобы discriminate
CHRONO_RECALL_RUN_TICKS = 30    # wave reconstruction drive duration


def _parse_relative_day(message: str) -> Optional[tuple[int, int]]:
    """Detect relative-day modifier. Returns (days_back, window_sec) или None.

    Возвращаемое window_sec adjusts по специфике period:
        - day-precise modifiers (вчера, N дней назад) → 1800s (±30 min)
        - week-precise (на прошлой неделе) → 7200s (±2 hours)
        - month-precise → 14400s (±4 hours)
    Wider windows для дальних дат accommodate clock drift + relative
    looser semantics («месяц назад» — никто не имеет в виду тот же час).
    """
    msg = message.strip().lower()
    if not msg:
        return None
    for pattern, fixed_days, window in _RELATIVE_DAY_PATTERNS:
        m = re.search(pattern, msg, flags=re.IGNORECASE)
        if not m:
            continue
        if fixed_days is not None:
            return (fixed_days, window)
        # Captured digit
        try:
            days = int(m.group(1))
        except (IndexError, ValueError):
            continue
        # Convert weeks → days если pattern был «N недель назад»
        if "недел" in pattern or "week" in pattern:
            days = days * 7
        if 0 < days <= 365:  # sanity bound
            return (days, window)
    return None


def _is_chrono_recall_query(message: str) -> bool:
    """Quick gate — есть ли relative-day modifier в message."""
    return _parse_relative_day(message) is not None


def _handle_chrono_recall_query(bridge: "WaveBridge", message: str,
                                  lang: str) -> Optional[dict]:
    """Wave reconstruction + wall-clock discriminator для specific past day."""
    parsed = _parse_relative_day(message)
    if parsed is None:
        return None
    days_back, window_sec = parsed

    sess = bridge.session
    if len(sess.memory) < CHRONO_RECALL_MIN_MEMORY:
        log.debug("[wave_proxy] chrono recall: memory too sparse (%d < %d)",
                   len(sess.memory), CHRONO_RECALL_MIN_MEMORY)
        return None

    # Compute target wall-clock timestamp
    now_ts = time.time()
    target_ts = now_ts - days_back * 86400

    # Wall-clock filter FIRST — chrono recall — wall-clock primary anchor
    # для «именно вчера», phase resonance — secondary ranking signal внутри
    # filtered subset. Reverse order бы скипал valid wall-clock matches с
    # weak phase similarity (entry's phases не align с reconstructed time-
    # attractor — это нормально, time-attractor представляет typical state
    # at that hour, не specific event).
    in_window: list = []
    for entry in sess.memory.entries:
        meta = entry.metadata or {}
        created_at = meta.get('created_at')
        if created_at is None:
            continue
        if abs(float(created_at) - target_ts) > window_sec:
            continue
        word = (entry.word or '').strip()
        if len(word) < RECALL_MIN_WORD_LEN:
            continue
        source = meta.get('source')
        if (source not in ('user', 'assistant')
                and entry.kind not in (
                    'event', 'feedback', 'thinking_action', 'consolidation')):
            continue
        in_window.append(entry)

    if not in_window:
        log.debug("[wave_proxy] chrono recall: no entries в window ±%ds к %ds назад",
                   window_sec, days_back * 86400)
        return None

    # Wave reconstruction — settled phases для target time-attractor.
    # Used для ranking entries IN window, не для filter.
    try:
        settled = sess.reconstruct_phases_for_time(
            target_ts, run_ticks=CHRONO_RECALL_RUN_TICKS,
        )
    except Exception as e:
        log.warning("[wave_proxy] reconstruct failed: %s", e)
        # Fallback — current resonator state как probe (still wave-driven)
        settled = sess.resonator.phases.copy()

    # Rank in-window entries by phase similarity к time-attractor
    scored = [
        (sess.memory.circular_similarity(settled, e.phases_snapshot), e)
        for e in in_window
    ]
    scored.sort(key=lambda x: -x[0])
    candidates = scored
    top = candidates[:5]

    # Format card
    sections = []
    for sim, entry in top:
        meta = entry.metadata or {}
        source = meta.get('source', entry.kind)
        emoji = {
            'user':            '🗣️',
            'assistant':       '🤖',
            'feedback':        '👍',
            'thinking_action': '🧠',
            'consolidation':   '💤',
            'event':           '📌',
        }.get(source, '🔹')
        title = (f"«{entry.word}»" if source in ('user', 'assistant')
                  else entry.word)
        # Time of that moment — humanize hour
        try:
            import datetime as _dt
            entry_dt = _dt.datetime.fromtimestamp(float(meta['created_at']))
            time_label = entry_dt.strftime("%H:%M")
        except Exception:
            time_label = "?"
        subtitle = f"в {time_label} · R={entry.coherence:.2f} · sim {sim:.2f}"
        if source not in ('user', 'assistant'):
            subtitle += f" · {source}"
        sections.append({
            "emoji": emoji,
            "title": title,
            "subtitle": subtitle,
            "kind": "highlight",
        })

    # Humanize day reference
    day_label = {
        1: "вчера",
        2: "позавчера",
        7: "неделю назад",
        14: "две недели назад",
        21: "три недели назад",
        30: "месяц назад",
    }.get(days_back, f"{days_back} {('день' if days_back == 1 else 'дн.')} назад")
    intro = (f"🕰 Что было {day_label}:" if lang == 'ru'
              else f"🕰 What happened {days_back} day(s) ago:")

    return {
        "text":      intro,
        "intro":     intro,
        "mode":      "wave_chrono_recall",
        "mode_name": "Хронология",
        "cards": [{
            "type":     "wave_chrono_recall",
            "sections": sections,
        }],
        "graph_updated": False,
        "chat_command":  "wave_chrono_recall",
        "wave_chrono_recall": {
            "days_back":         days_back,
            "target_ts":         target_ts,
            "window_sec":        window_sec,
            "candidates_in_window": len(candidates),
            "memory_size":       len(sess.memory),
        },
    }


# ── Public entry — dispatcher ────────────────────────────────────────────

def try_handle(bridge: "WaveBridge", message: str,
                lang: str = "ru") -> Optional[dict]:
    """Wave first-responder. Returns response dict если handled, else None.

    Currently dispatches:
        - Chronological recall → _handle_chrono_recall_query (Role 5)
          «вчера» / «N дней назад» / «месяц назад» — wave reconstruct + filter
        - Time-anchored patterns → _handle_time_anchored_query (Role 4)
          «обычно в это время» / «по утрам»
        - Memory recall → _handle_memory_query (Role 1)
          «помнишь когда» / «вспомни»

    Future roles (per INTEGRATION.md §C+D Phase 3'):
        - Self-state queries («как я?» — overlaps с chat-command, deferred)
        - Emotional check-ins (resonance с past similar emotional moments)

    Always graceful — exceptions logged, returns None для passthrough.

    Order matters: chrono_recall matches narrowest (relative-day modifier);
    time_anchored matches «в это время» without day modifier; memory_recall
    matches general «помнишь / вспомни». First match wins.
    """
    if not message or not message.strip():
        return None
    try:
        if _is_chrono_recall_query(message):
            handled = _handle_chrono_recall_query(bridge, message, lang)
            if handled is not None:
                return handled
        if _is_time_anchored_query(message):
            handled = _handle_time_anchored_query(bridge, message, lang)
            if handled is not None:
                return handled
        if _is_memory_query(message):
            return _handle_memory_query(bridge, message, lang)
    except Exception as e:
        log.warning("[wave_proxy] try_handle failed: %s", e)
    return None
