"""Wave proxy — first-responder layer для select message classes.

Wave architecture не replacement, а **proxy** между user и main pipeline
(LLM/tool_picker/etc). Берёт на себя семантические классы где её substrate
натурально fit (memory recall, state queries, emotional resonance);
остальное — passes через к chat-commands → tool_picker → LLM.

Pattern в `/assist` endpoint:

    wave_handled = WaveBridge.get().try_handle(message, lang)
    if wave_handled is not None:
        return jsonify(wave_handled)  # skip rest of pipeline
    # else: continue chat-commands → tool_picker → LLM

## Roles wave currently owns

- **Memory recall queries** — «помнишь когда...», «было ли», «вспомни»
  → PhaseMemory.recall surfaces past entries с context, no LLM call.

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
import re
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


# ── Public entry — dispatcher ────────────────────────────────────────────

def try_handle(bridge: "WaveBridge", message: str,
                lang: str = "ru") -> Optional[dict]:
    """Wave first-responder. Returns response dict если handled, else None.

    Currently dispatches:
        - Memory recall queries → _handle_memory_query

    Future roles (per INTEGRATION.md §C+D Phase 3'):
        - Self-state queries («как я?» — wave-driven coherence + recall)
        - Emotional check-ins (resonance с past similar moments)

    Always graceful — exceptions logged, returns None для passthrough.
    """
    if not message or not message.strip():
        return None
    try:
        if _is_memory_query(message):
            return _handle_memory_query(bridge, message, lang)
    except Exception as e:
        log.warning("[wave_proxy] try_handle failed: %s", e)
    return None
