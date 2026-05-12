"""Wave proxy — first-responder для memory-query intents.

Wave architecture не replacement, а **proxy** между user и LLM. Берёт на
себя семантические классы где её substrate натурально fit: memory recall
queries («помнишь когда…», «вспомни», «было ли…») → PhaseMemory surfaces
past entries directly, без LLM round-trip.

Pattern в chat handler:

    handled = WaveProxy.try_handle(rt, message)
    if handled is not None:
        return handled  # wave answered
    # else: continue к LLM chat

См. v1/src/wave_engine/proxy.py (lines 1-200) — same intent-gate + recall
flow, ported к V2 runtime API.
"""

from __future__ import annotations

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
    (sim, age, text, source) или None если memory too sparse.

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

    Pipeline:
      1. Intent gate — is это memory query? (regex)
      2. If yes — try_recall на current substrate phase
      3. If substantive matches — format card, return
      4. Otherwise None (pipeline continues к LLM)
    """
    if not is_memory_query(message):
        return None
    matches = try_recall(runtime)
    if not matches:
        return None
    return _format_card(matches)
