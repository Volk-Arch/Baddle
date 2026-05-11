"""Picker audit log — каждое решение пишется в jsonl для drift detection.

Format (one entry per pick_tool call):
  {"ts": float, "message": str, "tool": str, "matched": str,
   "confidence": float, "lang": str, "latency_ms": int, "raw_reply"?: str}

Use cases:
  • Real-world accuracy: compare audit log с manual relabel periodically.
  • Drift detection: новые пользовательские phrasings → unexpected tools.
  • Debug: voir last N decisions when picker behavior unexpected.

Не пишется для empty messages (short-circuit без LLM call) и для forced
выборов (matched=='forced' — UI override, не LLM decision).
"""
from __future__ import annotations
import json
import logging
import threading
import time
from typing import Optional

from ...storage.paths import TOOL_PICKER_AUDIT_FILE

log = logging.getLogger(__name__)

_lock = threading.Lock()
_MAX_ENTRIES = 5000  # cap файла; старше — урезаем при append


def record_decision(*, message: str, tool: str, matched: str,
                     confidence: float, lang: str = "ru",
                     latency_ms: Optional[int] = None,
                     raw_reply: Optional[str] = None) -> None:
    """Append one decision entry. Thread-safe, append-only.

    Skip persist если matched in skip list (forced/empty — не нужны для
    drift analysis: они не отражают LLM behavior).
    """
    if matched in ("forced", "empty"):
        return
    entry = {
        "ts": round(time.time(), 3),
        "message": (message or "")[:200],
        "tool": tool,
        "matched": matched,
        "confidence": round(float(confidence), 3),
        "lang": lang,
    }
    if latency_ms is not None:
        entry["latency_ms"] = int(latency_ms)
    if raw_reply is not None:
        # Только при parse_failed — для debug. Truncate.
        entry["raw_reply"] = (raw_reply or "")[:200]

    try:
        TOOL_PICKER_AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _lock:
            # Append fast path
            with TOOL_PICKER_AUDIT_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            # Periodic trim — раз в 100 entries probably enough.
            if entry["ts"] % 100 < 1:  # cheap-ish trigger
                _maybe_trim()
    except OSError as e:
        log.debug(f"[tool_picker_audit] write failed: {e}")


def _maybe_trim() -> None:
    """Если файл переросло _MAX_ENTRIES, переписать с tail."""
    try:
        if not TOOL_PICKER_AUDIT_FILE.exists():
            return
        with TOOL_PICKER_AUDIT_FILE.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) <= _MAX_ENTRIES:
            return
        tail = lines[-_MAX_ENTRIES:]
        tmp = TOOL_PICKER_AUDIT_FILE.with_suffix(
            TOOL_PICKER_AUDIT_FILE.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.writelines(tail)
        tmp.replace(TOOL_PICKER_AUDIT_FILE)
    except OSError as e:
        log.debug(f"[tool_picker_audit] trim failed: {e}")


def read_recent(limit: int = 100) -> list[dict]:
    """Read last `limit` entries для analytics / UI dashboard."""
    if not TOOL_PICKER_AUDIT_FILE.exists():
        return []
    out = []
    try:
        with TOOL_PICKER_AUDIT_FILE.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError as e:
        log.debug(f"[tool_picker_audit] read failed: {e}")
    return out


def aggregate_by_tool(window_n: int = 1000) -> dict:
    """Распределение tool selections в последних `window_n` decisions.

    Returns:
      {"tool_name": count, ...} sorted desc.
    """
    entries = read_recent(window_n)
    counts: dict = {}
    for e in entries:
        t = e.get("tool", "?")
        counts[t] = counts.get(t, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
