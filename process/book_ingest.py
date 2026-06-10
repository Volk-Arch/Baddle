"""Book ingest — sentence splitting for long-form text → substrate.

The canonical ingest path is `api/runtime_sensors.ingest_book` (graph node +
phase signature + re-evoked affect + tick per fragment + Hebbian boost); it
imports `split_sentences` from here. The early V2 ingest pipeline that lived
in this module (`ingest_text` / `ingest_iterable`, commit 7ea3183) was
superseded by that runtime rewrite (34c0cc8) and deleted — it still carried
the flat `engagement_signal=0.7` pattern dropped in f2e45f6.
"""

from __future__ import annotations

import re


# Sentence splitter — простой regex для RU/EN. Splits on terminal punctuation
# (incl. ellipsis), trims, drops fragments shorter than min_chars.
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n{2,}")


def split_sentences(
    text: str, min_chars: int = 10, max_sentences: int | None = None,
) -> list[str]:
    """Split text к sentences. Returns trimmed list с fragments ≥ min_chars."""
    raw = _SENT_SPLIT_RE.split(text or "")
    out: list[str] = []
    for s in raw:
        cleaned = " ".join(s.split())  # collapse whitespace
        if len(cleaned) >= min_chars:
            out.append(cleaned)
            if max_sentences is not None and len(out) >= max_sentences:
                break
    return out
