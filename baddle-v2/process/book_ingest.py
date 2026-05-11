"""Book ingest — feed long-form text into substrate's semantic memory.

Splits text к sentences/chunks, encodes each via TextEncoder, adds к
ActionGraph as `type='book_text'`. Over background ticks substrate
absorbs the content — scout/pump have richer seed pool, chat RAG can
quote от ingested material, PhaseMemory accumulates phase patterns
during ingestion period.

Wishlist item #2 from roadmap: «Прокинуть книгу в wave (обучить)».

См. ../../planning/roadmap.md § Backlog wishlist.
"""

from __future__ import annotations

import re
from typing import Iterable

from adapters.text import TextEncoder
from memory.graph import ActionGraph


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


def ingest_text(
    graph: ActionGraph,
    encoder: TextEncoder,
    text: str,
    source: str = "book",
    max_sentences: int = 500,
    min_chars: int = 10,
    phase_memory=None,
    current_phases=None,
    current_ts: float = 0.0,
    sensor_stream=None,
    engagement_per_fragment: float = 0.7,
) -> list[int]:
    """Split + encode + add к graph. Optionally bind text к PhaseMemory
    snapshot и push engagement signal — V1-style bidirectional text↔wave.

    Args:
        phase_memory: PhaseMemory к bind each sentence к current phase
            snapshot. Recall events with matching phases will surface text
            via WaveEvent.context.recalled_context.text.
        current_phases: combined body+timewaves phase vector at ingestion.
        current_ts: timestamp used for phase memory entry.
        sensor_stream: optional sensor stream — pushes engagement_signal=0.7
            reading per fragment, drives posterior nudge → bias shift →
            state responds к text input как «engaged».

    Returns new graph node ids.
    """
    sentences = split_sentences(text, min_chars=min_chars, max_sentences=max_sentences)
    new_ids: list[int] = []
    for idx, sentence in enumerate(sentences):
        nid = encoder.to_graph_node(
            graph, sentence,
            node_type="book_text",
            topic="book",
            confidence=0.6,
            extras={
                "source": source,
                "sentence_idx": idx,
                "char_count": len(sentence),
            },
        )
        new_ids.append(nid)
        # Bind text к phase snapshot — V1 stored (word, phases) pairs,
        # recall returns the bound word.
        if phase_memory is not None and current_phases is not None:
            phase_memory.add(
                current_phases,
                ts=float(current_ts),
                context={
                    "text": sentence[:300],  # cap для serialization
                    "source": source,
                    "fragment_idx": idx,
                    "graph_node_id": nid,
                },
            )
        # Push engagement signal — text input drives posterior
        if sensor_stream is not None:
            try:
                from sensors.stream import SensorReading
                sensor_stream.push(SensorReading(
                    ts=float(current_ts),
                    source="book_ingest",
                    kind="text_input",
                    metrics={"engagement_signal": float(engagement_per_fragment)},
                ))
            except Exception:
                pass
    return new_ids


def ingest_iterable(
    graph: ActionGraph,
    encoder: TextEncoder,
    chunks: Iterable[str],
    source: str = "book",
) -> list[int]:
    """Variant: pre-chunked текст (e.g. paragraphs)."""
    new_ids: list[int] = []
    for idx, chunk in enumerate(chunks):
        cleaned = " ".join((chunk or "").split())
        if not cleaned:
            continue
        nid = encoder.to_graph_node(
            graph, cleaned,
            node_type="book_text",
            topic="book",
            confidence=0.6,
            extras={
                "source": source,
                "sentence_idx": idx,
                "char_count": len(cleaned),
            },
        )
        new_ids.append(nid)
    return new_ids
