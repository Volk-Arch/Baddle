"""Workspace — draft/confirm staging layer above ActionGraph.

A staged draft is just a `Node` with `scope="workspace"` — not part of the
active graph until `commit()`. No parallel store, no separate persistence:
workspace drafts serialize through `ActionGraph.to_dict()` like any node,
and `retrieve_similar` skips `scope="workspace"` by default so a draft never
leaks into RAG until the user confirms it.

Lifecycle: `stage` → (`commit` | `discard`). `pending` surfaces the
awaiting-review set for the UI. Per V1 memory/workspace.py — observation
suggestions become user-approvable cards rather than silent graph mutations.

Pure functions over a graph (no LLM, no Runtime) — the Runtime wrappers add
embedding + phase-signature tagging on top.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

from memory.graph import ActionGraph, Node


WORKSPACE_SCOPE = "workspace"
DEFAULT_DRAFT_KIND = "observation_suggestion"


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def stage(
    graph: ActionGraph,
    content: str,
    kind: str = DEFAULT_DRAFT_KIND,
    reason: str = "",
    parent_id: int | None = None,
    confidence: float = 0.5,
    embedding: list[float] | None = None,
    extras: dict[str, Any] | None = None,
) -> int:
    """Stage a draft — a `scope="workspace"` node awaiting user confirm/discard.

    Draft metadata lives in `extras`: `draft_stage="draft"`, optional
    `draft_reason` (why the substrate suggested it), `draft_parent_id` (the
    node this draft was derived from — linked on commit), `staged_at`.

    Returns the draft node id. Not retrievable via `retrieve_similar` until
    `commit` flips it к `scope="graph"`.
    """
    merged = dict(extras or {})
    merged["draft_stage"] = "draft"
    if reason:
        merged["draft_reason"] = str(reason)
    if parent_id is not None:
        merged["draft_parent_id"] = int(parent_id)
    merged["staged_at"] = _now_iso()
    return graph.add_node(
        content,
        node_type=kind,
        confidence=confidence,
        embedding=embedding,
        scope=WORKSPACE_SCOPE,
        extras=merged,
    )


def pending(graph: ActionGraph) -> list[Node]:
    """Drafts awaiting review — all `scope="workspace"` nodes, oldest first."""
    return [n for n in graph.nodes if n.scope == WORKSPACE_SCOPE]


def pending_json(graph: ActionGraph) -> list[dict[str, Any]]:
    """Drafts awaiting review as JSON-safe dicts — `pending` mapped через
    `draft_to_dict`. Convenience for API / UI surfaces."""
    return [draft_to_dict(n) for n in pending(graph)]


def commit(
    graph: ActionGraph,
    draft_id: int,
    edits: dict[str, Any] | None = None,
) -> int | None:
    """Atomic transition: draft → active graph node.

    Flips `scope` к `"graph"`, stamps `draft_stage="confirmed"` + `committed_at`.
    `edits={"text": ...}` rewrites the draft before commit — the embedding is
    nulled so the Runtime wrapper (or next retrieval) re-encodes от new text.
    If the draft carried a `draft_parent_id`, a `branched_from` edge
    (parent → committed) is added so the lineage is traversable.

    Returns the node id, or None if `draft_id` is not a pending draft
    (missing, or already committed/discarded — `scope != "workspace"`).
    """
    node = graph.get_node(draft_id)
    if node is None or node.scope != WORKSPACE_SCOPE:
        return None
    if edits:
        new_text = edits.get("text")
        if new_text is not None and str(new_text) != node.text:
            node.text = str(new_text)
            node.embedding = None  # text changed → stale embedding
    node.scope = "graph"
    node.extras["draft_stage"] = "confirmed"
    node.extras["committed_at"] = _now_iso()
    parent_id = node.extras.get("draft_parent_id")
    if parent_id is not None and graph.get_node(int(parent_id)) is not None:
        graph.add_edge(int(parent_id), draft_id, "branched_from")
    return draft_id


def discard(graph: ActionGraph, draft_id: int) -> bool:
    """Drop a draft — soft-delete (`scope="deleted"`), stamps `discarded_at`.

    Returns False if `draft_id` is not a pending draft (missing, or already
    committed/discarded).
    """
    node = graph.get_node(draft_id)
    if node is None or node.scope != WORKSPACE_SCOPE:
        return False
    node.scope = "deleted"
    node.extras["draft_stage"] = "discarded"
    node.extras["discarded_at"] = _now_iso()
    return True


def draft_to_dict(node: Node) -> dict[str, Any]:
    """JSON-safe draft summary for the UI pending-cards surface."""
    return {
        "id": node.id,
        "text": node.text,
        "kind": node.type,
        "confidence": node.confidence,
        "reason": node.extras.get("draft_reason", ""),
        "parent_id": node.extras.get("draft_parent_id"),
        "staged_at": node.extras.get("staged_at"),
    }
