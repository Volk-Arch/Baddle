"""Workspace drafts + emission feed - extracted from Runtime (DraftsMixin)."""
from __future__ import annotations
from utils.swallow import swallowed


class DraftsMixin:
    # ── Workspace — draft/confirm staging (Phase 3d) ─────────────────────

    def stage_draft(
        self,
        content: str,
        kind: str = "observation_suggestion",
        reason: str = "",
        parent_id: int | None = None,
        confidence: float = 0.5,
    ) -> int:
        """Stage a workspace draft — encodes the embedding, then delegates к
        memory.workspace.stage. Draft stays out of RAG retrieval until
        commit_draft flips it к scope='graph'."""
        from memory.workspace import stage
        embedding: list[float] | None = None
        try:
            embedding = self.text_encoder.encode(content).tolist()
        except Exception:
            embedding = None
        return stage(
            self.graph, content, kind=kind, reason=reason,
            parent_id=parent_id, confidence=confidence, embedding=embedding,
        )

    def commit_draft(
        self, draft_id: int, edits: dict[str, Any] | None = None,
    ) -> int | None:
        """Commit a workspace draft к the active graph. Re-encodes the
        embedding if `edits` rewrote the text, then tags the node с the
        substrate's current phase signature (universal address space).

        Returns the node id, or None if `draft_id` is not a pending draft.
        """
        from memory.workspace import commit
        nid = commit(self.graph, draft_id, edits=edits)
        if nid is None:
            return None
        node = self.graph.get_node(nid)
        if node is not None and node.embedding is None:
            try:
                node.embedding = self.text_encoder.encode(node.text).tolist()
            except Exception:
                swallowed()
        return nid

    # `discard_draft` / `pending_drafts` wrappers dropped 2026-05-15
    # (logic audit finding E). Callers use `memory.workspace.discard` +
    # `memory.workspace.pending_json` directly. `stage_draft` /
    # `commit_draft` wrappers stay — they add embedding + phase-tagging
    # which is Runtime concern.

    # ── § Emission feed — substrate's outward voice ─────────────────────
    # Logic lives в `process/emissions.py` (extracted 2026-05-15 per
    # logic audit (2026-05-15) finding D). Runtime keeps thin
    # delegates so existing API/tests work без изменения.

    def emissions(
        self,
        since_ts: float | None = None,
        limit: int = 20,
        salience_floor: float | None = None,
    ) -> list[dict[str, Any]]:
        """Unified view over what substrate emits unprompted —
        delegates к `process.emissions.collect`."""
        from process.emissions import collect
        return collect(
            self, since_ts=since_ts, limit=limit,
            salience_floor=salience_floor,
        )

    def _stage_observation_draft(self, obs: Any) -> int | None:
        """Stage a biological-antenna observation as a workspace draft —
        delegates к `process.emissions.stage_observation_draft`."""
        from process.emissions import stage_observation_draft
        return stage_observation_draft(self, obs)

