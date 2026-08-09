"""Chat session threading — multi-turn history + resume handle helpers.

Extracted 2026-05-15 per logic audit (2026-05-15) finding B.
Functions take Runtime as `rt` param; `rt._active_sessions` is the
in-memory session-id → list[node_id] index. Chat nodes persist в graph;
session→ids map is transient (rebuilt от client's prev_session_indices
on cold start).
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def build_chat_history(
    rt: "Runtime",
    node_ids: list[int],
    max_nodes: int = 20,
) -> list[dict]:
    """Map chat-turn node ids → OpenAI-style messages (recent window).

    user_message → user · baddle_response / wave_response → assistant.
    Deleted / missing / non-chat nodes skipped. Capped at the last
    `max_nodes` so a long session doesn't blow up the LLM context.
    """
    out: list[dict] = []
    for nid in node_ids[-max_nodes:]:
        node = rt.graph.get_node(int(nid))
        if node is None or node.scope == "deleted":
            continue
        if node.type == "user_message":
            out.append({"role": "user", "content": node.text})
        elif node.type in ("baddle_response", "wave_response"):
            out.append({"role": "assistant", "content": node.text})
    return out


def session_history(
    rt: "Runtime",
    session_id: str | None,
    prev_session_indices: list[int] | None,
) -> list[dict]:
    """LLM conversation history for a session.

    Seeds a fresh session от `prev_session_indices` — the client-held
    cross-restart resume handle (chat nodes persist в the graph; the
    session→ids map is transient). Returns [] when no session_id.
    """
    if not session_id:
        return []
    sess = rt._active_sessions.setdefault(session_id, [])
    if not sess and prev_session_indices:
        try:
            sess.extend(int(i) for i in prev_session_indices)
        except (TypeError, ValueError):
            swallowed()
    return build_chat_history(rt, sess)


def record_session_turn(
    rt: "Runtime",
    session_id: str | None,
    user_nid: int | None,
    response_nid: int | None,
) -> None:
    """Append a completed turn's chat-node ids к the session index.
    No-op without session_id; negative ids (wave-walk failed to persist)
    skipped."""
    if not session_id:
        return
    sess = rt._active_sessions.setdefault(session_id, [])
    if user_nid is not None and user_nid >= 0:
        sess.append(int(user_nid))
    if response_nid is not None and response_nid >= 0:
        sess.append(int(response_nid))
