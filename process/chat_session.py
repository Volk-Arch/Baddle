"""Сеансы разговора — история для рта из ленты реплик (`Runtime._chat_turns`, сохраняется в бандле).
Сеанс — список индексов реплик; клиент держит их как ручку продолжения через рестарт."""
from __future__ import annotations

from typing import TYPE_CHECKING
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def build_chat_history(rt: "Runtime", idxs: list[int], max_turns: int = 20) -> list[dict]:
    """Индексы реплик → сообщения в формате рта (последние `max_turns`)."""
    out: list[dict] = []
    for i in idxs[-max_turns:]:
        if not (0 <= int(i) < len(rt._chat_turns)):
            continue
        t = rt._chat_turns[int(i)]
        out.append({"role": "user" if t.get("role") == "user" else "assistant", "content": str(t.get("text", ""))})
    return out


def session_history(rt: "Runtime", session_id: str | None, prev_session_indices: list[int] | None) -> list[dict]:
    if not session_id:
        return []
    sess = rt._active_sessions.setdefault(session_id, [])
    if not sess and prev_session_indices:
        try:
            sess.extend(int(i) for i in prev_session_indices)
        except (TypeError, ValueError):
            swallowed()
    return build_chat_history(rt, sess)


def record_session_turn(rt: "Runtime", session_id: str | None, user_idx: int | None, response_idx: int | None) -> None:
    if not session_id:
        return
    sess = rt._active_sessions.setdefault(session_id, [])
    for i in (user_idx, response_idx):
        if i is not None and int(i) >= 0:
            sess.append(int(i))
