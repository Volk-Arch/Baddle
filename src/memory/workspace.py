"""Workspace — рабочая память между генерацией и LTM (W14.1 Scope primitive).

Концепция + API + ночной cycle: docs/workspace.md.

Workspace это **scope-флаг на нодах графа**, не отдельный store. Источники
вызывают `add()` — создаётся нода через `record_action` с `scope="workspace"`
и `expires_at`. `select()` применяет convergence rule и возвращает idxs
к commit'у. `commit()` мутирует `scope="graph"`, убирает TTL — нода живёт
как обычная LTM.

В W14.1 — только primitive. Миграция callsites (W14.2-4), cross-processing
(W14.5), ночной integration cycle (W14.8+) — отдельные waves.
"""
import time
from typing import Optional

from ..memory.graph_logic import _graph, graph_lock, record_action

# action_kind'ы которые считаются push-style — получают counter-wave penalty
# при r.user.mode == 'C' (counter-режим, юзер копит, не реактивен).
# user-action kinds (user_chat) и pull-инициируемые (assist_reply на user-msg) —
# не penalize.
# Все entries должны matched emit'емые `sig.type` из detectors.py /
# dmn_runners.py / night_cycle.py (action_kind=sig.type convention).
PUSH_KINDS = {
    "observation_suggestion",
    "sync_seeking",
    "dmn_bridge",
    "scout_bridge",         # was "scout" — mode name, не action_kind. Real
                              # emit = "scout_bridge" (night_cycle.py:294).
    "brief_morning",
    "brief_weekly",
    "overnight_insight",
    "analogy_probe",        # W16.2 — system asks user a probe question
    # "alert" dropped — generic literal, not actual signal type. Counter-wave
    # penalty работает теперь на real action_kinds выше.
}

COUNTER_WAVE_PENALTY = 0.3

DEFAULT_TTL_SECONDS = 3600.0  # 1 час

# W14.5 cross-processing: при N pending accumulate=True ноды одного
# action_kind — synthesize в 1 кандидата с references. 3 — мягкая граница
# (3 sync_seeking за час = паттерн «юзер молчит вечерами», не случайность).
THRESHOLD_SIMILAR_CANDIDATES = 3


def add(actor: str, action_kind: str, text: str,
        urgency: float = 0.5,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        accumulate: bool = True,
        dedup_key: Optional[str] = None,
        context: Optional[dict] = None,
        extras: Optional[dict] = None) -> int:
    """Добавить кандидата в workspace.

    Args:
        actor: 'baddle' | 'user'.
        action_kind: action taxonomy (sync_seeking / alert / brief_morning / ...).
        text: human-readable, для UI и LLM context.
        urgency: [0..1] приоритет в select(). Default 0.5.
        ttl_seconds: через сколько expire без commit. Default 3600.
        accumulate: True (default) — ждёт select cycle через budget.
                     False — preempt в select() (immediate broadcast).
        dedup_key: если задан, повторный add() с тем же key не создаёт
                    новую ноду — возвращает idx существующей pending workspace-ноды.
        context: snapshot состояния (см. record_action).
        extras: дополнительные top-level fields на ноде.

    Returns: node idx.
    """
    now = time.time()
    expires_at = now + float(ttl_seconds)

    if dedup_key:
        with graph_lock:
            for node in _graph["nodes"]:
                if (node.get("scope") == "workspace"
                        and node.get("dedup_key") == dedup_key
                        and (node.get("expires_at") or 0) > now):
                    return int(node["id"])

    ws_extras = dict(extras) if extras else {}
    ws_extras["urgency"] = float(urgency)
    ws_extras["accumulate"] = bool(accumulate)
    if dedup_key:
        ws_extras["dedup_key"] = dedup_key

    new_idx = record_action(
        actor=actor, action_kind=action_kind, text=text,
        context=context, extras=ws_extras,
        scope="workspace", expires_at=expires_at,
    )

    # W14.5 cross-processing trigger: только для accumulate=True источников.
    # accumulate=False (chat msgs/alerts/briefings) не triggers — они проходят
    # через record_committed → immediate commit, не накапливаются.
    if accumulate:
        _maybe_cross_process(action_kind)

    return new_idx


def list_pending(now: Optional[float] = None) -> list[dict]:
    """Все workspace-ноды которые ещё не expired."""
    if now is None:
        now = time.time()
    with graph_lock:
        return [n for n in _graph["nodes"]
                if n.get("scope") == "workspace"
                and (n.get("expires_at") or 0) > now]


def _effective_urgency(node: dict, push_muted: bool) -> float:
    """Urgency с push-mute penalty для push-style kinds.

    push_muted = user.mode == 'C' OR user.balance() > 1.5 (см. is_push_muted).
    Counter-wave (mode) и гиперрезонанс (balance) — два независимых триггера
    одной и той же подавляющей логики.
    """
    u = float(node.get("urgency", 0.5))
    if push_muted and node.get("action_kind") in PUSH_KINDS:
        u -= COUNTER_WAVE_PENALTY
    return u


def select(now: Optional[float] = None, max_emit: int = 1) -> list[int]:
    """Convergence rule → idxs к commit'у.

    1. Drop expired (now > expires_at).
    2. Immediate channel: accumulate=False всегда выходят (preempt budget).
    3. Accumulating channel: push-mute penalty → urgency-sort → top-(max_emit).

    Не мутирует ноды — это работа commit().
    """
    if now is None:
        now = time.time()

    pending = list_pending(now)
    if not pending:
        return []

    try:
        from ..substrate.rgk import get_global_rgk
        from ..substrate.baddle_observation import is_push_muted
        push_muted = is_push_muted(get_global_rgk())
    except Exception:
        push_muted = False

    immediate = [n for n in pending if not bool(n.get("accumulate", True))]
    accumulating = [n for n in pending if bool(n.get("accumulate", True))]

    accumulating.sort(
        key=lambda n: _effective_urgency(n, push_muted),
        reverse=True,
    )

    selected = [int(n["id"]) for n in immediate]
    selected.extend(int(n["id"]) for n in accumulating[:max_emit])
    return selected


def commit(node_indices: list[int]) -> int:
    """Промоут workspace-нод в LTM. Returns число действительно committed."""
    if not node_indices:
        return 0
    now = time.time()
    count = 0
    with graph_lock:
        nodes = _graph["nodes"]
        for idx in node_indices:
            if not (0 <= idx < len(nodes)):
                continue
            node = nodes[idx]
            if node.get("scope") != "workspace":
                continue
            node["scope"] = "graph"
            node["expires_at"] = None
            node["committed_at"] = now
            count += 1
    return count


def record_committed(actor: str, action_kind: str, text: str,
                      urgency: float = 0.5,
                      accumulate: bool = False,
                      ttl_seconds: float = DEFAULT_TTL_SECONDS,
                      dedup_key: Optional[str] = None,
                      context: Optional[dict] = None,
                      extras: Optional[dict] = None) -> Optional[int]:
    """add() + immediate commit, swallow exceptions, log on failure.

    Один helper для всех explicit-emit источников (chat msgs, alerts,
    briefings) — pattern «нода живёт в workspace миллисекунды, потом
    сразу promote в LTM». Returns idx или None при failure.

    accumulate=False по умолчанию (chat/alert/brief — explicit publication).
    accumulate=True возможен — нода всё равно сразу commit'ится, флаг
    остаётся в metadata для downstream cross-processing (W14.5).
    """
    import logging
    try:
        idx = add(
            actor=actor, action_kind=action_kind, text=text,
            urgency=urgency, ttl_seconds=ttl_seconds,
            accumulate=accumulate, dedup_key=dedup_key,
            context=context, extras=extras,
        )
        commit([idx])
        return idx
    except Exception as e:
        logging.getLogger(__name__).debug(
            f"[workspace] record_committed {actor}/{action_kind} failed: {e}")
        return None


# ── W14.9: Lazy LTM recall queue ────────────────────────────────────
#
# Дневной hot path не делает broad LTM recall на каждое user-message
# (cheap workspace ops only). Вместо — opt-in: при commit committed-нода
# может содержать `notes.queries: [...]` если LLM-response generation
# определила что нужен deep context, но не получила (max_tokens cap или
# low-confidence). Эти queries — input для ночного W14.8 processing.
# Утром answers ждут в workspace (action_kind="ltm_recall_overnight").


def add_note_query(node_id: int, query_text: str,
                    source: str = "execute_deep") -> bool:
    """Прикрепить LTM-query к ноде (W14.9 lazy recall pattern).

    LLM сценарий: max_tokens cap'нул retrieval, или surprise indicator
    показал low-confidence ответа. Вместо immediate RAG (дорого, hot
    path) — note query, которую W14.8 ночью обработает.

    Args:
        node_id: idx ноды куда вешаем query (typically committed assist
                  reply либо bookmark).
        query_text: human-readable что нужно искать (≤300 chars).
        source: trigger origin (execute_deep / assist_low_conf / explicit).

    Returns: True если query добавлена, False если node не найдена.
    """
    with graph_lock:
        nodes = _graph["nodes"]
        if not (0 <= node_id < len(nodes)):
            return False
        node = nodes[node_id]
        notes = node.setdefault("notes", {})
        queries = notes.setdefault("queries", [])
        queries.append({
            "text": str(query_text)[:300],
            "source": str(source),
            "created_at": time.time(),
            "answered": False,
        })
    return True


def list_pending_queries() -> list[tuple[int, int, dict]]:
    """Snapshot всех unanswered notes.queries по графу.

    Используется ночным W14.8 для batch-processing. Возвращает
    `(node_idx, query_idx, query_dict_copy)` — query_idx позволяет
    `mark_query_answered` после повешения answer в workspace.
    """
    out: list[tuple[int, int, dict]] = []
    with graph_lock:
        for i, node in enumerate(_graph["nodes"]):
            notes = node.get("notes")
            if not notes:
                continue
            for qi, q in enumerate(notes.get("queries", []) or []):
                if not q.get("answered"):
                    out.append((i, qi, dict(q)))
    return out


def mark_query_answered(node_id: int, query_idx: int) -> bool:
    """Mark query as answered после W14.8 повесил response в next-morning ws."""
    with graph_lock:
        nodes = _graph["nodes"]
        if not (0 <= node_id < len(nodes)):
            return False
        queries = (nodes[node_id].get("notes") or {}).get("queries") or []
        if 0 <= query_idx < len(queries):
            queries[query_idx]["answered"] = True
            return True
    return False


def synthesize_similar(node_idxs: list[int]) -> Optional[int]:
    """N pending workspace-нод → 1 синтезированный кандидат (W14.5).

    Создаёт committed `{action_kind}_synthesized` ноду с references на
    исходные через `synthesized_from`. Исходные mark'аются `superseded_by`
    — остаются в workspace до expire (action timeline trace), но
    исключены из дальнейшего cross-processing.

    NB: text-aggregation сейчас простая конкатенация. LLM-based synthesis
    (через pump.scout / consolidation.collapse / SmartDC) — improvement
    в W14.5+. Текущая версия даёт infrastructure без LLM hops в hot path.

    Returns: idx синтезированной ноды или None если input пуст.
    """
    if len(node_idxs) < 2:
        return None

    with graph_lock:
        nodes = [_graph["nodes"][i] for i in node_idxs
                 if 0 <= i < len(_graph["nodes"])]
        if len(nodes) < 2:
            return None

    aggregated = "; ".join((n.get("text") or "") for n in nodes)[:300]
    max_urgency = max(float(n.get("urgency") or 0.5) for n in nodes)
    action_kind = nodes[0].get("action_kind") or "unknown"
    # Severity inheritance: первый source's severity (default 'info'). Без
    # severity field synthesized нода невидима в /assist/alerts feed
    # (list_recent_alerts фильтрует по severity).
    severity = nodes[0].get("severity") or "info"

    # Synthesized publish напрямую в LTM (record_committed): synthesis = explicit
    # statement системы, не accumulating кандидат. Sources остаются в workspace
    # как trace.
    new_idx = record_committed(
        actor="baddle",
        action_kind=f"{action_kind}_synthesized",
        text=aggregated,
        urgency=min(1.0, max_urgency + 0.1),
        accumulate=False,
        extras={
            "synthesized_from": [int(n["id"]) for n in nodes],
            "synthesis_count": len(nodes),
            "severity": severity,
        },
    )

    # Mark contributing sources
    if new_idx is not None:
        with graph_lock:
            for n in nodes:
                n["superseded_by"] = int(new_idx)

    return new_idx


def _maybe_cross_process(action_kind: str) -> Optional[int]:
    """Если N pending accumulate=True ноды одного action_kind ≥ threshold,
    запустить synthesize_similar. Loop protection через `synthesized_from`
    + `superseded_by` filter.
    """
    candidates = [
        n for n in list_pending()
        if n.get("action_kind") == action_kind
        and bool(n.get("accumulate", True))
        and "synthesized_from" not in n  # synthesized сами не triggers
        and "superseded_by" not in n     # уже включены в synthesis
    ]
    if len(candidates) < THRESHOLD_SIMILAR_CANDIDATES:
        return None
    return synthesize_similar([int(c["id"]) for c in candidates])


BRIDGE_KINDS = frozenset({
    "dmn_bridge",
    "scout_bridge",
    "dmn_deep_research",      # was "dmn_deep" — silent bug, mismatch с
                                # signal type из dmn_runners.py:107
                                # (action_kind=sig.type convention).
                                # Bridges никогда не попадали в weekly review /
                                # briefing bridges section.
    "dmn_converge_pump",
    "dmn_converge_synthesis",
})


def list_recent_bridges(since_ts: float = 0.0,
                          limit: int = 10) -> list[dict]:
    """Bridge-style committed actions (DMN/scout findings) для briefing/status/weekly.

    Filter: actor='baddle', scope='graph', action_kind ∈ BRIDGE_KINDS,
    committed_at > since_ts. Sort: committed_at desc, take limit.

    Заменяет cognitive_loop._recent_bridges deque (W14.5c-3) — bridges уже
    are committed actions, parallel storage был дублированием.
    """
    with graph_lock:
        nodes = [
            n for n in _graph["nodes"]
            if n.get("type") == "action"
            and n.get("actor") == "baddle"
            and n.get("action_kind") in BRIDGE_KINDS
            and n.get("scope") == "graph"
            and (n.get("committed_at") or 0) >= since_ts
        ]
    nodes.sort(key=lambda n: float(n.get("committed_at") or 0), reverse=True)
    return nodes[:limit]


def list_recent_alerts(since_ts: float) -> list[dict]:
    """Alert-style committed nodes для UI poll path (W14.5c).

    Filter: actor='baddle' + есть severity field + committed_at > since_ts +
    scope='graph'. severity = маркер alert (chat msgs / briefings не имеют).

    Используется в `/assist/alerts` route после удаления legacy _alerts_queue.
    UI passes `since_ts` от прошлого poll; сервер обновляет timestamp.
    """
    with graph_lock:
        return [
            n for n in _graph["nodes"]
            if n.get("scope") == "graph"
            and n.get("type") == "action"
            and n.get("actor") == "baddle"
            and n.get("severity")
            and (n.get("committed_at") or 0) > since_ts
        ]


def archive_expired(now: Optional[float] = None) -> int:
    """Workspace-ноды с истёкшим TTL → scope='archived'.

    Сами не удаляются — для post-hoc analysis «что не дошло до broadcast».
    """
    if now is None:
        now = time.time()
    count = 0
    with graph_lock:
        for node in _graph["nodes"]:
            if (node.get("scope") == "workspace"
                    and (node.get("expires_at") or 0) <= now):
                node["scope"] = "archived"
                count += 1
    return count


def archive_by_dedup(dedup_key: str) -> int:
    """Workspace-ноды с заданным dedup_key → scope='archived'.

    Используется для «отозвать probe» когда юзер ответил (W16.2 /analogy/answer):
    workspace.add создал probe-карточку с dedup_key, после ответа маркируем
    archived чтобы UI убрал из feed. Не удаляем — replay сохраняется.
    """
    if not dedup_key:
        return 0
    count = 0
    with graph_lock:
        for node in _graph["nodes"]:
            if (node.get("scope") == "workspace"
                    and node.get("dedup_key") == dedup_key):
                node["scope"] = "archived"
                count += 1
    return count
