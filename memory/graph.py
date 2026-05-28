"""Action graph — nodes/edges primitive с Bayesian confidence + similarity retrieval.

См. ../../docs/target-architecture.md § Layer 4 — Persistent storage.

Pure substrate primitive (без LLM, без global state). Auto-type / auto-relation /
brainstorming — application layer (TBD).

Bayesian: each node holds scalar `confidence` (NAND-style, γ-modulated update) +
sidecar Beta(alpha, beta) для CI tracking (independent evidence accumulator).
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ── Beta prior helpers ────────────────────────────────────────────────────


def confidence_to_alpha_beta(
    confidence: float, total: float = 4.0,
) -> tuple[float, float]:
    """Derive (alpha, beta) от scalar confidence + total evidence weight."""
    confidence = max(0.0, min(1.0, float(confidence)))
    total = max(1.0, float(total))
    alpha = round(confidence * total + 0.5, 2)
    beta = round((1.0 - confidence) * total + 0.5, 2)
    return alpha, beta


def beta_mean_ci(alpha: float, beta: float) -> dict:
    """Extract mean / std / 95% credible interval / total."""
    alpha = max(0.5, float(alpha))
    beta = max(0.5, float(beta))
    total = alpha + beta
    mean = alpha / total if total > 0 else 0.5
    var = (alpha * beta) / ((total ** 2) * (total + 1)) if total > 1 else 0.25
    std = math.sqrt(var)
    return {
        "mean": round(mean, 3),
        "std": round(std, 3),
        "ci_lower": max(0.0, round(mean - 1.96 * std, 3)),
        "ci_upper": min(1.0, round(mean + 1.96 * std, 3)),
        "total": round(total, 2),
    }


def beta_update(
    alpha: float, beta: float, supports: bool, strength: float = 1.0,
) -> tuple[float, float]:
    """Update Beta(alpha, beta) с new observation."""
    alpha = max(0.5, float(alpha))
    beta = max(0.5, float(beta))
    if supports:
        alpha += strength
    else:
        beta += strength
    return round(alpha, 2), round(beta, 2)


def d_from_relation(relation: str, strength: float) -> float:
    """Map (relation, strength) → distinct distance d ∈ [0, 1].

    Anchored at neutral d=0.5 (no movement) when strength=0 and pulled
    к the extreme when strength=1. Symmetric around the neutral point:
      supports    str=0 → d=0.5 (no pull) · str=1 → d=0 (pull к 1.0)
      contradicts str=0 → d=0.5 (no pull) · str=1 → d=1 (pull к 0.0)
      other            → d=0.5

    Bug fixed 2026-05-18: previously `d = 1 − s` (supports) gave
    counter-intuitive «small supports → conf drops below 0.5» — а
    weak-but-positive lean would PULL confidence away от 1.0. New
    semantic: strength is intensity, sign comes от the relation.
    """
    s = max(0.0, min(1.0, float(strength)))
    if relation == "supports":
        return 0.5 * (1.0 - s)
    if relation == "contradicts":
        return 0.5 + 0.5 * s
    return 0.5


def bayesian_update_distinct(
    prior: float, d: float, gamma: float = 0.5,
) -> float:
    """Scalar Bayesian update от distance d ∈ [0, 1].

    γ-gating: posterior pulls к target=(1-d) с weight gamma.
    γ ∈ [0,1]; в v1 derived от neuro.gamma, для v2 substrate parameter.
    """
    prior = max(0.0, min(1.0, float(prior)))
    d = max(0.0, min(1.0, float(d)))
    gamma = max(0.0, min(1.0, float(gamma)))
    target = 1.0 - d
    posterior = prior * (1.0 - gamma) + target * gamma
    return max(0.0, min(1.0, posterior))


# ── Cosine similarity ─────────────────────────────────────────────────────


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity. Returns 0 для degenerate cases (empty / zero-norm /
    mismatched dims — e.g. a store mixing ST-384 and char-32 embeddings)."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    if len(a) != len(b):
        return 0.0
    dot = float(np.dot(a, b))
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm == 0:
        return 0.0
    return dot / norm


# ── Node + ActionGraph ────────────────────────────────────────────────────


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _iso_gap_seconds(iso_a: str, iso_b: str) -> float | None:
    """Absolute seconds between two ISO-8601 timestamps; None if unparseable."""
    try:
        ta = _dt.datetime.fromisoformat(iso_a)
        tb = _dt.datetime.fromisoformat(iso_b)
        return abs((tb - ta).total_seconds())
    except Exception:
        return None


@dataclass
class Node:
    """Graph node — thought / action / outcome / hypothesis / etc.

    Two trust signals, paradigm-distinct:
      * `confidence` (float) — Bayesian belief; updated через `bayes_update` /
        `bump_evidence` when hypothesis-evidence pairs land. Most nodes never
        receive Bayes updates → stay at default 0.5.
      * `replay_touches` (int) — usage counter, incremented by `wave_replay`
        consolidation when REM matches a snap к this node. Accumulates от
        substrate's lived experience. Pruning median operates here —
        substrate-relative «what's actually being used».
    """

    id: int
    text: str
    type: str = "thought"
    confidence: float = 0.5
    alpha: float = 2.5
    beta: float = 2.5
    replay_touches: int = 0
    embedding: list[float] | None = None
    topic: str = ""
    scope: str = "graph"  # "graph" | "workspace" | "deleted"
    expires_at: float | None = None
    created_at: str = field(default_factory=_now_iso)
    last_accessed: str = field(default_factory=_now_iso)
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "type": self.type,
            "confidence": self.confidence,
            "alpha": self.alpha,
            "beta": self.beta,
            "replay_touches": self.replay_touches,
            "embedding": list(self.embedding) if self.embedding is not None else None,
            "topic": self.topic,
            "scope": self.scope,
            "expires_at": self.expires_at,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "extras": dict(self.extras),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        emb = d.get("embedding")
        return cls(
            id=int(d["id"]),
            text=str(d.get("text", "")),
            type=str(d.get("type", "thought")),
            confidence=float(d.get("confidence", 0.5)),
            alpha=float(d.get("alpha", 2.5)),
            beta=float(d.get("beta", 2.5)),
            replay_touches=int(d.get("replay_touches", 0)),
            embedding=list(emb) if emb is not None else None,
            topic=str(d.get("topic", "")),
            scope=str(d.get("scope", "graph")),
            expires_at=d.get("expires_at"),
            created_at=str(d.get("created_at") or _now_iso()),
            last_accessed=str(d.get("last_accessed") or _now_iso()),
            extras=dict(d.get("extras", {})),
        )


@dataclass
class ActionGraph:
    """Nodes + edges store с Bayesian confidence, similarity retrieval, persistence.

    Edges keyed by relation: 'supports' / 'contradicts' / 'branched_from' /
    'caused_by' / 'followed_by' etc. Каждая edge — (parent_id, child_id) tuple.

    delete_node marks `scope='deleted'` (не shift indices) — preserves edge integrity.

    **Auto-stamp** — when `phase_stamper` is set (Runtime wires it on init),
    `add_node` invokes it to attach substrate context (phases / sync_regime /
    pattern_health) to every new node automatically. Per § Unifying principle
    move 2: every artifact = core-sample of substrate **by construction**.
    """

    nodes: list[Node] = field(default_factory=list)
    edges: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    # Phase-stamper callback — None when graph used standalone (tests / book
    # ingest). When Runtime wires it, every new node auto-stamped с current
    # substrate context. Returns dict[str, Any] merged into extras BEFORE
    # caller's explicit extras (so callers can still override).
    phase_stamper: Any = None  # Callable[[], dict] | None

    # ── CRUD ─────────────────────────────────────────────────────────────

    def add_node(
        self,
        text: str,
        node_type: str = "thought",
        confidence: float = 0.5,
        embedding: list[float] | None = None,
        topic: str = "",
        scope: str = "graph",
        expires_at: float | None = None,
        extras: dict[str, Any] | None = None,
        phases: np.ndarray | list[float] | None = None,
        phases_ts: float | None = None,
    ) -> int:
        """Append node с auto-id. Returns id.

        Optional `phases` argument tags node с substrate's phase signature
        at creation — universal address space per `core/wave_bridge.py`
        WaveBridge can find resonant nodes когда current state phases align
        с creation-time signature. If `phase_stamper` is set on the graph,
        автоматически applied тоже (caller-passed values override).
        """
        new_id = len(self.nodes)
        alpha, beta = confidence_to_alpha_beta(confidence)
        # Auto-stamp first — caller's explicit `extras` + `phases` override.
        # Per § Unifying principle move 2: every node = core-sample by
        # construction.
        merged_extras: dict[str, Any] = {}
        # Skip auto-stamp для signal-event нод — они исключены из резонанса
        # (core/wave_bridge.query_action_graph), фазовый stamp им не нужен.
        # Экономим cortical_text encode + память extras (сигналы ~10/min).
        # Данные диспетчера (kind/urgency/...) приходят в `extras` ниже.
        if self.phase_stamper is not None and node_type != "signal":
            try:
                stamp = self.phase_stamper()
                if stamp:
                    merged_extras.update(stamp)
            except Exception:
                pass
        if extras:
            merged_extras.update(extras)
        if phases is not None:
            arr = np.asarray(phases, dtype=float)
            if arr.size > 0:
                merged_extras["phases_at_creation"] = arr.tolist()
                if phases_ts is not None:
                    merged_extras["phases_ts"] = float(phases_ts)
        node = Node(
            id=new_id, text=text, type=node_type,
            confidence=round(confidence, 2), alpha=alpha, beta=beta,
            embedding=embedding, topic=topic,
            scope=scope, expires_at=expires_at,
            extras=merged_extras,
        )
        self.nodes.append(node)
        return new_id

    def get_node(self, idx: int) -> Node | None:
        if 0 <= idx < len(self.nodes):
            return self.nodes[idx]
        return None

    def delete_node(self, idx: int) -> bool:
        """Soft-delete: mark scope='deleted'. Indices preserved."""
        node = self.get_node(idx)
        if node is None:
            return False
        node.scope = "deleted"
        return True

    def add_edge(
        self, parent_id: int, child_id: int, relation: str = "supports",
    ) -> bool:
        """Append edge (parent, child) к relation bucket. Validates node existence."""
        if self.get_node(parent_id) is None or self.get_node(child_id) is None:
            return False
        bucket = self.edges.setdefault(relation, [])
        bucket.append((parent_id, child_id))
        return True

    def get_edges(self, relation: str | None = None) -> list[tuple[int, int]]:
        """Returns edges, filtered by relation if specified."""
        if relation is not None:
            return list(self.edges.get(relation, []))
        out: list[tuple[int, int]] = []
        for bucket in self.edges.values():
            out.extend(bucket)
        return out

    # ── Bayesian update ──────────────────────────────────────────────────

    def bayes_update(
        self,
        node_id: int,
        supports: bool,
        strength: float = 1.0,
        gamma: float = 0.5,
    ) -> bool:
        """Apply Beta posterior update + scalar Bayesian update on confidence."""
        node = self.get_node(node_id)
        if node is None:
            return False
        node.alpha, node.beta = beta_update(node.alpha, node.beta, supports, strength)
        d = d_from_relation("supports" if supports else "contradicts", strength)
        node.confidence = round(bayesian_update_distinct(node.confidence, d, gamma), 3)
        return True

    def confidence_ci(self, node_id: int) -> dict | None:
        """95% CI для node confidence (от Beta backing)."""
        node = self.get_node(node_id)
        if node is None:
            return None
        return beta_mean_ci(node.alpha, node.beta)

    def bump_evidence(
        self,
        hypothesis_id: int,
        evidence_id: int,
        supports: bool,
        strength: float = 1.0,
        gamma: float = 0.5,
    ) -> bool:
        """Attach an evidence node к hypothesis + refine its Bayesian belief.

        Adds a signed edge — `supports` или `contradicts` (hypothesis →
        evidence) — plus an `evidence_for` back-edge (evidence → hypothesis)
        for reverse traversal, then applies the Beta + scalar Bayesian update
        to the hypothesis confidence via `bayes_update`.

        Per V1 graph_logic._bump_evidence — Bayesian hypothesis refinement
        (previously unused в v2: edge buckets existed, no caller wired them
        к the posterior update).

        Returns False if either node id is invalid.
        """
        if self.get_node(hypothesis_id) is None:
            return False
        if self.get_node(evidence_id) is None:
            return False
        relation = "supports" if supports else "contradicts"
        self.add_edge(hypothesis_id, evidence_id, relation)
        self.add_edge(evidence_id, hypothesis_id, "evidence_for")
        self.bayes_update(
            hypothesis_id, supports, strength=strength, gamma=gamma,
        )
        return True

    # ── Action lifecycle ──────────────────────────────────────────────────

    def close_action(
        self,
        action_id: int,
        outcome_text: str,
        delta_sync_error: float,
        user_reaction: str = "silence",
        outcome_confidence: float = 0.5,
        now: float | None = None,
    ) -> int | None:
        """Pair an action node с an outcome node — RL signal anchor.

        Creates an `outcome` node, links it via a `caused_by` edge
        (action_id → outcome_id), and records the observed `delta_sync_error`
        (sync_error_before − sync_error_after; negative = substrate improved
        after the action) plus the `user_reaction` label. The action node is
        marked `closed` с a numeric `closed_ts` so `consolidate_actions` can
        later age it out.

        Per V1 graph_logic.close_action — action memory is load-bearing для
        the Cognitive Engine's outcome-attributed learning (Phase 3b RPE).

        Returns the outcome node id, or None if `action_id` is invalid,
        deleted, or already closed.
        """
        action = self.get_node(action_id)
        if action is None or action.scope == "deleted":
            return None
        if action.extras.get("closed"):
            return None
        ts = float(now if now is not None else time.time())
        outcome_id = self.add_node(
            outcome_text,
            node_type="outcome",
            confidence=outcome_confidence,
            topic=action.topic,
            extras={
                "action_id": int(action_id),
                "delta_sync_error": float(delta_sync_error),
                "user_reaction": str(user_reaction),
                "closed_ts": ts,
            },
        )
        self.add_edge(action_id, outcome_id, "caused_by")
        action.extras["closed"] = True
        action.extras["closed_ts"] = ts
        action.extras["outcome_id"] = outcome_id
        action.extras["delta_sync_error"] = float(delta_sync_error)
        return outcome_id

    def consolidate_actions(
        self,
        age_days: float = 30.0,
        signal_threshold: float = 0.05,
        now: float | None = None,
    ) -> dict:
        """Archive old closed action/outcome pairs с negligible learning signal.

        A closed action older than `age_days` whose |delta_sync_error| is
        below `signal_threshold` carried no usable RL signal — archive both
        the action and its paired outcome node (`scope='archived'`: dropped
        from the active working set, preserved для audit). High-signal pairs
        and still-open actions are kept.

        Per V1 consolidation.consolidate_actions — keeps learning memory lean
        без discarding the patterns that actually moved the substrate.

        Returns {scanned, archived, kept}.
        """
        now_ts = float(now if now is not None else time.time())
        cutoff = now_ts - float(age_days) * 86400.0
        scanned = archived = kept = 0
        for node in self.nodes:
            if node.scope != "graph":
                continue
            if not node.extras.get("closed"):
                continue
            scanned += 1
            closed_ts = float(node.extras.get("closed_ts", now_ts))
            signal = abs(float(node.extras.get("delta_sync_error", 0.0)))
            if closed_ts <= cutoff and signal < float(signal_threshold):
                node.scope = "archived"
                outcome_id = node.extras.get("outcome_id")
                if outcome_id is not None:
                    outcome = self.get_node(int(outcome_id))
                    if outcome is not None and outcome.scope == "graph":
                        outcome.scope = "archived"
                archived += 1
            else:
                kept += 1
        return {"scanned": scanned, "archived": archived, "kept": kept}

    def score_action_candidates(
        self,
        action_kind: str,
        candidates: list[str],
        variant_field: str = "tone",
        time_of_day: str | None = None,
        min_history: int = 3,
    ) -> dict[str, float]:
        """Per-variant RL readout — `{variant: mean(−delta_sync_error)}`.

        For closed actions matching `action_kind`, group by the
        `variant_field` extras value (V1 default `"tone"` matches the
        `sync_seeking` convention — caring / ambient / curious / …),
        average the **negated** delta_sync_error (positive = the variant
        historically *reduced* sync_error → preferred). The «total below
        min_history → all zeros» gate is the cold-start fallback (V1).

        V1-port (audit #2). Storage already landed (`close_action` writes
        `delta_sync_error` к `action.extras` AND к the paired outcome
        node); this is the **readout half** of the RL loop. Without this,
        the substrate could record outcomes but not learn from them.

        Args:
            action_kind: filter `extras["action_kind"]` к this value.
            candidates: variants внутри kind (the value set the caller
                expects к see — others ignored).
            variant_field: `extras` key holding the variant label.
            time_of_day: optional filter `extras["context"]["time_of_day"]`
                — score only same-time-of-day past actions.
            min_history: minimum total closed actions across all
                candidates — below this, return all zeros.

        Returns: `{candidate: mean_score}`. Score > 0 = preferred,
        < 0 = avoid, 0 = no data.

        Per V1 graph_logic.score_action_candidates.
        """
        buckets: dict[str, list[float]] = {c: [] for c in candidates}
        for node in self.nodes:
            if node.scope != "graph":
                continue
            if node.type != "action":
                continue
            if not node.extras.get("closed"):
                continue
            if node.extras.get("action_kind") != action_kind:
                continue
            variant = node.extras.get(variant_field)
            if variant not in buckets:
                continue
            if time_of_day:
                ctx = node.extras.get("context") or {}
                if ctx.get("time_of_day") != time_of_day:
                    continue
            delta = node.extras.get("delta_sync_error")
            if delta is None:
                continue
            try:
                buckets[variant].append(-float(delta))
            except (TypeError, ValueError):
                continue
        total = sum(len(v) for v in buckets.values())
        if total < min_history:
            return {c: 0.0 for c in candidates}
        return {
            c: round(sum(scores) / len(scores), 4) if scores else 0.0
            for c, scores in buckets.items()
        }

    def link_chat_continuation(
        self,
        new_node_id: int,
        chat_types: tuple[str, ...] = (
            "user_message", "baddle_response", "wave_response",
        ),
        window_s: float = 3600.0,
    ) -> int | None:
        """Chain a fresh chat node к the previous turn's last chat node.

        Scans backward for the most recent live node (id < new_node_id)
        whose type is a chat type and — if it falls within `window_s` of
        the new node — adds a `followed_by` edge (prior → new) so the
        conversation reads as a forward-traversable chain. The within-turn
        (user_message → response) edge is created separately by the chat
        path; this links turn N к turn N−1.

        Per V1 graph_logic.link_chat_continuation. Returns the prior node
        id, or None — no prior chat node (root message), the prior node is
        outside the window, or `new_node_id` is invalid.
        """
        new_node = self.get_node(new_node_id)
        if new_node is None:
            return None
        prior_id: int | None = None
        for nid in range(new_node_id - 1, -1, -1):
            node = self.nodes[nid]
            if node.scope == "graph" and node.type in chat_types:
                prior_id = nid
                break
        if prior_id is None:
            return None
        if window_s is not None:
            gap = _iso_gap_seconds(
                self.nodes[prior_id].created_at, new_node.created_at,
            )
            if gap is not None and gap > float(window_s):
                return None
        self.add_edge(prior_id, new_node_id, "followed_by")
        return prior_id

    # ── Similarity retrieval ──────────────────────────────────────────────

    def retrieve_similar(
        self,
        query_embedding: list[float] | np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.5,
        node_types: set[str] | None = None,
        exclude_types: set[str] | None = None,
        exclude_ids: set[int] | None = None,
        scope: str | None = None,
    ) -> list[tuple[int, float]]:
        """Cosine similarity retrieval. Returns (node_id, similarity) sorted desc.

        Excludes deleted nodes implicitly. Default (scope=None) also excludes
        workspace drafts — staged, not committed, so they stay out of RAG
        until commit() flips scope к 'graph'. Pass scope='workspace' to
        query drafts explicitly.
        `exclude_types` blocks specific types (e.g. exclude baddle's own
        outputs from RAG to prevent self-mimicry feedback loops).
        `exclude_ids` blocks specific node ids (e.g. exclude the user's
        just-created message node to prevent self-reference в RAG).
        """
        q = np.asarray(query_embedding, dtype=float)
        results: list[tuple[int, float]] = []
        for node in self.nodes:
            if node.scope == "deleted":
                continue
            if scope is None:
                if node.scope == "workspace":
                    continue
            elif node.scope != scope:
                continue
            if node_types is not None and node.type not in node_types:
                continue
            if exclude_types is not None and node.type in exclude_types:
                continue
            if exclude_ids is not None and node.id in exclude_ids:
                continue
            if node.embedding is None:
                continue
            emb = np.asarray(node.embedding, dtype=float)
            sim = cosine_similarity(q, emb)
            if sim >= min_similarity:
                results.append((node.id, sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    # ── Persistence ──────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": {
                rel: [list(pair) for pair in bucket]
                for rel, bucket in self.edges.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ActionGraph":
        nodes = [Node.from_dict(n) for n in d.get("nodes", [])]
        edges: dict[str, list[tuple[int, int]]] = {}
        for rel, bucket in (d.get("edges") or {}).items():
            edges[rel] = [(int(p[0]), int(p[1])) for p in bucket]
        return cls(nodes=nodes, edges=edges)

    def save(self, path: Path | str) -> None:
        """Atomic JSON write via tmp file + os.replace."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8",
            dir=path.parent, delete=False, suffix=".tmp",
        ) as tmp:
            json.dump(self.to_dict(), tmp, ensure_ascii=False, indent=2)
            tmp_path = tmp.name
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, path: Path | str) -> "ActionGraph":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
