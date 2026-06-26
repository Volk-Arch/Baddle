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
import re
import tempfile
import threading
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


# ── Cosine similarity ─────────────────────────────────────────────────────


_WORD_RE = re.compile(r"[а-яёa-z]+")


def _index_tokens(text: str) -> set[str]:
    """Word tokens of `text` for the inverted index — lowercase, ≥3 chars (the same char-class + lowercasing
    as role_topology._tokens, minus the stopword filter: a lookup only ever queries content words, so storing
    a few stopwords is harmless and keeps this leaf independent of role_topology). The index maps token → ids
    of nodes whose text contains it, turning a word→nodes lookup into O(query words + hits) instead of an
    O(all nodes) scan each turn (F11 «one walk per turn», the cost that bites as the graph grows large)."""
    return {w for w in _WORD_RE.findall((text or "").lower()) if len(w) >= 3}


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
    # Embedder callback — None when graph used standalone (tests / book
    # ingest). When Runtime wires it, a node created WITHOUT an explicit
    # embedding gets a semantic address by construction, so structural nodes
    # (goals / tasks) live in the same associative space as thoughts — the
    # scout seed pool and RAG retrieval both gate on `embedding is not None`.
    # Returns list[float] | None.
    embedder: Any = None  # Callable[[str], list[float]] | None
    # Write lock — the auto-tick daemon (scout/REM add_node) and Flask request
    # handlers (chat/goals/tasks add_node) hit ONE shared graph from different
    # threads. `new_id = len(nodes)` + `append` is not atomic under the GIL, so a
    # concurrent add interleaves → two nodes get the same id AND node.id drifts
    # from its list index, breaking get_node(id) (indexes by position). The lock
    # makes id-assignment + append atomic. compare/repr off so dataclass eq +
    # to_dict don't touch it (Lock isn't serialisable).
    _lock: Any = field(default_factory=threading.Lock, compare=False, repr=False)
    # Inverted index word → {ids of nodes whose text contains it}. Built incrementally in add_node and rebuilt
    # on from_dict / bulk-replace (DERIVED from nodes — not serialised, like the co-occ in-edge mirror). Lets
    # the topology role-match find mate-carriers by lookup, not an O(all nodes) scan every turn. compare/repr
    # off so the dataclass eq + to_dict don't touch it.
    _word_index: dict = field(default_factory=dict, compare=False, repr=False)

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
        alpha, beta = confidence_to_alpha_beta(confidence)
        # Auto-embed — a node born without an explicit embedding still gets a
        # semantic address (goals/tasks become first-class associative-memory
        # citizens; thoughts already pass their embedding so this is a no-op
        # for them). Best-effort: an embedder failure leaves embedding None.
        if embedding is None and self.embedder is not None:
            try:
                embedding = self.embedder(text)
            except Exception:
                embedding = None
        # Auto-stamp first — caller's explicit `extras` + `phases` override.
        # Per § Unifying principle move 2: every node = core-sample by
        # construction.
        merged_extras: dict[str, Any] = {}
        if self.phase_stamper is not None:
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
        # Atomic id-assignment + append — the auto-tick daemon and request
        # threads share this graph; new_id + append must not interleave (else
        # duplicate ids + id≠index). Embedding/stamp above ran outside the lock
        # (they may be slow — don't block the other thread on an encode call).
        with self._lock:
            new_id = len(self.nodes)
            node = Node(
                id=new_id, text=text, type=node_type,
                confidence=round(confidence, 2), alpha=alpha, beta=beta,
                embedding=embedding, topic=topic,
                scope=scope, expires_at=expires_at,
                extras=merged_extras,
            )
            self.nodes.append(node)
            for w in _index_tokens(text):          # keep the word→ids index in step with nodes (atomic)
                self._word_index.setdefault(w, set()).add(new_id)
        return new_id

    def get_node(self, idx: int) -> Node | None:
        if 0 <= idx < len(self.nodes):
            return self.nodes[idx]
        return None

    def committed_nodes(self):
        """Live graph-scope nodes — committed to the graph (`scope == "graph"`), i.e. NOT workspace
        drafts (staged, uncommitted), NOT deleted, NOT archived. The common scan base: most
        `for n in nodes: if n.scope != "graph": continue` loops are exactly this filter spelled
        out inline. One place for the scope semantics (a future store/index hooks here). Yields a
        generator — do NOT mutate node.scope while iterating it (the in-place archive/delete scans
        keep their explicit `for n in self.nodes` loop)."""
        return (n for n in self.nodes if n.scope == "graph")

    def delete_node(self, idx: int) -> bool:
        """Soft-delete → TOMBSTONE: mark scope='deleted' AND free the heavy
        content (embedding ≈20KB + extras), keeping the SLOT so node.id stays ==
        list-index (the invariant the lock guards) and edges (by id) stay intact.
        A deleted node is never recalled — every path gates `scope != 'deleted'` —
        so its embedding/extras are dead weight; clearing them stops the graph
        growing in MEMORY on long sessions (it still grows in slot count). text +
        scalars (id/type/created_at/confidence) kept — cheap, debug-friendly."""
        node = self.get_node(idx)
        if node is None:
            return False
        node.scope = "deleted"
        node.embedding = None
        node.extras = {}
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

    def nodes_with_words(self, words, types=None) -> list[int]:
        """Ids of LIVE nodes (scope='graph') whose text contains ANY of `words`, via the inverted index —
        O(query words + hits), not the O(all nodes) scan it replaces. `types` (optional tuple) filters by
        node.type. Ascending id order — the order the old full scan visited nodes, so callers that cap at N
        keep their result. (Archived/deleted nodes keep their index entries but are filtered out here.)"""
        ids: set[int] = set()
        for w in words:
            ids |= self._word_index.get(w, set())
        out: list[int] = []
        for nid in sorted(ids):
            n = self.get_node(nid)
            if n is None or n.scope != "graph":
                continue
            if types is not None and n.type not in types:
                continue
            out.append(nid)
        return out

    def _rebuild_word_index(self) -> None:
        """Rebuild word→ids from scratch (after from_dict / a bulk `nodes` replace). Derived state — cheaper
        to rebuild once than to persist and risk drift (same principle as the co-occ in-edge mirror)."""
        idx: dict = {}
        for n in self.nodes:
            for w in _index_tokens(getattr(n, "text", "")):
                idx.setdefault(w, set()).add(n.id)
        self._word_index = idx

    # ── Bayesian update ──────────────────────────────────────────────────

    def bayes_update(
        self,
        node_id: int,
        supports: bool,
        strength: float = 1.0,
    ) -> bool:
        """Update the node's Beta(alpha, beta) posterior + sync `confidence` to
        its mean. `confidence` IS the Beta posterior mean alpha/(alpha+beta) — a
        real evidence-accumulating belief, NOT the old γ-blend-toward-target
        (order-dependent + saturating, «Bayesian» in name only). One channel now."""
        node = self.get_node(node_id)
        if node is None:
            return False
        node.alpha, node.beta = beta_update(node.alpha, node.beta, supports, strength)
        node.confidence = round(node.alpha / (node.alpha + node.beta), 3)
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
        self.bayes_update(hypothesis_id, supports, strength=strength)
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
            if (node.extras or {}).get("noise"):
                continue  # noise-flagged input — display-only (kept for the chat
                          # thread), never a recall source (RAG / analogy / etc.)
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
        # Retire legacy signal-event nodes — the dispatcher that produced them
        # is gone (s1-collapse). They are an event-log marker with no semantic
        # content; mark deleted so every scope-gated recall path drops them
        # without a per-type "signal" filter. Indices + edges preserved.
        for n in nodes:
            if n.type == "signal":
                n.scope = "deleted"
        edges: dict[str, list[tuple[int, int]]] = {}
        for rel, bucket in (d.get("edges") or {}).items():
            edges[rel] = [(int(p[0]), int(p[1])) for p in bucket]
        g = cls(nodes=nodes, edges=edges)
        g._rebuild_word_index()                    # derived index — build it for the loaded nodes
        return g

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
