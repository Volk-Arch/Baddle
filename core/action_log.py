"""ActionLog — lightweight capped episodic log of substrate actions.

DECIDED 2026-05-14 (V3 merger plan Phase 3a): a flat capped log,
NOT a full V1 StateGraph. The ActionGraph already IS the thought-DAG (nodes +
branched_from / followed_by edges); substrate evolution is linear (continuous
SDE — each tick follows the previous, a line not a tree). A flat append-log
therefore suffices for episodic recall + Markov transition analysis, and
duplicating the DAG structure would violate feedback_v2_anti_bloat.

Each entry records one significant tick — which action the substrate took,
its phase signature at the time, the substrate context (sync_regime,
pattern_health), and an optional outcome RPE. Capped deque с FIFO eviction
— matches V2's bounded-buffer patterns (PhaseMemory cap 10000,
_posterior_history maxlen 300). Persisted inside the data/baddle.json bundle.

Retrieval:
  - query_similar(probe, metric="circular") — semantic K-NN over the 8-d
    phase signature (circular_similarity — shift-invariant, «same thought»)
  - query_similar(probe, metric="proximity") — time-keyed K-NN
    (phase_proximity — «same moment»; см. time_reverse_experiment.py)
  - action_transitions / most_likely_next — Markov bigrams over the action
    sequence, for policy analysis (поглощает V1's separate policy_analysis).

См. ../../V3 merger plan Phase 3a — Action log item.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

# (similarity math lives in phase_memory; query_similar computes it VECTORISED in place —
# the per-entry function calls were the motor tick's single biggest line item)

DEFAULT_MAX_SIZE = 8000


@dataclass
class ActionLogEntry:
    """One significant-tick record — what the substrate did + its context."""

    tick: int
    ts: float                       # substrate sim-time (loop.ts) — felt-resonance keying
    action: str
    phase_signature: list[float] = field(default_factory=list)
    sync_regime: str = "FLOW"
    pattern_health: float = 1.0
    outcome_rpe: float | None = None
    # Wall-clock epoch of the act — graph nodes carry `created_at`; actions carry this so
    # «что ты делал вчера / по утрам» can date/hour-filter them (sim-time `ts` can't map to
    # a calendar day). 0.0 on pre-stamp / legacy entries → excluded from time-window queries
    # (we honestly don't know when they happened), still visible in recency mode.
    wall_ts: float = 0.0
    # What the act was ABOUT — the explicit subject-naming primitive («paradigm» for
    # «читал «paradigm»», "burnout" for an episode). The process-recall channel
    # (llm_gateway._recent_process_lines) keys on THIS, not on «»-glyphs in the text
    # (the glyph convention was an unnamed protocol two writers had to agree on).
    # "" = internal bookkeeping (respond / intervention:*) — not «what I was doing».
    subject: str = ""
    # The motor command taken at this act (steer, throttle, … the phase_motor DOF values), so the
    # substrate can recall «in a state like this, THIS command survived / crashed» and shift its own
    # exploration toward what held the road — policy from lived experience, not a rule.
    command: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tick": self.tick,
            "ts": self.ts,
            "action": self.action,
            "phase_signature": list(self.phase_signature),
            "sync_regime": self.sync_regime,
            "pattern_health": self.pattern_health,
            "outcome_rpe": self.outcome_rpe,
            "wall_ts": self.wall_ts,
            "subject": self.subject,
            "command": list(self.command),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ActionLogEntry":
        rpe = d.get("outcome_rpe")
        return cls(
            tick=int(d.get("tick", 0)),
            ts=float(d.get("ts", 0.0)),
            action=str(d.get("action", "")),
            phase_signature=[float(x) for x in d.get("phase_signature", [])],
            sync_regime=str(d.get("sync_regime", "FLOW")),
            pattern_health=float(d.get("pattern_health", 1.0)),
            outcome_rpe=None if rpe is None else float(rpe),
            wall_ts=float(d.get("wall_ts", 0.0)),
            subject=str(d.get("subject", "")),
            command=[float(x) for x in d.get("command", [])],
        )


class ActionLog:
    """Capped episodic log of substrate actions + Markov transition analysis.

    Not a manager / engine — a bounded data structure, sibling of PhaseMemory
    and ActionGraph. Append-only с FIFO eviction at capacity.
    """

    def __init__(self, max_size: int = DEFAULT_MAX_SIZE):
        self.max_size = int(max_size)
        self._entries: deque[ActionLogEntry] = deque(maxlen=self.max_size)
        # incremental K-NN index: per-(action, dim) parallel rows appended on record, pruned
        # lazily as FIFO eviction overtakes them. Entry i's seq = _seq − len(_entries) + i, so
        # the deque itself stays the single source of truth; the buckets only skip the O(n)
        # python gather that cost the motor tick ~5-9ms at capacity.
        self._seq = 0
        self._buckets: dict[tuple[str, int], dict[str, list]] = {}

    def _append(self, entry: "ActionLogEntry") -> None:
        self._entries.append(entry)
        self._seq += 1
        if entry.phase_signature:
            b = self._buckets.setdefault(
                (entry.action, len(entry.phase_signature)),
                {"seq": [], "sig": [], "ent": [], "_arr": None})
            b["seq"].append(self._seq - 1)
            b["sig"].append(entry.phase_signature)
            b["ent"].append(entry)
            b["_arr"] = None                         # invalidate the cached signature matrix (rebuilt lazily)

    def record(
        self,
        tick: int,
        ts: float,
        action: str,
        phase_signature: np.ndarray | list[float] | None = None,
        sync_regime: str = "FLOW",
        pattern_health: float = 1.0,
        outcome_rpe: float | None = None,
        wall_ts: float = 0.0,
        subject: str = "",
        command: "list[float] | None" = None,
        store: bool = True,
    ) -> ActionLogEntry:
        """Build one significant-tick entry (FIFO eviction at capacity).

        store=False builds and returns the entry WITHOUT adding it to the log —
        the caller still gets an object to hold for a one-tick outcome backfill
        (felt-agency is per-tick proprioception), but the episodic log itself
        is spared a redundant near-duplicate. Selective encoding: the substrate
        stores what SURPRISED it, not every tick on a clock (см. _motor_emit)."""
        if phase_signature is None:
            sig: list[float] = []
        else:
            sig = [
                float(x)
                for x in np.asarray(phase_signature, dtype=float).ravel()
            ]
        entry = ActionLogEntry(
            tick=int(tick),
            ts=float(ts),
            action=str(action),
            phase_signature=sig,
            sync_regime=str(sync_regime),
            pattern_health=float(pattern_health),
            outcome_rpe=None if outcome_rpe is None else float(outcome_rpe),
            wall_ts=float(wall_ts),
            subject=str(subject),
            command=[] if command is None else [float(x) for x in command],
        )
        if store:
            self._append(entry)
        return entry

    def query_similar(
        self,
        probe_phases: np.ndarray | list[float],
        k: int = 5,
        exclude_recent: int = 0,
        metric: str = "circular",
        min_similarity: float = 0.0,
        robust: bool = False,
        adaptive: bool = True,
        action: str | None = None,
        exclude_action: str | None = None,
    ) -> list[tuple[int, float, ActionLogEntry]]:
        """Episodic K-NN over entries' phase signature.

        Args:
            probe_phases: phase vector to match against.
            k: max results.
            exclude_recent: skip the newest N entries (avoid recalling
                «just now» — mirrors PhaseMemory.retrieve min_age_seconds).
            metric: "circular" — circular_similarity (semantic, shift-
                invariant); "proximity" — phase_proximity (time-keyed,
                «same moment»). См. module docstring.
            min_similarity: cutoff threshold.
            robust: median + k·MAD cutoff instead of mean + k·σ (for mildly
                bimodal signatures; the strong cluster still can inflate it).
            adaptive: True (default) applies the substrate-relative outlier
                cutoff — right for «rare resonance in noise» (prospective
                brake). Set False for POLICY RECALL, where the goal is «the
                k nearest past situations, weighted by similarity», not
                «outliers past mean+kσ»: when MANY entries are relevant (a
                cluster of past left-turns) an outlier cutoff rejects them
                all. False → plain top-k above `min_similarity`, similarity
                itself discounting the far ones.
            action / exclude_action: keep only / drop entries of one action
                kind. The log holds TWO signature spaces — "drive" keys on
                perception (gaze⊕trend⊕speed⊕loom⊕near⊕path-block), verbal
                acts key on the felt body — so a query must compare like
                with like: shape alone can't tell them apart (audit
                2026-07-02, verbal↔motor cross-contamination).

        Returns [(index, similarity, entry)] sorted by similarity desc.
        Entries без a phase signature or с a mismatched shape are skipped.
        """
        from .phase_memory import adaptive_resonance_threshold
        probe = np.asarray(probe_phases, dtype=float)
        if probe.size == 0:
            return []
        horizon = max(0, len(self._entries) - int(exclude_recent))
        # bucket gather → ONE vectorised similarity pass. The per-entry python loop with a
        # sim-fn call each cost the motor tick ~7ms at 600 drive entries and ~9ms toward the
        # 8000 capacity; the buckets hand back exactly the same rows, the math is the same
        # |mean e^{iΔ}| / mean cos Δ — just stacked.
        n_dim = int(probe.size)
        base = self._seq - len(self._entries)
        limit_seq = base + horizon
        rows_seq: list[int] = []
        rows_ent: list[ActionLogEntry] = []
        arrs: list[np.ndarray] = []
        for (act, dim), b in self._buckets.items():
            if dim != n_dim:
                continue
            if action is not None and act != action:
                continue
            if exclude_action is not None and act == exclude_action:
                continue
            seqs = b["seq"]
            drop = 0                                     # lazy prune of FIFO-evicted rows
            while drop < len(seqs) and seqs[drop] < base:
                drop += 1
            if drop:
                del b["seq"][:drop]; del b["sig"][:drop]; del b["ent"][:drop]
                b["_arr"] = None
            if not b["seq"]:
                continue
            # cached signature MATRIX per bucket — the py-list→np.array marshalling (~47% of the motor
            # tick at capacity, parsing ~8000×6 py-floats) ran EVERY query; now it's rebuilt only when
            # the bucket changed (append / prune), and the hot path reuses the array (memcpy concat).
            if b.get("_arr") is None:
                b["_arr"] = np.asarray(b["sig"], dtype=float)
            rows_seq.extend(b["seq"]); rows_ent.extend(b["ent"]); arrs.append(b["_arr"])
        if not rows_seq:
            return []
        seq_a = np.asarray(rows_seq)
        keep = seq_a < limit_seq
        if not keep.any():
            return []
        sig_all = arrs[0] if len(arrs) == 1 else np.concatenate(arrs, axis=0)
        diff = sig_all - probe[None, :]                  # compare against all, mask the 1-D sims (cheaper
        if metric == "proximity":                        # than a 2-D fancy-index copy of sig_all[keep])
            sims_full = np.cos(diff).mean(axis=1)
        else:
            sims_full = np.abs(np.exp(1j * diff).mean(axis=1))
        sims_v = sims_full[keep]
        kept_idx = (seq_a[keep] - base).tolist()
        kept_ent = [e for e, k in zip(rows_ent, keep) if k]
        candidates: list[tuple[int, float, ActionLogEntry]] = [
            (i, float(sv), e) for i, sv, e in zip(kept_idx, sims_v, kept_ent)
        ]

        # Substrate-relative cutoff — adaptive `mean + 2σ` outlier criterion;
        # `min_similarity` is a hard floor adaptive can only raise. For policy
        # recall (adaptive=False) skip it: top-k weighted by similarity, no
        # outlier gate (a cluster of relevant matches must NOT be rejected).
        sims = np.array([c[1] for c in candidates], dtype=float)
        effective_min = (
            adaptive_resonance_threshold(sims, hard_floor=float(min_similarity), robust=robust)
            if adaptive else float(min_similarity)
        )
        results = [
            (idx, sim, entry) for (idx, sim, entry) in candidates
            if sim >= effective_min
        ]
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]

    def action_transitions(self) -> dict[str, dict[str, int]]:
        """Markov bigram counts — transitions[from_action][to_action] = count.

        Built from the consecutive-entry action sequence. Policy analysis
        primitive — «after a novelty kick, what does the substrate do next?»
        """
        transitions: dict[str, dict[str, int]] = {}
        prev: str | None = None
        for entry in self._entries:
            if prev is not None:
                bucket = transitions.setdefault(prev, {})
                bucket[entry.action] = bucket.get(entry.action, 0) + 1
            prev = entry.action
        return transitions

    def most_likely_next(self, action: str) -> str | None:
        """Most frequent action observed immediately after `action`.

        Returns None if `action` never appears (or only as the last entry).
        Ties broken by first-seen order (dict insertion order).
        """
        bucket = self.action_transitions().get(action)
        if not bucket:
            return None
        return max(bucket.items(), key=lambda kv: kv[1])[0]

    def recent(self, limit: int = 20) -> list[ActionLogEntry]:
        """Newest-first slice of up to `limit` entries."""
        if limit <= 0:
            return []
        return list(self._entries)[-limit:][::-1]

    def entry_near(self, target_wall_ts: float) -> "ActionLogEntry | None":
        """The dated entry whose wall-clock stamp is closest to `target_wall_ts` — «who
        was I ~then», the addressing the upper rungs of the self-comparison ladder need.
        Skips unstamped legacy entries (wall_ts 0 — we honestly don't know when they
        happened). None on an empty / fully-unstamped log; the caller decides whether the
        nearest match is close enough in time to be meaningful."""
        best = None
        best_d = None
        for e in self._entries:
            if e.wall_ts <= 0.0:
                continue
            d = abs(e.wall_ts - target_wall_ts)
            if best_d is None or d < best_d:
                best, best_d = e, d
        return best

    def clear(self) -> None:
        # wipe the bucket index too — it is the source `query_similar` reads, so
        # clearing only `_entries` left stale rows answering queries after a reset.
        self._entries.clear()
        self._buckets.clear()
        self._seq = 0

    def __len__(self) -> int:
        return len(self._entries)

    def to_dict(self) -> dict:
        return {
            "max_size": self.max_size,
            "entries": [e.to_dict() for e in self._entries],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ActionLog":
        max_size = int(d.get("max_size", DEFAULT_MAX_SIZE))
        instance = cls(max_size=max_size)
        for entry_d in d.get("entries", []):
            instance._append(ActionLogEntry.from_dict(entry_d))   # keeps the K-NN buckets in sync
        return instance
