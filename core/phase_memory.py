"""PhaseMemory — Hopfield-style content-addressable phase snapshots.

Each snapshot: (phases, ts, context, weight). Retrieval via V1 circular
similarity = |⟨e^i·(a-b)⟩| — Kuramoto order parameter of phase differences.
1.0 = phases perfectly aligned mod 2π, 0.0 = uniformly distributed differences.

Superposition on add: if incoming phases match an existing snapshot above
`merge_threshold`, phases get circular-weighted-mean blended and weight
incremented. Eviction prefers lowest-weight entries (least-reinforced
patterns drop first). Repeating stimulus reinforces a single attractor
instead of multiplying entries — memory bounded не linearly с experience.

См. ../../docs/target-architecture.md § Layer 1 View B,
v1/src/wave_engine/memory.py:circular_similarity (lines 105-111).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


# Adaptive threshold constants. Structural — `mean + 2σ` is the canonical
# outlier criterion (≈97.5% below in a Gaussian); below 10 samples the
# statistics are too noisy к trust, so the adaptive raise gates on size.
# The sigma multiplier is the BASE — substrate-aware callers modulate it
# via `confidence` (chem[1] / 5HT axis): high confidence relaxes the bar
# (smelly recall, далёкие ассоциации); low tightens it.
_ADAPTIVE_MIN_SAMPLES: int = 10
_ADAPTIVE_SIGMA_K_BASE: float = 2.0

# Felt-time (subjective duration) — «marks» are the episodic snapshots; felt
# length = their count vs the baseline rate (pacemaker-accumulator / striatal
# interval timing). Consumed by state_snapshot._felt_time (recent stretch) + the
# recall-distance tag in llm_gateway («по ощущению давно / недавно»).
_FELT_MIN_MARKS: int = 12               # baseline needs this many before felt-time means anything
_FELT_RECENT_WINDOW_TS: float = 900.0   # «recent» stretch in substrate ts

# Encoding GRANULARITY follows ACh — the Hasselmo encoding↔retrieval gate. The merge
# bar (how similar before two states fold into ONE memory) is the real determinant of
# how densely the substrate lays distinct marks (the wave-observer's ENCODE_SIM_BAR
# sits ABOVE it = a cheap perf pre-filter, not the granularity). High ACh = encoding /
# learning mode → RAISE the bar → merge less → more distinct marks (denser episodic
# encoding); low ACh = retrieval / consolidation → merge more → sparser. The chem that
# says «encode now» sets how finely. ACh baseline = 0.5 (chem max-entropy, как NE_BASELINE).
_ENCODE_ACH_GAIN: float = 0.15

# Hippocampus → neocortex consolidation. Per biology: a snap that has been
# replayed enough times has transferred its content к semantic graph (через
# replay-driven confidence boost — wired в core.wave_replay). Such a snap
# is «consolidated» — eligible for release от hippocampus when capacity
# pressure forces eviction. Threshold ≥ 3 replays approximates biological
# multi-session consolidation (early sleep cycles strengthen recent
# episodes; after a few cycles content settles в cortex).
CONSOLIDATION_REPLAY_THRESHOLD: int = 3


@dataclass
class PhaseSnapshot:
    """One stored phase pattern + temporal + contextual metadata."""
    phases: np.ndarray
    ts: float
    context: dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0


def adaptive_resonance_threshold(
    sims: np.ndarray,
    sigma_k: float = 2.0,
    min_samples: int = _ADAPTIVE_MIN_SAMPLES,
    hard_floor: float = 0.0,
    robust: bool = False,
    lower_tail: bool = False,
) -> float:
    """Substrate-relative cutoff via outlier criterion on candidate sims.

    Returns `hard_floor` if fewer than `min_samples` candidates (statistics
    too noisy к trust).

    Two modes:
      `robust=False` (default) — `mean + sigma_k · σ`. Best for unimodal
        distributions (broad noise + few resonant outliers — the canonical
        recall case). sigma_k=2.0 ≈ 97.5% outlier criterion.
      `robust=True` — `median + sigma_k · MAD` (median absolute deviation).
        Necessary для BIMODAL distributions where a strong-match cluster
        inflates the mean past 1.0 → threshold blows past max → 0 hits.
        Median не shifts с outlier cluster; MAD captures spread without
        being dominated by it. Use для state-resonance probes where
        current substrate state often matches multiple past snaps strongly.

    `lower_tail=True` flips к the NEGATIVE tail (`center − sigma_k·spread`) для
    outlier-LOW detection (e.g. prospective-RPE «this felt-config tended к go
    badly» fires the hub BEFORE acting). Returns −inf when under-sampled so
    nothing fires; the absolute floor is the caller's separate check.

    Callers aware of substrate's chem state pass a modulated sigma_k (e.g.
    `2.0 · (1.5 − chem[1])` so high 5HT relaxes the bar, low tightens).

    Used by `PhaseMemory.retrieve` (default mode), `wave_bridge.query_*`,
    `action_log.query_similar`, `state_resonance_lines` (robust mode) —
    one primitive, applied wherever resonance candidates need filtering.
    """
    arr = np.asarray(sims, dtype=float)
    if arr.size < min_samples:
        return float("-inf") if lower_tail else float(hard_floor)
    if robust:
        center = float(np.median(arr))
        spread = float(np.median(np.abs(arr - center)))
    else:
        center = float(arr.mean())
        spread = float(arr.std())
    if lower_tail:
        return center - sigma_k * spread
    return float(max(hard_floor, center + sigma_k * spread))


def circular_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """V1 circular similarity = |⟨e^i·(a-b)⟩| ∈ [0, 1].

    1.0 = perfectly aligned phase pattern (all differences ≡ 0 mod 2π).
    0.0 = phase differences uniformly distributed (no coherence).

    Equivalent к Kuramoto order parameter computed on `a - b`. Respects
    phase periodicity (φ и φ+2π yield identical similarity).

    См. v1/src/wave_engine/memory.py:circular_similarity.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape or a_arr.size == 0:
        return 0.0
    diff = a_arr - b_arr
    return float(np.abs(np.exp(1j * diff).mean()))


def phase_proximity(
    a: np.ndarray,
    b: np.ndarray,
    weights: "np.ndarray | list[float] | None" = None,
) -> float:
    """Phase-closeness metric = mean(cos(a − b)) ∈ [−1, 1].

    Peaks at +1 when phases coincide channel-wise (Δ → 0 per channel —
    the moments are genuinely close). Unlike `circular_similarity` =
    |⟨e^iΔ⟩|, which is shift-invariant (it measures coherence of the
    difference vector, not closeness of the moments) — two distant moments
    match if their Δ-vector is uniform.

    Use for time-keyed retrieval — timewave channels (circadian / ultradian
    / infradian) where «same moment» must score high and «morning vs night»
    must score low / negative. For semantic 8-d snapshots keep
    `circular_similarity` (shift-invariance is meaningful there: «same
    thought, shifted phase»).

    `weights` — optional per-channel weights (same length as the phase
    vectors): the metric becomes `Σ wᵢ·cos(Δᵢ) / Σ wᵢ`. The timewave-source
    uses it to weight circadian / ultradian / infradian unequally —
    ultradian swings fast within the half-hour and must not dominate.
    None / malformed / zero-sum → the equal-weight mean.

    См. tools/time_reverse_experiment.py — empirical justification (V3
    merger plan Phase 3a ⚠-item).
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape or a_arr.size == 0:
        return 0.0
    cos_delta = np.cos(a_arr - b_arr)
    if weights is None:
        return float(cos_delta.mean())
    w = np.asarray(weights, dtype=float)
    total = float(w.sum())
    if w.shape != a_arr.shape or total <= 0:
        return float(cos_delta.mean())  # malformed → equal-weight fallback
    return float((w * cos_delta).sum() / total)


def _circular_weighted_mean(
    a: np.ndarray, b: np.ndarray, w_a: float, w_b: float,
) -> np.ndarray:
    """Weighted mean на unit circle — converts phases to vectors, averages,
    extracts angle. Respects phase periodicity (no naive linear average
    bleed across 2π wrap).
    """
    total = w_a + w_b
    cos_m = (w_a * np.cos(a) + w_b * np.cos(b)) / total
    sin_m = (w_a * np.sin(a) + w_b * np.sin(b)) / total
    return np.arctan2(sin_m, cos_m) % (2 * np.pi)


class PhaseMemory:
    """Bounded snapshot store с superposition-on-add + circular-similarity
    retrieval (V1 math).

    Add semantics: similar incoming pattern (sim >= merge_threshold) merges
    into existing entry — phases blend via circular weighted mean, weight
    +=1, ts refreshed. Dissimilar pattern appends new entry. Если оба snap
    имеют непустой `context.text` и они различны — merging blocked
    (semantic collision protection: same phases by accident ≠ same memory).

    Eviction: lowest-weight first; ties broken by oldest. Repeated patterns
    accumulate weight → resist eviction naturally.
    """

    def __init__(
        self,
        # The store is bounded by what it COSTS, not by how many items it holds. «Days of living, not
        # hours — RAM is cheap here» (Igor 07-25) was 400_000 snapshots, and at the time a snapshot
        # was 8-d text: 3.2M phase values. That is the budget that was actually meant, so it is the
        # one kept here. Counting ITEMS stopped meaning anything once one store began holding 6-d
        # text, 24-d visual and 512-d place⊗object episodes side by side — an episode weighs 64 text
        # snapshots, and half an hour of driving wrote 911 of them (9 MB of a 40 MB bundle) while the
        # item counter read 2 274 of 400 000. In that currency the cap can never engage: the eviction
        # priority below has never once run.
        max_values: int = 3_200_000,
        merge_threshold: float = 0.85,
    ):
        self.max_values = int(max_values)
        self.merge_threshold = float(merge_threshold)
        self._snapshots: list[PhaseSnapshot] = []
        self._groups: "dict | None" = None      # phase shape → snapshots of that shape (see _shape_group)
        self._groups_n = -1
        self._n_values = 0                      # running Σ phases.size (see `_values`)
        self._n_values_len = 0

    def _shape_group(self, shape) -> list:
        """The snapshots a merge could possibly land on — a merge NEVER crosses phase shapes, and
        this store holds several kinds at once: 8-d text, cochlear audio, and (since place⊗object
        binding) 512-d visual episodes. Walking the whole store just to reject on shape made the
        eye's episode write O(store): at 20k snapshots the saccade paid +15 ms/frame, a quarter of
        its budget, in tuple comparisons alone.

        Self-healing: rebuilt whenever the store's length moved underneath it (clear, from_dict, any
        direct mutation), so no caller has to know the index exists."""
        if self._groups is None or self._groups_n != len(self._snapshots):
            g: dict = {}
            for s in self._snapshots:
                g.setdefault(s.phases.shape, []).append(s)
            self._groups, self._groups_n = g, len(self._snapshots)
        return self._groups.get(shape, [])

    def _track(self, snap: PhaseSnapshot) -> None:
        if self._groups is not None:
            self._groups.setdefault(snap.phases.shape, []).append(snap)
            self._groups_n = len(self._snapshots)

    def _untrack(self, snap: PhaseSnapshot) -> None:
        if self._groups is not None:
            g = self._groups.get(snap.phases.shape)
            if g:
                try:
                    g.remove(snap)
                except ValueError:
                    self._groups = None        # lost track — rebuild lazily rather than go stale
            self._groups_n = len(self._snapshots)

    def add(
        self,
        phases: np.ndarray,
        ts: float,
        context: dict[str, Any] | None = None,
        merge: bool = True,
        ach: float | None = None,
    ) -> None:
        """Superpose onto similar existing or append new. См. class docstring.

        `merge=False` always appends a distinct snapshot, skipping the
        circular-similarity merge. The audio path uses this: `circular_similarity`
        on cochlear `encode()` phases is shift-invariant and amplitude-blind, so it
        would falsely fold two different sounds (whistle vs hum ≈0.91 > the 0.85
        bar) into one entry. Audio de-dup is done upstream on the envelope-weighted
        `cochlear_proximity` instead (the correct metric for that store)."""
        phases = np.asarray(phases, dtype=float).copy()
        ctx = dict(context or {})
        ts_f = float(ts)
        new_text = str(ctx.get("text", "")).strip()

        # Find best mergeable snapshot (skipped entirely when merge=False).
        # Merge eligibility:
        #   both untexted (observer noise consolidates) → eligible
        #   both same text (memory reinforcement) → eligible
        #   text vs untexted (preserve anchor от noise inflation) → blocked
        #   different texts (semantic distinct) → blocked
        if merge:
            best_snap, best_sim = None, -1.0
            for snap in self._shape_group(phases.shape):
                old_text = str((snap.context or {}).get("text", "")).strip()
                if bool(old_text) != bool(new_text):
                    continue
                if old_text and new_text and old_text != new_text:
                    continue
                sim = circular_similarity(phases, snap.phases)
                if sim > best_sim:
                    best_sim = sim
                    best_snap = snap

            # ACh modulates the merge bar — the Hasselmo encoding gate sets the
            # encoding granularity (см. _ENCODE_ACH_GAIN). Default (ach=None) = base.
            thr = self.merge_threshold
            if ach is not None:
                thr = min(0.97, max(0.70,
                          self.merge_threshold + (float(ach) - 0.5) * _ENCODE_ACH_GAIN))
            if best_snap is not None and best_sim >= thr:
                old = best_snap
                old.phases = _circular_weighted_mean(
                    old.phases, phases, old.weight, 1.0,
                )
                old.weight += 1.0
                old.ts = ts_f
                # Same-text or both-untexted by merge rule — shallow-overwrite
                # newer non-text fields. Text never changes by merge.
                for k, v in ctx.items():
                    if k != "text":
                        old.context[k] = v
                return

        snap = PhaseSnapshot(
            phases=phases, ts=ts_f, context=ctx, weight=1.0,
        )
        self._snapshots.append(snap)
        self._track(snap)
        self._n_values += int(snap.phases.size)
        self._n_values_len = len(self._snapshots)
        self._evict_to_budget()

    def _values(self) -> int:
        """Σ phase values held. Self-healing exactly like `_shape_group`: `clear`, `from_dict` or any
        direct mutation moves the list's length, and the sum is rebuilt then — no caller has to know
        the running total exists."""
        if self._n_values_len != len(self._snapshots):
            self._n_values = sum(int(s.phases.size) for s in self._snapshots)
            self._n_values_len = len(self._snapshots)
        return self._n_values

    def _evict_to_budget(self) -> None:
        """Release until the store fits its VALUE budget.

        Priority unchanged:
          (1) consolidated snaps first (replay_count ≥ threshold) — content transferred к semantic
              graph already, hippocampus releases по biology. Among consolidated → oldest first
              (longest-released).
          (2) else lowest-weight; ties → oldest. Same as pre-consolidation behaviour for snaps that
              haven't reached the graph yet.
        What changed is only the arithmetic: an arriving 512-d episode displaces as much as it
        actually costs rather than exactly one neighbour, so a heavy modality can no longer quietly
        outgrow a store that a light one is still being measured by.
        ⊙ One O(len) victim scan per release, as before. A big item landing among small ones can
        release several — the scan repeats then, which is the price of never dropping more than the
        overflow.
        """
        while self._values() > self.max_values and len(self._snapshots) > 1:
            consolidated_idxs = [
                i for i, s in enumerate(self._snapshots)
                if int(s.context.get("replay_count", 0))
                >= CONSOLIDATION_REPLAY_THRESHOLD
            ]
            if consolidated_idxs:
                evict_idx = min(
                    consolidated_idxs, key=lambda i: self._snapshots[i].ts,
                )
            else:
                evict_idx = 0
                for i in range(1, len(self._snapshots)):
                    cur = self._snapshots[i]
                    cand = self._snapshots[evict_idx]
                    if cur.weight < cand.weight or (
                        cur.weight == cand.weight and cur.ts < cand.ts
                    ):
                        evict_idx = i
            victim = self._snapshots[evict_idx]
            del self._snapshots[evict_idx]
            self._untrack(victim)
            self._n_values -= int(victim.phases.size)
            self._n_values_len = len(self._snapshots)

    def retrieve(
        self,
        query_phases: np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.7,
        min_age_seconds: float | None = None,
        now: float | None = None,
        adaptive: bool = True,
        confidence: float = 0.5,
        replay_boost: float = 0.1,
    ) -> list[tuple[int, float, PhaseSnapshot]]:
        """V1 circular-similarity retrieval. Returns sorted (idx, sim, snap) desc.

        Args:
            query_phases: current phase vector.
            top_k: max results.
            min_similarity: hard floor (V1 circular_similarity range [0, 1]).
                When `adaptive=True`, the effective cutoff is
                `max(min_similarity, mean+sigma_k·σ over candidates)`, so this
                is the floor — adaptive can only raise it.
            min_age_seconds: skip snapshots newer than this.
            now: timestamp для age filter.
            adaptive: when True (default), raise the cutoff above the
                distribution's own background noise via the canonical
                outlier criterion. Disable for tests / probes that want
                raw similarity ranking.
            confidence: substrate's confidence-in-model ∈ [0, 1] (typically
                chem[1] / 5HT axis). Modulates sigma_k = base · (1.5 −
                confidence). High confidence → looser threshold (smelly
                recall, далёкие ассоциации); low → stricter (only obvious
                resonance). Default 0.5 = neutral, behaviour unchanged
                от substrate-agnostic callers (tests, agnostic probes).
            replay_boost: weight bump applied к each returned snapshot —
                Hebbian replay: a recalled memory strengthens. Frequently
                retrieved snapshots survive eviction; never-recalled fade.
                Set 0.0 to disable.
        """
        if not self._snapshots:
            return []
        q = np.asarray(query_phases, dtype=float)
        if q.size == 0:
            return []

        # Pass 1 — score every shape-matching candidate (no similarity filter
        # yet — adaptive threshold needs the full distribution).
        candidates: list[tuple[int, float, PhaseSnapshot]] = []
        for idx, snap in enumerate(self._snapshots):
            if min_age_seconds is not None and now is not None:
                if now - snap.ts < min_age_seconds:
                    continue
            if snap.phases.shape != q.shape:
                continue
            sim = circular_similarity(q, snap.phases)
            candidates.append((idx, sim, snap))

        if not candidates:
            return []

        # Adaptive floor via shared `adaptive_resonance_threshold` primitive
        # (substrate-relative outlier criterion). sigma_k modulated by 5HT
        # confidence: high → looser threshold (smelly recall), low → stricter.
        effective_min = float(min_similarity)
        if adaptive:
            conf = max(0.0, min(1.0, float(confidence)))
            sigma_k = _ADAPTIVE_SIGMA_K_BASE * (1.5 - conf)
            effective_min = adaptive_resonance_threshold(
                np.array([c[1] for c in candidates], dtype=float),
                sigma_k=sigma_k,
                hard_floor=effective_min,
            )

        hits = [(i, s, snap) for (i, s, snap) in candidates
                if s >= effective_min]
        hits.sort(key=lambda x: x[1], reverse=True)
        hits = hits[:top_k]

        # Hebbian replay — a recall strengthens the recalled snapshot.
        # Weight feeds eviction (lowest evicted first): retrieved memories
        # accumulate weight relative к stale-and-forgotten ones, mirroring
        # consolidation-by-use в biological hippocampus.
        if replay_boost > 0.0:
            for _, _, snap in hits:
                snap.weight += float(replay_boost)

        return hits

    def rem_downscale(self, factor: float = 0.7, floor: float = 0.6) -> int:
        """REM synaptic homeostasis for the snapshot store — the same night `belief_core.rem_downscale`
        gives its basins (Tononi SHY; Igor «ночью связи ослабевают при сне»), with the same constants
        because it is the same statement: what was RE-MET survives, what was met once sinks.

        ⊙⊙⊙ Why this had to exist (Igor 07-29): «память каждые пару метров кажется излишней — если за
        это время ничего не происходит, зачем это помнить; оно должно умирать, не подкреплённое
        выбросами ощущений или событий». The store already accumulates weight on merge and evicts by
        LOWEST WEIGHT — the mechanism was right and had never once run, because the budget is counted
        in phase VALUES (3.2M) and the place trace holds 134k. Measured on the driven route: HALF the
        trace is snapshots met exactly once and never again, and dropping them costs 2 points of
        localisation (79% → 77% within 10 m at 525 → 271 snapshots). So the honest bound is not a
        budget number at all — it is letting the unreinforced die, and the trace then settles at
        whatever density re-encounter sustains.

        Returns how many snapshots atrophied."""
        if not self._snapshots:
            return 0
        keep, gone = [], 0
        for s in self._snapshots:
            s.weight = float(getattr(s, "weight", 1.0)) * float(factor)
            if s.weight < float(floor):
                self._untrack(s)
                self._n_values -= int(s.phases.size)
                gone += 1
            else:
                keep.append(s)
        self._snapshots = keep
        self._groups, self._groups_n = None, -1      # индекс пересобрать лениво — длина изменилась
        return gone

    def clear(self) -> None:
        self._snapshots.clear()
        self._groups, self._groups_n = None, -1

    def __len__(self) -> int:
        return len(self._snapshots)

    def marks_between(self, t0: float, t1: float, exclude_sources: "set | None" = None) -> int:
        """Count episodic marks (snapshots) with ts in [t0, t1] — the
        pacemaker-accumulator's pulses. Felt duration reads from these (their
        density follows novelty), not the wall-clock.

        `exclude_sources` drops marks by `context['source']`. A proactive-voice
        cadence (reach-out / stuck / finding) paces on experience worth SHARING —
        NOT the flood of raw driving-perception frames (source='visual', one per
        surprising frame) that the autonomous ride-target now pours in: unfiltered,
        40 marks pile up in seconds of driving and the cooldown fires the same
        reach-out again and again (Igor 2026-07-05). Felt-time itself still counts
        all marks (driving IS eventful) — only the reach-out cadence excludes them."""
        if exclude_sources:
            return sum(1 for s in self._snapshots
                       if t0 <= s.ts <= t1 and (s.context or {}).get("source") not in exclude_sources)
        return sum(1 for s in self._snapshots if t0 <= s.ts <= t1)

    def mark_rate(self) -> "float | None":
        """Baseline marks/sec over retained history — the pacemaker's resting
        rate. None when under-sampled (felt time can't be judged yet)."""
        if len(self._snapshots) < _FELT_MIN_MARKS:
            return None
        tss = [s.ts for s in self._snapshots]
        span = max(tss) - min(tss)
        return (len(tss) / span) if span > 0 else None

    def to_dict(self) -> dict:
        return {
            "max_values": self.max_values,
            "merge_threshold": self.merge_threshold,
            "snapshots": [
                {
                    "phases": s.phases.tolist(),
                    "ts": s.ts,
                    "context": dict(s.context),
                    "weight": s.weight,
                }
                for s in self._snapshots
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PhaseMemory":
        # A bundle written before the budget changed currency carries `max_size` (an item count) and
        # simply gets the default — the default IS the intent that count was standing in for. An
        # over-budget store isn't cut at load: the next `add` walks it down, so nothing disappears
        # merely for being opened.
        threshold = float(d.get("merge_threshold", 0.85))
        instance = cls(max_values=int(d.get("max_values", 3_200_000)),
                       merge_threshold=threshold)
        for s_d in d.get("snapshots", []):
            instance._snapshots.append(PhaseSnapshot(
                phases=np.asarray(s_d.get("phases", []), dtype=float),
                ts=float(s_d.get("ts", 0.0)),
                context=dict(s_d.get("context", {})),
                weight=float(s_d.get("weight", 1.0)),
            ))
        return instance
