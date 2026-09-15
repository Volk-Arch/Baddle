"""PhaseMemory — the hippocampal store of phase snapshots, content-addressable by circular
similarity.

Each snapshot: (phases, ts, context, weight). Retrieval via circular similarity =
|⟨e^i·(a-b)⟩| — Kuramoto order parameter of phase differences. 1.0 = phases perfectly
aligned mod 2π, 0.0 = uniformly distributed differences.

Superposition on add: if incoming phases match an existing snapshot above
`merge_threshold`, phases get circular-weighted-mean blended and weight
incremented — a repeating stimulus reinforces one attractor instead of multiplying
entries. Weight is what survives the night: `rem_downscale` scales every snapshot down
and lets the ones met only once die (Tononi SHY), so the store settles at whatever
density re-encounter sustains — there is no size cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


# Adaptive threshold constant. Structural — `mean + 2σ` is the canonical
# outlier criterion (≈97.5% below in a Gaussian); below 10 samples the
# statistics are too noisy к trust, so the adaptive raise gates on size.
_ADAPTIVE_MIN_SAMPLES: int = 10

# Felt-time (subjective duration) — «marks» are the episodic snapshots; felt
# length = their count vs the baseline rate (pacemaker-accumulator / striatal
# interval timing). Consumed by the language's recall-distance tag («по
# ощущению давно / недавно»).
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
    outlier-LOW detection (a step notably shorter than the organ's own). Returns
    −inf when under-sampled so nothing fires; the absolute floor is the caller's
    separate check.

    One primitive, applied wherever resonance candidates need filtering —
    recall, the belief core's neighbours, the ear's sound memory, the affect lines.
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
    """Circular similarity = |⟨e^i·(a-b)⟩| ∈ [0, 1].

    1.0 = perfectly aligned phase pattern (all differences ≡ 0 mod 2π).
    0.0 = phase differences uniformly distributed (no coherence).

    Equivalent к Kuramoto order parameter computed on `a - b`. Respects
    phase periodicity (φ и φ+2π yield identical similarity).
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

    См. scripts/time_reverse_experiment.py — empirical justification (V3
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
    """Snapshot store с superposition-on-add + circular-similarity retrieval.

    Add semantics: similar incoming pattern (sim >= merge_threshold) merges
    into existing entry — phases blend via circular weighted mean, weight
    +=1, ts refreshed. Dissimilar pattern appends new entry. Если оба snap
    имеют непустой `context.text` и они различны — merging blocked
    (semantic collision protection: same phases by accident ≠ same memory).

    No size cap: weight is what a snapshot lives on — merges and recalls add
    to it, the night (`rem_downscale`) scales it down and drops what fell
    below the floor. Repeated patterns accumulate weight → survive naturally.
    """

    def __init__(
        self,
        merge_threshold: float = 0.85,
    ):
        self.merge_threshold = float(merge_threshold)
        self._snapshots: list[PhaseSnapshot] = []
        self._groups: "dict | None" = None      # phase shape → snapshots of that shape (see _shape_group)
        self._groups_n = -1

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
            # ⊙ 09-15: право на слияние — ТОТ ЖЕ текст (оба без текста или один и тот же: два прежних условия суть одно
            #   равенство), сходство — одним матричным проходом по снимкам той же формы (`_similarities`); первый
            #   наибольший, как у прежнего цикла
            elig = [s for s in self._shape_group(phases.shape)
                    if str((s.context or {}).get("text", "")).strip() == new_text]
            if elig:
                sims = self._similarities(phases, elig)
                j = int(np.argmax(sims))
                best_snap, best_sim = elig[j], float(sims[j])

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

    @staticmethod
    def _similarities(q: np.ndarray, snaps: list) -> np.ndarray:
        """`circular_similarity(q, p)` = |⟨e^{i(q − p)}⟩| для каждого снимка одной формы — одним матричным проходом
        (09-15): наблюдатель спрашивает гиппокамп на каждом миге, и питоновский цикл по снимкам делал цену мига растущей
        со сроком жизни."""
        P = np.stack([np.asarray(s.phases, dtype=float).ravel() for s in snaps])
        return np.abs(np.exp(-1j * P) @ np.exp(1j * np.asarray(q, dtype=float).ravel())) / float(P.shape[1])

    def retrieve(
        self,
        query_phases: np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.7,
        min_age_seconds: float | None = None,
        now: float | None = None,
        replay_boost: float = 0.1,
    ) -> list[tuple[float, PhaseSnapshot]]:
        """Circular-similarity retrieval. Returns sorted (sim, snap) desc.

        Args:
            query_phases: current phase vector.
            top_k: max results.
            min_similarity: hard floor (circular_similarity range [0, 1]). The
                effective cutoff is `max(min_similarity, mean+2σ over candidates)`
                — the substrate-relative outlier criterion can only raise it.
            min_age_seconds: skip snapshots newer than this.
            now: timestamp для age filter.
            replay_boost: weight bump applied к each returned snapshot —
                Hebbian replay: a recalled memory strengthens, so what is
                recalled survives the night. Set 0.0 to disable.
        """
        if not self._snapshots:
            return []
        q = np.asarray(query_phases, dtype=float)
        if q.size == 0:
            return []

        # Pass 1 — score every shape-matching candidate (no similarity filter yet — adaptive threshold needs the full
        # distribution), in store order, one matrix pass (`_similarities`).
        group = self._shape_group(q.shape)
        if min_age_seconds is not None and now is not None:
            group = [s for s in group if now - s.ts >= min_age_seconds]
        if not group:
            return []
        sims = self._similarities(q, group)

        # Adaptive floor via shared `adaptive_resonance_threshold` primitive
        # (substrate-relative outlier criterion, mean + 2σ over the candidates).
        effective_min = adaptive_resonance_threshold(sims, hard_floor=float(min_similarity))

        hits = [(float(s), snap) for s, snap in zip(sims, group) if s >= effective_min]
        hits.sort(key=lambda x: x[0], reverse=True)
        hits = hits[:top_k]

        # Hebbian replay — a recall strengthens the recalled snapshot.
        # Weight is what the night's downscale judges: retrieved memories
        # accumulate weight relative к stale-and-forgotten ones, mirroring
        # consolidation-by-use в biological hippocampus.
        if replay_boost > 0.0:
            for _, snap in hits:
                snap.weight += float(replay_boost)

        return hits

    def rem_downscale(self, factor: float = 0.7, floor: float = 0.6) -> int:
        """REM synaptic homeostasis for the snapshot store (Tononi SHY; Igor «ночью связи ослабевают при
        сне») — the ONE night law of the house (`core.primitives.downscaled`, deeper decays slower; 09-16:
        it was a plain factor here while the core and the ear read depth — two laws under one name).
        What was RE-MET survives, what was met once sinks.

        ⊙⊙⊙ Why this had to exist (Igor 07-29): «память каждые пару метров кажется излишней — если за
        это время ничего не происходит, зачем это помнить; оно должно умирать, не подкреплённое
        выбросами ощущений или событий». Measured on the driven route: HALF the trace is snapshots
        met exactly once and never again, and dropping them costs 2 points of localisation (79% →
        77% within 10 m at 525 → 271 snapshots). So the honest bound is not a budget number at all
        — it is letting the unreinforced die, and the trace then settles at whatever density
        re-encounter sustains.

        Returns how many snapshots atrophied."""
        if not self._snapshots:
            return 0
        from core.primitives import downscaled
        keep, gone = [], 0
        for s in self._snapshots:
            s.weight = downscaled(s.weight, factor, floor)
            if s.weight < float(floor):
                self._untrack(s)
                gone += 1
            else:
                keep.append(s)
        self._snapshots = keep
        self._groups, self._groups_n = None, -1      # индекс пересобрать лениво — длина изменилась
        return gone

    def clear(self) -> None:
        self._snapshots.clear()
        self._groups, self._groups_n = None, -1

    def mass(self) -> float:
        """Сумма весов снимков — доля гиппокампа в давлении сна."""
        return float(sum(float(s.weight) for s in self._snapshots))

    def __len__(self) -> int:
        return len(self._snapshots)

    def marks_between(self, t0: float, t1: float) -> int:
        """Count episodic marks (snapshots) with ts in [t0, t1] — the
        pacemaker-accumulator's pulses. Felt duration reads from these (their
        density follows novelty), not the wall-clock."""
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
        instance = cls(merge_threshold=float(d["merge_threshold"]))
        for s_d in d["snapshots"]:
            instance._snapshots.append(PhaseSnapshot(
                phases=np.asarray(s_d["phases"], dtype=float),
                ts=float(s_d["ts"]),
                context=dict(s_d["context"]),
                weight=float(s_d["weight"]),
            ))
        return instance
