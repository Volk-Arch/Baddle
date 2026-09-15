"""PhaseMemory — the hippocampal store of phase snapshots (phases, ts, context, weight), content-addressable by
circular similarity |⟨e^{i(a−b)}⟩| (1 = aligned mod 2π, 0 = uniformly spread differences).

A repeating pattern merges into its snapshot (circular weighted mean, weight += 1) instead of adding one; the night
(`rem_downscale`) scales weights down and drops what fell below the floor, so there is no size cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


# Below this many candidates the adaptive bar (`adaptive_resonance_threshold`) is too noisy to trust.
_ADAPTIVE_MIN_SAMPLES: int = 10

# Felt time: the snapshots are the pacemaker's marks; felt length = their count against the baseline rate
# (read by the language's recall-distance tag, «по ощущению давно / недавно»).
_FELT_MIN_MARKS: int = 12               # baseline needs this many before felt-time means anything
_FELT_RECENT_WINDOW_TS: float = 900.0   # «recent» stretch in substrate ts

# Encoding granularity follows ACh (Hasselmo's encoding↔retrieval gate): the merge bar sets how densely distinct
# marks are laid — high ACh raises it (more marks), low ACh lowers it (sparser). ACh baseline 0.5.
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
    """Substrate-relative cutoff: an outlier criterion over the candidate sims, never below `hard_floor`.

    `robust=False` — `mean + sigma_k·σ` (broad noise with a few resonant outliers; sigma_k = 2 ≈ 97.5%).
    `robust=True` — `median + sigma_k·MAD`, for bimodal sims where a strong-match cluster drags the mean up.
    `lower_tail=True` — `center − sigma_k·spread`, outlier-LOW detection; no floor applied.
    Under `min_samples` candidates: `hard_floor`, or −inf with `lower_tail` (nothing fires).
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
    """Circular similarity |⟨e^{i(a−b)}⟩| ∈ [0, 1] — the Kuramoto order parameter of `a − b`: 1 = aligned mod 2π,
    0 = uniformly spread differences. 0 for mismatched shapes or empty input."""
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
    """Phase closeness mean(cos(a − b)) ∈ [−1, 1]; +1 when the phases coincide channel-wise.

    Unlike the shift-invariant `circular_similarity` it separates distant moments — for time-keyed retrieval on
    the timewave channels («same moment» high, «morning vs night» low). `weights` — per-channel weights,
    `Σ wᵢ·cos(Δᵢ) / Σ wᵢ`; None, a wrong shape or a zero sum → the equal-weight mean.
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
    """Weighted mean on the unit circle (no linear-average bleed across the 2π wrap)."""
    total = w_a + w_b
    cos_m = (w_a * np.cos(a) + w_b * np.cos(b)) / total
    sin_m = (w_a * np.sin(a) + w_b * np.sin(b)) / total
    return np.arctan2(sin_m, cos_m) % (2 * np.pi)


class PhaseMemory:
    """Snapshot store: superposition on add, circular-similarity retrieval.

    A pattern at sim ≥ the merge bar merges into the best snapshot of the same shape and the same `context.text`
    (both empty counts as the same): phases blend by circular weighted mean, weight += 1, ts refreshed; otherwise
    it is appended. Weight is what a snapshot lives on — merges and recalls add to it, the night takes it down.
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
        """The snapshots of one phase shape — a merge or a read never crosses shapes, and the store holds several
        kinds at once. Rebuilt whenever the store's length moved underneath it (clear, from_dict, direct mutation),
        so no caller has to know the index exists."""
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
        """Merge into a similar snapshot or append a new one (see the class); `ach` shifts the merge bar.

        `merge=False` always appends — the audio path: circular similarity on cochlear phases is shift-invariant
        and amplitude-blind and would fold two different sounds into one."""
        phases = np.asarray(phases, dtype=float).copy()
        ctx = dict(context or {})
        ts_f = float(ts)
        new_text = str(ctx.get("text", "")).strip()

        # Merge only with the same text: untexted noise consolidates, a text anchor is not inflated by noise,
        # distinct texts stay distinct.
        if merge:
            best_snap, best_sim = None, -1.0
            # сходство — одним матричным проходом по снимкам той же формы; при равенстве берётся первый
            elig = [s for s in self._shape_group(phases.shape)
                    if str((s.context or {}).get("text", "")).strip() == new_text]
            if elig:
                sims = self._similarities(phases, elig)
                j = int(np.argmax(sims))
                best_snap, best_sim = elig[j], float(sims[j])

            # ACh shifts the merge bar (`_ENCODE_ACH_GAIN`), held within [0.70, 0.97]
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
                # newer non-text context fields overwrite; the text never changes by merge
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
        """`circular_similarity(q, p)` для каждого снимка одной формы — одним матричным проходом (наблюдатель
        спрашивает гиппокамп на каждом миге)."""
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
        """Circular-similarity retrieval → up to `top_k` (sim, snap), by descending sim.

        The cutoff is `max(min_similarity, mean + 2σ over the candidates)`. `min_age_seconds` with `now` skips
        snapshots newer than that. `replay_boost` is added to each returned snapshot's weight (Hebbian replay);
        0 disables it.
        """
        if not self._snapshots:
            return []
        q = np.asarray(query_phases, dtype=float)
        if q.size == 0:
            return []

        # score every shape-matching candidate first — the adaptive bar needs the whole distribution
        group = self._shape_group(q.shape)
        if min_age_seconds is not None and now is not None:
            group = [s for s in group if now - s.ts >= min_age_seconds]
        if not group:
            return []
        sims = self._similarities(q, group)

        effective_min = adaptive_resonance_threshold(sims, hard_floor=float(min_similarity))

        hits = [(float(s), snap) for s, snap in zip(sims, group) if s >= effective_min]
        hits.sort(key=lambda x: x[0], reverse=True)
        hits = hits[:top_k]

        # Hebbian replay: a recall strengthens what it recalled, so what is used survives the night
        if replay_boost > 0.0:
            for _, snap in hits:
                snap.weight += float(replay_boost)

        return hits

    def rem_downscale(self, factor: float = 0.7, floor: float = 0.6) -> int:
        """Night downscale (Tononi SHY) by the house's one night law, `core.primitives.downscaled` (deeper decays
        slower): a snapshot below `floor` atrophies — the re-met survive, the met-once sink, and the store settles at
        the density re-encounter sustains. Returns how many snapshots atrophied."""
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
