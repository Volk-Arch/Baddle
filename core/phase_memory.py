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
    """Snapshot store: superposition on add, read by circular similarity.

    A pattern at sim ≥ the merge bar merges into the best snapshot of the same shape and the same `context.text`
    (both empty counts as the same): phases blend by circular weighted mean, weight += 1, ts refreshed; otherwise
    it is appended. Weight is what a snapshot lives on — merges add to it, the night takes it down.
    """

    def __init__(
        self,
        merge_threshold: float = 0.85,
    ):
        self.merge_threshold = float(merge_threshold)
        self._snapshots: list[PhaseSnapshot] = []
        self._groups: "dict | None" = None      # phase shape → snapshots of that shape (see group)
        self._groups_n = -1
        self._z: dict = {}                      # phase shape → (фазоры группы, сколько строк занято) — см. `_rows`

    def group(self, shape) -> list:
        """The snapshots of one phase shape — a merge or a read never crosses shapes, and the store holds several
        kinds at once. Rebuilt whenever the store's length moved underneath it (clear, from_dict, direct mutation),
        so no caller has to know the index exists."""
        if self._groups is None or self._groups_n != len(self._snapshots):
            g: dict = {}
            for s in self._snapshots:
                g.setdefault(s.phases.shape, []).append(s)
            self._groups, self._groups_n = g, len(self._snapshots)
        return self._groups.get(shape, [])

    def _rows(self, shape) -> np.ndarray:
        """Фазоры снимков одной формы, e^{−iφ} строкой на снимок, — производное от самих снимков: чтение группы
        становится одним произведением, и ни один читатель не собирает матрицу заново на каждый вызов. Буфер растёт
        удвоением ёмкости (как у `core.belief.Belief`), в связке не хранится и поднимается с первого чтения; когда
        группа сдвинулась под ним (ночь, очистка, загрузка), считается снова."""
        g = self.group(shape)
        buf, k = self._z.get(shape, (None, 0))
        if buf is None or k != len(g):
            n = len(g)
            buf = np.zeros((max(8, 2 * n), int(np.prod(shape)) if n else 1), dtype=np.complex128)
            if n:
                buf[:n] = np.exp(-1j * np.stack([np.asarray(s.phases, dtype=float).ravel() for s in g]))
            self._z[shape] = (buf, n)
            k = n
        return buf[:k]

    def resonance(self, q, keep=None) -> "tuple[list, np.ndarray]":
        """Что откликается на `q` — одно чтение вместилища на весь дом: снимки той же формы (свой отбор читателя —
        `keep`) и их сходство (`circular_similarity`) одним произведением по фазорам. Порядок — порядок хранения;
        бар и что делать с откликом — у читателя. → ([снимки], [сходства])."""
        q = np.asarray(q, dtype=float).ravel()
        g = self.group(q.shape)
        idx = None if keep is None else [i for i, s in enumerate(g) if keep(s)]
        snaps = g if idx is None else [g[i] for i in idx]
        if not snaps:
            return [], np.zeros(0, dtype=float)
        # одно произведение по всей группе, отбор — по готовому отклику: копия отобранных строк стоила вдесятеро больше самого
        #   произведения (слияние памятного кадра — под замком ядра, мерено 09-30: 17 мс при 5 тыс. снимков)
        sims = np.abs(self._rows(q.shape) @ np.exp(1j * q)) / float(q.size)
        return snaps, sims if idx is None else sims[idx]

    def _track(self, snap: PhaseSnapshot) -> None:
        if self._groups is not None:
            self._groups.setdefault(snap.phases.shape, []).append(snap)
            self._groups_n = len(self._snapshots)
        buf, k = self._z.get(snap.phases.shape, (None, 0))
        if buf is not None:                      # новая строка дописывается в буфер, а не пересчитывает группу
            if k >= buf.shape[0]:
                buf = np.vstack([buf, np.zeros_like(buf)])
            buf[k] = np.exp(-1j * np.asarray(snap.phases, dtype=float).ravel())
            self._z[snap.phases.shape] = (buf, k + 1)

    def _untrack(self, snap: PhaseSnapshot) -> None:
        self._z.pop(snap.phases.shape, None)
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
    ) -> None:
        """Merge into a similar snapshot or append a new one (see the class).

        `merge=False` always appends — the audio path: circular similarity on cochlear phases is shift-invariant
        and amplitude-blind and would fold two different sounds into one."""
        phases = np.asarray(phases, dtype=float).copy()
        ctx = dict(context or {})
        ts_f = float(ts)
        new_text = str(ctx.get("text", "")).strip()

        # Merge only with the same text: untexted noise consolidates, a text anchor is not inflated by noise,
        # distinct texts stay distinct.
        if merge:
            # кандидаты — тем же чтением, что у всех: своя форма ⊕ тот же текст; при равенстве берётся первый
            cand, sims = self.resonance(
                phases, keep=lambda s: str((s.context or {}).get("text", "")).strip() == new_text)
            if len(cand) and float(sims.max()) >= self.merge_threshold:
                old = cand[int(np.argmax(sims))]
                old.phases = _circular_weighted_mean(
                    old.phases, phases, old.weight, 1.0,
                )
                old.weight += 1.0
                old.ts = ts_f
                # newer non-text context fields overwrite; the text never changes by merge
                for k, v in ctx.items():
                    if k != "text":
                        old.context[k] = v
                # фазоры — производное: слитая строка переписывается на месте, как и сами фазы
                g = self.group(old.phases.shape)
                buf, n = self._z.get(old.phases.shape, (None, 0))
                j = next((i for i, s in enumerate(g) if s is old), None)    # по тождеству: снимок — не значение
                if buf is not None and n == len(g) and j is not None:
                    buf[j] = np.exp(-1j * np.asarray(old.phases, dtype=float).ravel())
                return

        snap = PhaseSnapshot(
            phases=phases, ts=ts_f, context=ctx, weight=1.0,
        )
        self._snapshots.append(snap)
        self._track(snap)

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
