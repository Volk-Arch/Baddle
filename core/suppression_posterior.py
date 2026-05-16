"""SuppressionPosterior — inhibition-kernel-bank posterior (subtractive
paradigm, workstream c.2 в docs/diffusion-paradigm.md).

Replacement для BaddleAxisPosterior. Per docs/fep-subtractive-derivation.md
§ 7.4 sketch + § 2.2 algebra: posterior shape `q(s) ∝ exp(-i(s))` is
realised here as a sum-of-Gaussians inhibition field:

    i(s) = Σ_k weight_k · gaussian(s; centre_k, width)

Each kernel represents a learned «expect к see something here» signal —
when observation arrives at chem-axis position `obs`, either:
- Strengthen nearest existing kernel (если within merge tolerance), OR
- Add fresh kernel at `obs` с initial weight

Compatible read-side API с BaddleAxisPosterior — `.mean`, `.variance`,
`.evidence_count`, `.safe_ci_width()` — so existing projection /
threshold-derivation code continues working до full migration в c.5.

Standalone module — c.2 step 1 (this commit lands the class + tests,
не yet wires into Substrate. make_default_posteriors switchover в next
chunk).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# Defaults — scalar bandwidth per axis. Per-kernel widths can be added
# later если c.7 calibration shows need.
_DEFAULT_KERNEL_WIDTH = 0.20         # σ для each gaussian kernel
_DEFAULT_MAX_KERNELS = 32            # cap K (prune lowest-weight when over)
_DEFAULT_MERGE_K = 0.5               # merge new obs into nearest kernel if
                                     # |centre - obs| < merge_k * width
_INITIAL_PRIOR_WEIGHT = 5.0          # cold-start kernel weight (= ~5 obs equiv)
_FRESH_KERNEL_WEIGHT = 1.0           # weight для newly added kernel
_STRENGTHEN_INCREMENT = 1.0          # added к existing kernel on near-hit


@dataclass
class SuppressionPosterior:
    """Kernel-bank posterior — replacement для BaddleAxisPosterior.

    Stores K Gaussian inhibition kernels along one chem-axis number line.
    `mean` / `variance` / `safe_ci_width` derive от kernel statistics —
    compatible с code что still reads old BaddleAxisPosterior shape.

    Field semantics:
        kernel_centres — shape (K,) — positions
        kernel_weights — shape (K,) — strengths
        kernel_width   — scalar bandwidth (σ для each kernel)
        axis_name      — chem/aux axis label
        _evidence_count — # of update() calls applied
        _prior_centre / _prior_width — cold-start anchor (for decay)
    """
    kernel_centres: np.ndarray = field(
        default_factory=lambda: np.array([0.5]),
    )
    kernel_weights: np.ndarray = field(
        default_factory=lambda: np.array([_INITIAL_PRIOR_WEIGHT]),
    )
    kernel_width: float = _DEFAULT_KERNEL_WIDTH
    axis_name: str = ""
    _evidence_count: int = 0
    _prior_centre: float = 0.5
    _prior_width: float = _DEFAULT_KERNEL_WIDTH
    _max_kernels: int = _DEFAULT_MAX_KERNELS
    _merge_k: float = _DEFAULT_MERGE_K

    # ── Cold-start ──────────────────────────────────────────────────────

    @classmethod
    def from_prior(cls, axis_name: str) -> "SuppressionPosterior":
        """Cold-start posterior — single seed kernel at median-person prior.

        Reads `get_axis_prior(axis_name)` from existing `core/posteriors`
        prior loader (median_baddle.json) для interop с current median
        person data. Width defaults к axis-prior variance √.
        """
        from core.posteriors import get_axis_prior
        prior_mean, prior_var = get_axis_prior(axis_name)
        # Width = √variance (≈ standard deviation) capped к sensible range
        width = max(0.05, min(0.5, math.sqrt(max(prior_var, 1e-6))))
        return cls(
            kernel_centres=np.array([float(prior_mean)]),
            kernel_weights=np.array([_INITIAL_PRIOR_WEIGHT]),
            kernel_width=width,
            axis_name=axis_name,
            _evidence_count=0,
            _prior_centre=float(prior_mean),
            _prior_width=width,
        )

    # ── Core operations ────────────────────────────────────────────────

    def project(self, query: float) -> float:
        """Suppression strength at `query` — Σ weight_k · gaussian(q; c_k, w).

        Higher = stronger inhibition at that chem-axis location. In paradigm
        terms: `i(query)` — the suppression force что substrate's posterior
        applies at `query`.
        """
        if self.kernel_centres.size == 0:
            return 0.0
        # gaussian(q; c, w) = (1 / (w·√(2π))) · exp(-(q-c)² / (2·w²))
        # Normalisation constant cancels for relative comparisons; keep
        # for absolute interpretability.
        w = float(self.kernel_width)
        if w <= 0:
            return 0.0
        diffs = float(query) - self.kernel_centres
        norm = 1.0 / (w * math.sqrt(2.0 * math.pi))
        gaussians = norm * np.exp(-0.5 * (diffs / w) ** 2)
        return float(np.dot(self.kernel_weights, gaussians))

    def update(
        self,
        observations: dict,
        ts: Optional[float] = None,
        tracker=None,
    ) -> bool:
        """Apply observation к kernel bank.

        Accepts BaddleAxisPosterior-compatible signature (`observations` dict
        + tracker) so sensor pipeline doesn't change. Aggregates через
        existing multi-source weighting, then either strengthens nearest
        existing kernel OR adds fresh kernel at aggregated observation
        location.

        Returns True если at least one sensor applied.
        """
        from core.posteriors import aggregate_multi_source
        agg = aggregate_multi_source(observations, self.axis_name, tracker)
        if agg is None:
            return False
        obs_mean, _obs_var = agg
        self._absorb_observation(float(obs_mean))
        self._evidence_count += 1
        return True

    def absorb(self, observation: float) -> None:
        """Public: absorb one direct observation into the kernel bank
        (bypass sensor weighting — used by chat_feedback / goals / other
        callers с already-resolved scalar target). Bumps evidence_count.
        """
        self._absorb_observation(float(observation))
        self._evidence_count += 1

    def _absorb_observation(self, obs: float) -> None:
        """Strengthen nearest kernel или add fresh kernel at `obs`."""
        merge_distance = self._merge_k * self.kernel_width
        if self.kernel_centres.size > 0:
            distances = np.abs(self.kernel_centres - obs)
            nearest_idx = int(np.argmin(distances))
            if distances[nearest_idx] < merge_distance:
                # Strengthen existing — increment weight + nudge centre
                # к equilibrium between current centre and new obs (mean
                # weighted by old vs new weight).
                w_old = self.kernel_weights[nearest_idx]
                w_new = w_old + _STRENGTHEN_INCREMENT
                self.kernel_centres[nearest_idx] = (
                    w_old * self.kernel_centres[nearest_idx]
                    + _STRENGTHEN_INCREMENT * obs
                ) / w_new
                self.kernel_weights[nearest_idx] = w_new
                return
        # Add fresh kernel
        self.kernel_centres = np.append(
            self.kernel_centres, float(obs),
        )
        self.kernel_weights = np.append(
            self.kernel_weights, _FRESH_KERNEL_WEIGHT,
        )
        # Cap K — prune lowest-weight if over.
        if self.kernel_centres.size > self._max_kernels:
            keep = np.argsort(self.kernel_weights)[-self._max_kernels:]
            keep.sort()
            self.kernel_centres = self.kernel_centres[keep]
            self.kernel_weights = self.kernel_weights[keep]

    def decay_toward_prior(self, rate: float = 1e-5) -> None:
        """Slow drift weight from learned kernels back toward the prior
        kernel. Subtractive analog of additive `decay_toward_prior` — gentle
        forgetting pressure что substrate's accumulated suppression pattern
        relaxes если observations sparse / pathological.

        Implementation: scale all non-prior kernel weights toward zero;
        prior kernel (closest to `_prior_centre`) holds its weight.
        At rate=1e-5/tick @ 5Hz → half-life ~4h (matches BaddleAxisPosterior
        decay semantics).
        """
        if rate <= 0 or self.kernel_centres.size == 0:
            return
        # Identify prior kernel (nearest к _prior_centre)
        prior_idx = int(np.argmin(np.abs(self.kernel_centres - self._prior_centre)))
        # Decay all OTHER weights toward zero (non-prior kernels fade)
        decay_factor = 1.0 - rate
        for i in range(self.kernel_weights.size):
            if i == prior_idx:
                continue
            self.kernel_weights[i] *= decay_factor
        # Prune kernels that decayed к negligible weight
        keep_mask = self.kernel_weights > 1e-3
        keep_mask[prior_idx] = True  # always keep prior kernel
        if not keep_mask.all():
            self.kernel_centres = self.kernel_centres[keep_mask]
            self.kernel_weights = self.kernel_weights[keep_mask]

    # ── Derived statistics (read-side API compat с BaddleAxisPosterior) ─

    @property
    def mean(self) -> float:
        """Weighted-mean centre of kernel bank — interop с code reading
        `posterior.mean` for bias-field projection (bias_from_posteriors)
        + threshold derivation. Subtractive paradigm equivalent: «where is
        the inhibition centred on average».
        """
        if self.kernel_centres.size == 0:
            return self._prior_centre
        total_w = float(self.kernel_weights.sum())
        if total_w <= 0:
            return self._prior_centre
        return float(np.dot(self.kernel_weights, self.kernel_centres) / total_w)

    @mean.setter
    def mean(self, value: float) -> None:
        """Collapse kernel bank к a single dominant kernel at `value` —
        paradigm-compatible shorthand для «substrate is now expecting this
        position». Used by tests + intervention machinery (counter_wave
        bias_offset). Equivalent semantically к «replace learned
        inhibition pattern with one peaked at value»."""
        self.kernel_centres = np.array([float(value)])
        self.kernel_weights = np.array([_INITIAL_PRIOR_WEIGHT])

    @property
    def variance(self) -> float:
        """Weighted-variance of kernel positions + intrinsic kernel
        bandwidth. Interop с code reading `posterior.variance`. Subtractive
        paradigm equivalent: «how spread out is the inhibition pattern».
        """
        if self.kernel_centres.size == 0:
            return self._prior_width ** 2
        total_w = float(self.kernel_weights.sum())
        if total_w <= 0:
            return self._prior_width ** 2
        m = self.mean
        centre_var = float(
            np.dot(self.kernel_weights, (self.kernel_centres - m) ** 2) / total_w
        )
        # Total variance = scatter of kernel centres + each kernel's own width²
        return centre_var + self.kernel_width ** 2

    @variance.setter
    def variance(self, value: float) -> None:
        """Set kernel_width = √value — paradigm-compatible shorthand для
        «substrate's uncertainty on this axis is √value». Assumes single-
        kernel case (centre_var=0 → variance = width²). Multi-kernel
        callers should set `kernel_width` directly."""
        self.kernel_width = math.sqrt(max(float(value), 1e-12))

    @property
    def evidence_count(self) -> int:
        """# of `update()` calls applied. Compat с BaddleAxisPosterior."""
        return self._evidence_count

    @evidence_count.setter
    def evidence_count(self, value: int) -> None:
        """Direct write — used by callers что bump count outside `update()`
        (chat_feedback, goals before refactor — kept available for migration)."""
        self._evidence_count = int(value)

    @property
    def kernel_count(self) -> int:
        """Subtractive-paradigm-specific: # of active kernels в bank."""
        return int(self.kernel_centres.size)

    @property
    def _prior_mean(self) -> float:
        """Compat alias — BaddleAxisPosterior had `_prior_mean`; here it
        maps к `_prior_centre` (subtractive paradigm — prior IS a kernel
        position, не Bayesian mean parameter)."""
        return self._prior_centre

    def is_confident(self, threshold: float = 0.1) -> bool:
        """CI узкий enough для personal-aware decisions? Compat
        с BaddleAxisPosterior."""
        return self.safe_ci_width() < threshold

    def safe_ci_width(
        self, k: float = 2.0, clt_min_evidence: int = 30,
    ) -> float:
        """`k × σ` floor-protected by prior width до CLT minimum. Compat
        с BaddleAxisPosterior.safe_ci_width.
        """
        posterior_ci = k * math.sqrt(max(self.variance, 1e-12))
        if self._evidence_count >= clt_min_evidence:
            return posterior_ci
        prior_ci = k * self._prior_width
        return max(posterior_ci, prior_ci)

    # ── Persistence ────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "kernel_centres": [float(c) for c in self.kernel_centres],
            "kernel_weights": [float(w) for w in self.kernel_weights],
            "kernel_width": float(self.kernel_width),
            "axis_name": self.axis_name,
            "evidence_count": int(self._evidence_count),
            "_prior_centre": float(self._prior_centre),
            "_prior_width": float(self._prior_width),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SuppressionPosterior":
        centres = np.array(d.get("kernel_centres", [0.5]), dtype=float)
        weights = np.array(
            d.get("kernel_weights", [_INITIAL_PRIOR_WEIGHT]),
            dtype=float,
        )
        return cls(
            kernel_centres=centres,
            kernel_weights=weights,
            kernel_width=float(d.get("kernel_width", _DEFAULT_KERNEL_WIDTH)),
            axis_name=str(d.get("axis_name", "")),
            _evidence_count=int(d.get("evidence_count", 0)),
            _prior_centre=float(d.get("_prior_centre", 0.5)),
            _prior_width=float(d.get("_prior_width", _DEFAULT_KERNEL_WIDTH)),
        )
