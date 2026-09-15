"""SuppressionPosterior — a posterior as a bank of Gaussian inhibition kernels on one chem axis.

Subtractive paradigm (docs/substrate-now.ru.md § 4; docs/fep-subtractive-derivation.ru.md § 2.2, § 7.4): the posterior
`q(s) ∝ exp(−i(s))` with the inhibition field `i(s) = Σ_k weight_k · gaussian(s; centre_k, width)`. An observation
strengthens the nearest kernel within merge tolerance or adds a fresh one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# Merge a new obs into the nearest kernel if |centre - obs| < _MERGE_K · width.
_MERGE_K = 0.5
# Saturation rate α = 1 / CLT minimum: each observation adds (1 − w)·α, so after N obs at one centre
# w ≈ 1 − (1 − α)^N (≈ 0.95 after ~90).
_SATURATION_ALPHA = 1.0 / 30.0
CLT_MIN_EVIDENCE = 30  # Welford convention; CLT minimum sample size


# Structural confidence levels from the saturation math — used instead of magic thresholds.

HALF_SATURATED = 0.5  # weight halfway to the asymptote; also the decision midpoint

KERNEL_DECAY_PER_TICK = 1e-5  # forgetting leak toward the max-entropy prior (half-life ~4 h at 5 Hz);
                              # core/felt_sense.py reuses it as the felt-sense timescale

# Weight after 2 × CLT_MIN observations (≈ 0.87) — «mostly converged».
MOSTLY_SATURATED = 1.0 - (1.0 - _SATURATION_ALPHA) ** (2 * CLT_MIN_EVIDENCE)


@dataclass
class SuppressionPosterior:
    """Bank of K Gaussian inhibition kernels on one chem axis; each weight saturates in [0, 1].

    `i(s) = Σ weight · gauss(s; c, w)` is the inhibition field; the substrate samples `q ∝ exp(−i)` by Langevin in
    `core/diffusion_dynamics.denoising_step`. A cold bank is empty — the posterior is uniform max-entropy.

    Fields: kernel_centres (K,) · kernel_weights (K,) · kernel_width (σ of every kernel) · axis_name ·
    _evidence_count (absorbed observations) · _prior_centre / _prior_width (read by `mean`/`variance` while the bank
    is empty, never planted as a kernel). Born only through `from_prior` (cold) or `from_dict` (a bundle).
    """
    kernel_centres: np.ndarray
    kernel_weights: np.ndarray
    kernel_width: float
    axis_name: str
    _evidence_count: int
    _prior_centre: float
    _prior_width: float

    # ── Cold-start ──────────────────────────────────────────────────────

    @classmethod
    def from_prior(cls, axis_name: str) -> "SuppressionPosterior":
        """Cold posterior: an empty bank; the axis prior (`get_axis_prior`) fills only `_prior_centre`/`_prior_width`.
        Width = √(prior variance), clamped to [0.05, 0.5]."""
        from core.posteriors import get_axis_prior
        prior_mean, prior_var = get_axis_prior(axis_name)
        width = max(0.05, min(0.5, math.sqrt(max(prior_var, 1e-6))))
        return cls(
            kernel_centres=np.array([], dtype=float),
            kernel_weights=np.array([], dtype=float),
            kernel_width=width,
            axis_name=axis_name,
            _evidence_count=0,
            _prior_centre=float(prior_mean),
            _prior_width=width,
        )

    # ── Core operations ────────────────────────────────────────────────

    def _gaussians(self, query: float):
        """`(diffs, gaussian_k)` of the bank at `query`; `(None, None)` on an empty bank or degenerate width. The one
        place the Gaussian is evaluated (`project`, `inhibition_gradient`)."""
        if self.kernel_centres.size == 0:
            return None, None
        # gaussian(q; c, w) = (1 / (w·√(2π))) · exp(-(q-c)² / (2·w²)). The
        # normalisation cancels for relative comparisons; kept for absolute
        # interpretability.
        w = float(self.kernel_width)
        if w <= 0:
            return None, None
        diffs = float(query) - self.kernel_centres
        norm = 1.0 / (w * math.sqrt(2.0 * math.pi))
        return diffs, norm * np.exp(-0.5 * (diffs / w) ** 2)

    def project(self, query: float) -> float:
        """Inhibition `i(query)` = Σ weight_k · gaussian(query; c_k, w); 0.0 on an empty bank."""
        _diffs, gaussians = self._gaussians(query)
        if gaussians is None:
            return 0.0
        return float(np.dot(self.kernel_weights, gaussians))

    def inhibition_gradient(self, u: float) -> float:
        """`∂i/∂u` = Σ weight_k · gaussian(u; c_k, w)·−(u−c_k)/w²; 0.0 on an empty or degenerate bank. The Langevin step
        in `diffusion_dynamics.denoising_step` applies `−∂i/∂u`, pushing `u` away from kernel centres."""
        diffs, gaussians = self._gaussians(u)
        if gaussians is None:
            return 0.0
        w = float(self.kernel_width)
        return -float(np.dot(self.kernel_weights, gaussians * diffs / (w * w)))

    def absorb(self, observation: float) -> None:
        """Absorb one direct observation into the kernel bank — a lived outcome
        absorbs the chem position that led to it. Bumps evidence_count."""
        self._absorb_observation(float(observation))
        self._evidence_count += 1

    def _absorb_observation(self, obs: float) -> None:
        """Strengthen the nearest kernel within merge distance (Δw = (1 − w)·α, its centre pulled toward `obs` by Δw)
        or add a fresh kernel at `obs` with weight α."""
        merge_distance = _MERGE_K * self.kernel_width
        if self.kernel_centres.size > 0:
            distances = np.abs(self.kernel_centres - obs)
            nearest_idx = int(np.argmin(distances))
            if distances[nearest_idx] < merge_distance:
                w_old = float(self.kernel_weights[nearest_idx])
                delta_w = max(0.0, (1.0 - w_old) * _SATURATION_ALPHA)
                w_new = w_old + delta_w
                if w_new > 0:
                    self.kernel_centres[nearest_idx] = (
                        w_old * self.kernel_centres[nearest_idx]
                        + delta_w * obs
                    ) / w_new
                self.kernel_weights[nearest_idx] = w_new
                return
        self.kernel_centres = np.append(
            self.kernel_centres, float(obs),
        )
        self.kernel_weights = np.append(
            self.kernel_weights, _SATURATION_ALPHA,
        )

    def decay_toward_prior(self, rate: float = KERNEL_DECAY_PER_TICK) -> None:
        """Fade every weight by `rate` per tick toward the empty, max-entropy bank; kernels below 1e-3 are pruned."""
        if rate <= 0 or self.kernel_centres.size == 0:
            return
        self.kernel_weights = self.kernel_weights * (1.0 - rate)
        keep_mask = self.kernel_weights > 1e-3
        if not keep_mask.all():
            self.kernel_centres = self.kernel_centres[keep_mask]
            self.kernel_weights = self.kernel_weights[keep_mask]

    # ── Derived statistics (read by the state snapshot / projections) ───

    @property
    def mean(self) -> float:
        """Weighted mean of kernel centres; the prior centre while the bank is empty."""
        if self.kernel_centres.size == 0:
            return self._prior_centre
        total_w = float(self.kernel_weights.sum())
        if total_w <= 0:
            return self._prior_centre
        return float(np.dot(self.kernel_weights, self.kernel_centres) / total_w)

    @property
    def variance(self) -> float:
        """Weighted scatter of kernel centres + kernel_width²; the prior width² while the bank is empty."""
        if self.kernel_centres.size == 0:
            return self._prior_width ** 2
        total_w = float(self.kernel_weights.sum())
        if total_w <= 0:
            return self._prior_width ** 2
        m = self.mean
        centre_var = float(
            np.dot(self.kernel_weights, (self.kernel_centres - m) ** 2) / total_w
        )
        return centre_var + self.kernel_width ** 2

    @property
    def evidence_count(self) -> int:
        """Number of absorbed observations."""
        return self._evidence_count

    @property
    def kernel_count(self) -> int:
        """Number of kernels in the bank."""
        return int(self.kernel_centres.size)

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
        return cls(
            kernel_centres=np.array(d["kernel_centres"], dtype=float),
            kernel_weights=np.array(d["kernel_weights"], dtype=float),
            kernel_width=float(d["kernel_width"]),
            axis_name=str(d["axis_name"]),
            _evidence_count=int(d["evidence_count"]),
            _prior_centre=float(d["_prior_centre"]),
            _prior_width=float(d["_prior_width"]),
        )
