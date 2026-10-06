"""SuppressionPosterior — subtractive paradigm: Gaussian inhibition kernels on one chem axis, `q(s) ∝ exp(−i(s))`,
`i(s) = Σ_k w_k · gauss(s; c_k, width)` (docs/substrate-now.ru.md § 4; docs/fep-subtractive-derivation.ru.md
§ 2.2, § 7.4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# merge if |centre − obs| < _MERGE_K · width
_MERGE_K = 0.5
# saturation α — the CLT minimum sample size: after N obs at one centre w ≈ 1 − (1 − α)^N
_SATURATION_ALPHA = 1.0 / 30.0

from house.laws import HALF_SATURATED  # noqa: E402 — weight halfway to the asymptote

#: ширина ядра — разброс популяции σ, доля диапазона оси
KERNEL_WIDTH = 0.2

KERNEL_DECAY_PER_TICK = 1e-5  # leak toward max-entropy, per moment (half-life ≈ 4 h at 5 Hz)


@dataclass
class SuppressionPosterior:
    """Weights saturate in [0, 1]; a cold bank is empty (max-entropy). The substrate samples `q ∝ exp(−i)` by Langevin
    (`chem.settling.denoising_step`). Born only by `cold` or `from_dict`."""
    kernel_centres: np.ndarray
    kernel_weights: np.ndarray
    kernel_width: float
    axis_name: str

    # ── Cold-start ──

    @classmethod
    def cold(cls, axis_name: str) -> "SuppressionPosterior":
        return cls(kernel_centres=np.array([], dtype=float), kernel_weights=np.array([], dtype=float),
                   kernel_width=KERNEL_WIDTH, axis_name=axis_name)

    # ── Core operations ──

    def _gaussians(self, query: float):
        """→ `(diffs, gaussian_k)`, or `(None, None)` on an empty bank or width ≤ 0."""
        if self.kernel_centres.size == 0:
            return None, None
        w = float(self.kernel_width)
        if w <= 0:
            return None, None
        diffs = float(query) - self.kernel_centres
        norm = 1.0 / (w * math.sqrt(2.0 * math.pi))
        return diffs, norm * np.exp(-0.5 * (diffs / w) ** 2)

    def inhibition_gradient(self, u: float) -> float:
        """`∂i/∂u`; the Langevin step applies `−∂i/∂u` — away from kernel centres."""
        diffs, gaussians = self._gaussians(u)
        if gaussians is None:
            return 0.0
        w = float(self.kernel_width)
        return -float(np.dot(self.kernel_weights, gaussians * diffs / (w * w)))

    def absorb(self, observation: float) -> None:
        """Chem position of a lived outcome: nearest kernel gains Δw = (1 − w)·α (centre pulled by Δw), else a new
        kernel of weight α."""
        obs = float(observation)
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
        self.kernel_centres = np.append(self.kernel_centres, obs)
        self.kernel_weights = np.append(self.kernel_weights, _SATURATION_ALPHA)

    def decay_toward_prior(self, rate: float = KERNEL_DECAY_PER_TICK) -> None:
        """Fade per moment; kernels below 1e-3 are pruned."""
        if rate <= 0 or self.kernel_centres.size == 0:
            return
        self.kernel_weights = self.kernel_weights * (1.0 - rate)
        keep_mask = self.kernel_weights > 1e-3
        if not keep_mask.all():
            self.kernel_centres = self.kernel_centres[keep_mask]
            self.kernel_weights = self.kernel_weights[keep_mask]

    # ── Persistence ──

    def to_dict(self) -> dict:
        return {
            "kernel_centres": [float(c) for c in self.kernel_centres],
            "kernel_weights": [float(w) for w in self.kernel_weights],
            "kernel_width": float(self.kernel_width),
            "axis_name": self.axis_name,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SuppressionPosterior":
        return cls(
            kernel_centres=np.array(d["kernel_centres"], dtype=float),
            kernel_weights=np.array(d["kernel_weights"], dtype=float),
            kernel_width=float(d["kernel_width"]),
            axis_name=str(d["axis_name"]),
        )


def cold_bank() -> dict:
    """One empty posterior per chem axis (valence has none)."""
    from chem.state import CHEM_AXES
    return {name: SuppressionPosterior.cold(name) for name in CHEM_AXES}
