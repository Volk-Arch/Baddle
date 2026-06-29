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


# Defaults — scalar bandwidth per axis.
_DEFAULT_KERNEL_WIDTH = 0.40         # σ для each gaussian kernel (≈ axis range / 4)
_DEFAULT_MAX_KERNELS = 32            # cap K (prune lowest-weight when over)
_DEFAULT_MERGE_K = 0.5               # merge new obs into nearest kernel if
                                     # |centre - obs| < merge_k * width
# Saturation rate — derived от CLT minimum sample size (30, Welford convention).
# Each observation adds (1 - weight) · α к kernel weight, asymptotically
# saturating at 1.0. After N obs at one centre: weight ≈ 1 - (1-α)^N.
# Choice gives «substrate confident в this kernel» (~95%) after ~90 observations.
_SATURATION_ALPHA = 1.0 / 30.0
CLT_MIN_EVIDENCE = 30  # Welford convention; CLT minimum sample size


# Structural confidence levels — derived от saturation math, used across
# process/ + projections как paradigm-clean alternatives к magic thresholds.
# All values reflect «substrate has accumulated N × CLT_MIN observations».

HALF_SATURATED = 0.5  # = midpoint of [0, 1]; weight halfway к asymptote.
                      # «Substrate has learned about half» — also natural
                      # decision midpoint для bipolar classifiers.

KERNEL_DECAY_PER_TICK = 1e-5  # universal forgetting leak — kernel weights fade
                              # toward the max-entropy prior at this rate
                              # (half-life ~4h @ 5Hz). The substrate's single
                              # memory-horizon constant; core/felt_sense.py
                              # reuses it so the felt-sense timescale is
                              # INHERITED, not a new mood knob.

# After 2 × CLT_MIN (60) observations с α=1/30: weight ≈ 0.87.
# Indicates substrate has «mostly converged» on this kernel.
MOSTLY_SATURATED = 1.0 - (1.0 - _SATURATION_ALPHA) ** (2 * CLT_MIN_EVIDENCE)

# After 3 × CLT_MIN (90) observations: weight ≈ 0.95.
# «Substrate near asymptotic saturation» — strong learned conviction.
NEAR_SATURATED = 1.0 - (1.0 - _SATURATION_ALPHA) ** (3 * CLT_MIN_EVIDENCE)


@dataclass
class PlateauDetector:
    """Adaptive convergence — «stop when signal stops changing».

    Tracks values в rolling window. Plateau detected when window is full
    AND value range (max − min) falls below structural ε. Default ε =
    `_SATURATION_ALPHA` (≈ 0.033) — «one CLT-step worth of change»; if
    signal stays within this band for `window` observations, it's stopped
    meaningfully moving.

    Replaces fixed iteration counters (`max_consecutive_fail = 3`,
    `STALL_LIMIT = 3` + `STALL_DELTA = 0.015` etc.) с paradigm-clean
    adaptive stop condition per `feedback_auto_calibration_pattern`.

    Usage:
        det = PlateauDetector(window=4)
        for step in range(max_safety_cap):
            value = compute_signal()
            det.observe(value)
            if det.plateau():
                break  # signal converged early
    """
    window: int = 4
    epsilon: float = _SATURATION_ALPHA
    _history: list = field(default_factory=list)

    def observe(self, value: float) -> None:
        self._history.append(float(value))
        if len(self._history) > self.window:
            self._history.pop(0)

    def plateau(self) -> bool:
        """True когда window full AND range < ε."""
        if len(self._history) < self.window:
            return False
        return max(self._history) - min(self._history) < self.epsilon

    def reset(self) -> None:
        self._history.clear()


@dataclass
class SuppressionPosterior:
    """Kernel-bank posterior — subtractive-paradigm posterior (workstream c.2-c.3).

    Stores K Gaussian inhibition kernels along one chem-axis number line.
    Each kernel weight bounded в [0, 1] via saturating updates («confidence
    that this region should be suppressed»). `i(s) = Σ weight · gauss(s; c, w)`
    is the inhibition field; substrate samples от `q ∝ exp(-i)` via Langevin
    в `core/diffusion_dynamics.denoising_step`.

    **Cold-start semantic (c.3):** kernel bank is EMPTY — substrate's «free»
    posterior is uniform max-entropy. Observations create kernels with
    saturating weight growth (no magic increment constant). Per
    `feedback_auto_calibration_pattern` — no thresholds, no hardcoded
    initial confidences; structure-derived parameters только.

    Field semantics:
        kernel_centres — shape (K,) — positions
        kernel_weights — shape (K,) — strengths (≤ 1.0 after saturation)
        kernel_width   — scalar bandwidth (σ для each kernel)
        axis_name      — chem/aux axis label
        _evidence_count — # of update() calls applied
        _prior_centre / _prior_width — axis prior reference (read by
                                       `mean`/`variance`/`safe_ci_width`
                                       fallbacks when kernel bank empty;
                                       NOT planted as initial kernel)
    """
    kernel_centres: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=float),
    )
    kernel_weights: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=float),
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
        """Cold-start posterior — EMPTY kernel bank.

        Subtractive paradigm: substrate's «default» = max-entropy (no
        inhibition). Median-person prior data из `median_baddle.json` carried
        в `_prior_centre` + `_prior_width` only — used by `mean`/`variance`
        fallbacks для read-side compat, NOT as an initial inhibition kernel.

        Reads `get_axis_prior(axis_name)` from existing prior loader.
        Width derived от axis-prior variance √ (range-aware scale, не magic).
        """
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
        """`(diffs, gaussian_k)` of the kernel bank at `query`, or `(None, None)`
        if the bank is empty / width degenerate. The ONE place the Gaussian is
        evaluated — `project` (Σ w·g) and `inhibition_gradient` (Σ w·g·−Δ/w²) both
        read it, so the kernel maths lives here once instead of three times.
        """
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
        """Suppression strength at `query` — Σ weight_k · gaussian(q; c_k, w).

        Higher = stronger inhibition at that chem-axis location. In paradigm
        terms: `i(query)` — the suppression force что substrate's posterior
        applies at `query`.
        """
        _diffs, gaussians = self._gaussians(query)
        if gaussians is None:
            return 0.0
        return float(np.dot(self.kernel_weights, gaussians))

    def inhibition_gradient(self, u: float) -> float:
        """`∂i/∂u` of the kernel bank — Σ weight_k · gaussian(u; c_k, w)·−(u−c_k)/w².

        The Langevin SDE in `diffusion_dynamics.denoising_step` applies `−∂i/∂u`,
        so the correction pushes `u` AWAY from kernel centres — anti-attractor by
        construction; `phase_space.gradient_5d` reads the same drift. 0.0 on an
        empty / degenerate bank. (Folded onto the data class from the twin free
        functions `_inhibition_gradient` / `_grad_inhibition` — both callers now
        reuse it from the posterior they already hold, so the copy once «inlined
        to avoid a circular import» is no longer needed.)
        """
        diffs, gaussians = self._gaussians(u)
        if gaussians is None:
            return 0.0
        w = float(self.kernel_width)
        return -float(np.dot(self.kernel_weights, gaussians * diffs / (w * w)))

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
        (bypass sensor weighting — used by goals / task-think anti-attractors
        / other callers с already-resolved scalar target). Bumps evidence_count.
        """
        self._absorb_observation(float(observation))
        self._evidence_count += 1

    def _absorb_observation(self, obs: float) -> None:
        """Strengthen nearest kernel (saturating) или add fresh kernel at `obs`.

        Saturating weight update: `delta_w = max(0, (1 - w_old) · α)`. Weights
        asymptotically approach 1.0 as observations accumulate. Per
        `feedback_auto_calibration_pattern` — bounded confidence by structure,
        not by magic threshold cap. α derived от CLT minimum (1/30).
        """
        merge_distance = self._merge_k * self.kernel_width
        if self.kernel_centres.size > 0:
            distances = np.abs(self.kernel_centres - obs)
            nearest_idx = int(np.argmin(distances))
            if distances[nearest_idx] < merge_distance:
                # Strengthen existing — saturating weight increment.
                # Centre nudged toward obs weighted by delta_w.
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
        # Add fresh kernel — weight = α (one observation = «confidence ~ 1/30»).
        self.kernel_centres = np.append(
            self.kernel_centres, float(obs),
        )
        self.kernel_weights = np.append(
            self.kernel_weights, _SATURATION_ALPHA,
        )
        # Cap K — prune lowest-weight if over.
        if self.kernel_centres.size > self._max_kernels:
            keep = np.argsort(self.kernel_weights)[-self._max_kernels:]
            keep.sort()
            self.kernel_centres = self.kernel_centres[keep]
            self.kernel_weights = self.kernel_weights[keep]

    def decay_toward_prior(self, rate: float = KERNEL_DECAY_PER_TICK) -> None:
        """All kernel weights fade toward zero with rate per tick.

        Subtractive paradigm: posteriors hold LEARNED inhibition. Without
        reinforcing observations, learned suppression patterns fade back
        toward uniform (empty bank = max-entropy default). No special
        «prior kernel» к preserve — paradigm-clean: max-entropy IS the
        prior.

        At rate=1e-5/tick @ 5Hz → half-life ~4h. Pruning when weight
        falls below 1e-3 (effectively zero contribution к inhibition).
        """
        if rate <= 0 or self.kernel_centres.size == 0:
            return
        self.kernel_weights = self.kernel_weights * (1.0 - rate)
        keep_mask = self.kernel_weights > 1e-3
        if not keep_mask.all():
            self.kernel_centres = self.kernel_centres[keep_mask]
            self.kernel_weights = self.kernel_weights[keep_mask]

    # ── Derived statistics (read-side API compat с BaddleAxisPosterior) ─

    @property
    def mean(self) -> float:
        """Weighted-mean centre of kernel bank — interop с code reading
        `posterior.mean` для threshold derivation + state-axis summary.
        Subtractive paradigm equivalent: «where is the inhibition centred
        on average».
        """
        if self.kernel_centres.size == 0:
            return self._prior_centre
        total_w = float(self.kernel_weights.sum())
        if total_w <= 0:
            return self._prior_centre
        return float(np.dot(self.kernel_weights, self.kernel_centres) / total_w)

    @mean.setter
    def mean(self, value: float) -> None:
        """Collapse kernel bank к a single saturated kernel at `value` —
        paradigm-compatible shorthand для «substrate has settled inhibition
        pattern peaked at value». Used by intervention machinery + tests.
        Weight = 1.0 (saturated — equivalent к «fully confident»)."""
        self.kernel_centres = np.array([float(value)])
        self.kernel_weights = np.array([1.0])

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
        (goals before refactor — kept available for migration)."""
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
        centres = np.array(d.get("kernel_centres", []), dtype=float)
        weights = np.array(d.get("kernel_weights", []), dtype=float)
        return cls(
            kernel_centres=centres,
            kernel_weights=weights,
            kernel_width=float(d.get("kernel_width", _DEFAULT_KERNEL_WIDTH)),
            axis_name=str(d.get("axis_name", "")),
            _evidence_count=int(d.get("evidence_count", 0)),
            _prior_centre=float(d.get("_prior_centre", 0.5)),
            _prior_width=float(d.get("_prior_width", _DEFAULT_KERNEL_WIDTH)),
        )
