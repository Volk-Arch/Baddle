"""Phase-space projection — 5D chem → 2D viz для substrate motion view.

См. planning/roadmap.md § Phase-space visualization.

Substrate's chem state lives в 5D (gain, hyst, aperture, plasticity, damping).
This module projects к 2D через fixed PCA basis derived от named-state peak
positions — the «interesting» chem subspace.

Provides:
- `project(chem)` → (x, y) 2D point
- `project_anchors()` → {name: (x, y)} — fixed reference points
- `project_kernel(centre, axis, current_chem)` → (x, y) для kernel viz
- `gradient_5d(chem, posteriors)` → 5D drift direction (subtractive SDE)
- `gradient_at(chem, posteriors)` → 2D projected drift
- `sample_gradient_grid(posteriors, current_chem, n)` → list of (x, y, dx, dy)

Basis fixed at module load. Substrate's position в 2D map carries semantic
meaning that persists across sessions — «substrate near flow region» means
something consistent.
"""

from __future__ import annotations

import math

import numpy as np

from .state_vector import CHEM_AXES


# Peaks derived от core/projections.py:_named_state_memberships fuzzy formulas.
# For each named state, position где membership maximizes. Free axes (not
# constrained by formula) set к 0.5 midpoint.
#
# Order matches CHEM_AXES = (gain, hyst, aperture, plasticity, damping).
_NAMED_STATE_PEAKS: dict[str, list[float]] = {
    # gain · plasticity · near(aperture, 0.6) · near(hyst, 0.6)
    "flow":     [1.0, 0.6, 0.6, 1.0, 0.5],
    # hyst · damping · (1 - aperture)
    "stable":   [0.5, 1.0, 0.0, 0.5, 1.0],
    # near(aperture, 0.85) · (1 - hyst) · near(plasticity, 0.4)
    "focus":    [0.5, 0.0, 0.85, 0.4, 0.5],
    # plasticity · (1 - aperture) · near(gain, 0.6)
    "explore":  [0.6, 0.5, 0.0, 1.0, 0.5],
    # near(aperture, 1.0) · (1 - damping) · (1 - hyst)
    "overload": [0.5, 0.0, 1.0, 0.5, 0.0],
    # (1 - gain) · (1 - aperture) · (1 - plasticity)
    "apathy":   [0.0, 0.5, 0.0, 0.0, 0.5],
    # (1 - gain) · aperture · (1 - plasticity)
    "burnout":  [0.0, 0.5, 1.0, 0.0, 0.5],
    # gain · plasticity · (1 - aperture)
    "insight":  [1.0, 0.5, 0.0, 1.0, 0.5],
}


# Chem baseline (substrate's default centroid — denoising target)
_CHEM_BASELINE: float = 0.5
# Mean reversion rate (matches core/diffusion_dynamics.py)
_GAMMA: float = 0.5


def _compute_basis() -> np.ndarray:
    """PCA basis от named_state peaks. Returns shape (5, 2) projection matrix.

    PCA via SVD на mean-centered peak matrix. Top 2 components capture
    most variance в named-state semantic distribution. Cached как module-
    level constant — same projection across substrate lifetime.
    """
    peaks = np.array(list(_NAMED_STATE_PEAKS.values()), dtype=np.float64)
    centered = peaks - peaks.mean(axis=0, keepdims=True)
    # SVD: U (8, 5) · S (5,) · Vt (5, 5)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    # First 2 rows of Vt are top-2 principal components (rows of length 5).
    basis = Vt[:2].T  # shape (5, 2)
    return basis.astype(np.float32)


# Computed once at import time. Stable across sessions.
PROJECTION_BASIS: np.ndarray = _compute_basis()


def project(chem: np.ndarray | list) -> tuple[float, float]:
    """Project 5D chem state к 2D phase space point."""
    arr = np.asarray(chem, dtype=np.float32)
    p = arr @ PROJECTION_BASIS
    return (float(p[0]), float(p[1]))


def project_anchors() -> dict[str, tuple[float, float]]:
    """Project all 8 named-state peak positions. Returns {name: (x, y)}."""
    return {
        name: project(peak)
        for name, peak in _NAMED_STATE_PEAKS.items()
    }


def project_kernel(
    centre: float,
    axis_idx: int,
    current_chem: np.ndarray | list,
) -> tuple[float, float]:
    """Project a 1D kernel centre к 2D.

    Kernels live на per-axis posterior. To embed a 1D centre в 5D, replace
    the specified axis в current chem с centre — other axes hold their
    current values. Substrate's «inhibition well location» depends on
    where it currently is along other axes.
    """
    chem = np.asarray(current_chem, dtype=np.float32).copy()
    if 0 <= axis_idx < len(chem):
        chem[axis_idx] = float(centre)
    return project(chem)


def _grad_inhibition(posterior, u: float) -> float:
    """`∂i/∂u` for SuppressionPosterior kernel bank (same math as
    core/diffusion_dynamics._inhibition_gradient). Inlined here к avoid
    circular import."""
    if posterior is None or posterior.kernel_centres.size == 0:
        return 0.0
    w = float(posterior.kernel_width)
    if w <= 0:
        return 0.0
    diffs = float(u) - posterior.kernel_centres
    norm = 1.0 / (w * math.sqrt(2.0 * math.pi))
    gaussians = norm * np.exp(-0.5 * (diffs / w) ** 2)
    return -float(np.dot(posterior.kernel_weights, gaussians * diffs / (w * w)))


def gradient_5d(chem: np.ndarray | list, posteriors: dict | None) -> np.ndarray:
    """Substrate's expected drift direction at chem (5D vector).

    Matches `denoising_step` math: drift = (baseline - u)·γ + (-∂i/∂u).
    Returns shape (5,) — where substrate would tend к move under deterministic
    portion of SDE (no noise, no bias).
    """
    chem_arr = np.asarray(chem, dtype=np.float32)
    g = np.zeros(5, dtype=np.float32)
    for i, axis in enumerate(CHEM_AXES):
        post = posteriors.get(axis) if posteriors else None
        grad_i = _grad_inhibition(post, float(chem_arr[i]))
        # denoise drift + anti-attractor drift
        g[i] = (_CHEM_BASELINE - chem_arr[i]) * _GAMMA - grad_i
    return g


def gradient_at(
    chem: np.ndarray | list,
    posteriors: dict | None,
) -> tuple[float, float]:
    """Substrate's expected drift, projected к 2D phase-space coords."""
    g5 = gradient_5d(chem, posteriors)
    g2 = g5 @ PROJECTION_BASIS
    return (float(g2[0]), float(g2[1]))


def sample_gradient_grid(
    posteriors: dict | None,
    current_chem: np.ndarray | list,
    n: int = 7,
) -> list[tuple[float, float, float, float]]:
    """Sample gradient field на n×n grid в (gain, aperture) plane.

    Other 3 axes held at current substrate values — streamlines show
    «where would I drift if I were here right now». Returns list of
    (x, y, dx, dy) — all in projected 2D space.

    n=7 default → 49 sample points, cheap.
    """
    base = np.asarray(current_chem, dtype=np.float32).copy()
    results: list[tuple[float, float, float, float]] = []
    if n < 2:
        return results
    step = 1.0 / (n - 1)
    for i in range(n):
        for j in range(n):
            chem = base.copy()
            chem[0] = i * step  # gain ∈ [0, 1]
            chem[2] = j * step  # aperture ∈ [0, 1]
            x, y = project(chem)
            dx, dy = gradient_at(chem, posteriors)
            results.append((x, y, dx, dy))
    return results


def axis_extents() -> tuple[tuple[float, float], tuple[float, float]]:
    """Tight (xmin, xmax) and (ymin, ymax) covering [0,1]^5 chem cube
    projected. Used by UI to set Canvas viewport.

    Computes projection of unit hypercube vertices (32 corners) — outer
    bound. Cached on first call.
    """
    global _AXIS_EXTENTS_CACHE
    cached = globals().get("_AXIS_EXTENTS_CACHE")
    if cached is not None:
        return cached
    # 32 corners of [0, 1]^5
    corners = np.array(
        [[(i >> k) & 1 for k in range(5)] for i in range(32)],
        dtype=np.float32,
    )
    projected = corners @ PROJECTION_BASIS
    xmin, xmax = float(projected[:, 0].min()), float(projected[:, 0].max())
    ymin, ymax = float(projected[:, 1].min()), float(projected[:, 1].max())
    out = ((xmin, xmax), (ymin, ymax))
    globals()["_AXIS_EXTENTS_CACHE"] = out
    return out
