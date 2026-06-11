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


def _compute_peaks_from_formulas(resolution: int = 21) -> dict[str, list[float]]:
    """Derive named-state peak positions от fuzzy formulas via grid search.

    Single source of truth = `core.projections._named_state_memberships`.
    Если formulas change there — peaks (and PCA basis) recompute at next
    import без duplicated hardcoded coordinates. Closes the «40 magic
    anchor coords» paradigm-violation that c.4 eliminated.

    Resolution=21 → step 0.05 → 21^5 ≈ 4M points. Vectorized membership
    eval via batched `_named_state_memberships(chem_ndarray)` — completes
    in ~100ms at import. Free axes (not constrained by formula) resolve
    к the midpoint-ish value the grid's tie-breaker picks (numerically
    consistent across re-imports).
    """
    from .projections import NAMED_STATES, _named_state_memberships

    axis_vals = np.linspace(0.0, 1.0, resolution)
    # Build (N, 5) grid
    mesh = np.meshgrid(*([axis_vals] * 5), indexing="ij")
    points = np.stack([m.ravel() for m in mesh], axis=1)  # (N, 5)

    mem = _named_state_memberships(points)  # dict of (N,) ndarrays
    peaks: dict[str, list[float]] = {}
    for name in NAMED_STATES:
        values = mem[name]
        peak_val = float(values.max())
        # Centroid over ALL points при peak membership — free axes (не
        # constrained formulaой) naturally resolve к 0.5 instead of 0
        # which `argmax` tie-break would pick arbitrarily.
        mask = values >= peak_val - 1e-9
        peaks[name] = [float(v) for v in points[mask].mean(axis=0)]
    return peaks


# Computed once at module load. Single source of truth = fuzzy formulas в
# core/projections._named_state_memberships. No hardcoded coordinates here —
# если formulas change there, peaks recompute next import.
_NAMED_STATE_PEAKS: dict[str, list[float]] = _compute_peaks_from_formulas()


# Baseline + γ derived от diffusion_dynamics (single source of truth).
# If substrate's SDE parameters shift, gradient visualization shifts с it.
from .diffusion_dynamics import DEFAULT_BASELINE_CHEM, DEFAULT_GAMMA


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


def gradient_5d(
    chem: np.ndarray | list,
    posteriors: dict | None,
    gamma: float = DEFAULT_GAMMA,
    baseline_chem: np.ndarray | None = None,
) -> np.ndarray:
    """Substrate's expected drift direction at chem (5D vector).

    Matches `denoising_step` math: drift = (baseline - u)·γ + (-∂i/∂u).
    Returns shape (5,) — where substrate would tend к move under deterministic
    portion of SDE (no noise, no bias).

    `gamma` + `baseline_chem` defaults derived от diffusion_dynamics module
    constants (single source of truth). Callers may override к match a
    specific MainLoop instance's configured gamma.
    """
    chem_arr = np.asarray(chem, dtype=np.float32)
    baseline = (
        DEFAULT_BASELINE_CHEM if baseline_chem is None
        else np.asarray(baseline_chem, dtype=np.float32)
    )
    g = np.zeros(5, dtype=np.float32)
    for i, axis in enumerate(CHEM_AXES):
        post = posteriors.get(axis) if posteriors else None
        grad_i = _grad_inhibition(post, float(chem_arr[i]))
        # denoise drift + anti-attractor drift
        g[i] = (float(baseline[i]) - chem_arr[i]) * gamma - grad_i
    return g


def gradient_at(
    chem: np.ndarray | list,
    posteriors: dict | None,
    gamma: float = DEFAULT_GAMMA,
    baseline_chem: np.ndarray | None = None,
) -> tuple[float, float]:
    """Substrate's expected drift, projected к 2D phase-space coords."""
    g5 = gradient_5d(chem, posteriors, gamma=gamma, baseline_chem=baseline_chem)
    g2 = g5 @ PROJECTION_BASIS
    return (float(g2[0]), float(g2[1]))


def sample_state_grid(
    current_chem: np.ndarray | list,
    n: int = 15,
) -> list[tuple[float, float, str]]:
    """Sample named_state argmax over (gain, aperture) plane at current chem.

    Same plane as gradient field — other 3 axes held at substrate's current
    values. Returns [(x, y, state_name), ...] for each cell. UI renders as
    colored heatmap showing «if substrate were here, which state would
    dominate?». Educational topology view.

    Single source of truth: `core.projections._named_state_memberships` —
    no duplicated formulas here.
    """
    from .projections import NAMED_STATES, _named_state_memberships

    base = np.asarray(current_chem, dtype=np.float32).copy()
    results: list[tuple[float, float, str]] = []
    if n < 2:
        return results
    step = 1.0 / (n - 1)
    # Build a (n*n, 5) batch of chem points and evaluate vectorized
    points = np.tile(base, (n * n, 1))
    for i in range(n):
        for j in range(n):
            points[i * n + j, 0] = i * step  # gain
            points[i * n + j, 2] = j * step  # aperture
    mem = _named_state_memberships(points)  # dict of (n*n,) ndarrays
    state_stack = np.stack([mem[name] for name in NAMED_STATES], axis=0)
    argmax = state_stack.argmax(axis=0)
    for idx in range(n * n):
        x, y = project(points[idx])
        results.append((float(x), float(y), NAMED_STATES[argmax[idx]]))
    return results


def sample_gradient_grid(
    posteriors: dict | None,
    current_chem: np.ndarray | list,
    n: int = 7,
    gamma: float = DEFAULT_GAMMA,
    baseline_chem: np.ndarray | None = None,
) -> list[tuple[float, float, float, float]]:
    """Sample gradient field на n×n grid в (gain, aperture) plane.

    Other 3 axes held at current substrate values — streamlines show
    «where would I drift if I were here right now». Returns list of
    (x, y, dx, dy) — all in projected 2D space.

    n=7 default → 49 sample points, cheap. `gamma` + `baseline_chem`
    forwarded к `gradient_at` (source: diffusion_dynamics defaults).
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
            dx, dy = gradient_at(chem, posteriors, gamma=gamma, baseline_chem=baseline_chem)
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
