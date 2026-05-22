"""Contribution attribution + log-balance (perception-honesty chunk).

Pure-function tests (no Runtime) for:
- the `_STATE_RULES` refactor staying identical to the old inline membership
  products (drift guard — membership is a heavily-shared core projection);
- `balance_log` = ln(balance) + the additive per-axis decomposition;
- `named_state_binding` (the smallest fuzzy factor = binding constraint);
- the loop-engine log-symmetric homeostasis membership.
"""
from __future__ import annotations

import math

import numpy as np

from core.projections import (
    BALANCE_LOG_CORRIDOR,
    _named_state_memberships,
    balance,
    balance_contributions,
    balance_log,
    named_state,
    named_state_binding,
)
from core.state_vector import StateVector
from process.loop_engine import _near_balance_log


def _state(da=0.5, hyst=0.5, ne=0.5, ach=0.5, gaba=0.5) -> StateVector:
    return StateVector(
        chem=np.array([da, hyst, ne, ach, gaba]),
        aux=np.array([0.5, 0.5, 0.0]),
        body=np.zeros(3),
    )


# ── _STATE_RULES refactor — must equal the old inline products exactly ──────


def _old_memberships(chem):
    g, h, a, p, d = chem
    def near(x, t):
        return max(0.0, 1.0 - 2.0 * abs(x - t))
    return {
        "flow": g * p * near(a, 0.6) * near(h, 0.6),
        "stable": h * d * (1 - a),
        "focus": near(a, 0.85) * (1 - h) * near(p, 0.4),
        "explore": p * (1 - a) * near(g, 0.6),
        "overload": near(a, 1.0) * (1 - d) * (1 - h),
        "apathy": (1 - g) * (1 - a) * (1 - p),
        "burnout": (1 - g) * a * (1 - p),
        "insight": g * p * (1 - a),
    }


def test_memberships_match_old_inline_formula():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        chem = rng.uniform(0.05, 1.45, size=5)
        new = _named_state_memberships(_state(*chem))
        old = _old_memberships(chem)
        for k in old:
            assert abs(new[k] - old[k]) < 1e-12, k


def test_memberships_vectorized_path_preserved():
    grid = np.random.default_rng(1).uniform(0.05, 1.45, size=(7, 5))
    vec = _named_state_memberships(grid)
    assert np.asarray(vec["flow"]).shape == (7,)


# ── balance_log ─────────────────────────────────────────────────────────


def test_balance_log_equals_ln_balance():
    # On a range where neither the denom floor nor the per-axis floor bind,
    # ln(balance()) and balance_log must agree exactly.
    rng = np.random.default_rng(2)
    for _ in range(500):
        chem = rng.uniform(0.2, 1.45, size=5)
        st = _state(*chem)
        assert abs(balance_log(st) - math.log(balance(st))) < 1e-9


def test_balance_log_zero_at_healthy():
    assert abs(balance_log(_state(1.0, 1.0, 1.0, 1.0, 1.0))) < 1e-12


# ── balance_contributions ─────────────────────────────────────────────────


def test_contributions_sum_to_balance_log():
    c = balance_contributions(_state(0.7, 0.4, 0.9, 0.6, 0.5))
    assert abs(sum(c["terms"].values()) - c["balance_log"]) < 1e-3


def test_contributions_guilty_axis_is_lowest_numerator():
    # ACh crashed → drags balance down → it's the «guilty» axis, band спад.
    c = balance_contributions(_state(0.6, 0.5, 0.6, 0.1, 0.5))
    assert c["dominant_axis"] == "ACh"
    assert c["direction"] == "down"
    assert c["band"] == "спад"
    assert c["dominant_value"] == 0.1


def test_contributions_guilty_axis_can_be_denominator():
    # GABA high (1.45) drags balance down harder than the mildly-low numerator
    # axes (0.82) → it's the guilty denom axis, and its value reads high.
    c = balance_contributions(_state(0.82, 0.9, 0.82, 0.82, 1.45))
    assert c["dominant_axis"] == "GABA"
    assert c["band"] == "спад"
    assert c["dominant_value"] == 1.45


def test_contributions_band_corridor():
    assert balance_contributions(_state(1.0, 1.0, 1.0, 1.0, 1.0))["band"] == "норма"
    assert balance_contributions(_state(1.4, 0.3, 1.4, 1.4, 0.3))["band"] == "перегрев"
    assert balance_contributions(_state(0.1, 1.4, 0.1, 0.1, 1.4))["band"] == "спад"


# ── named_state_binding ───────────────────────────────────────────────────


def test_binding_picks_smallest_factor():
    # flow wants NE≈0.6; NE=0.95 is the off-target (smallest) factor.
    b = named_state_binding(_state(0.9, 0.6, 0.95, 0.9, 0.5), "flow")
    assert b["axis"] == "NE"
    assert b["want"] == "≈0.6"
    assert b["factor"] < 0.5


def test_binding_unknown_name_falls_back_to_argmax():
    st = _state(0.9, 0.6, 0.95, 0.9, 0.5)
    b = named_state_binding(st, "nonsense")
    assert b["state"] == named_state(st)


# ── loop-engine log-symmetric homeostasis membership ───────────────────────


def test_near_balance_log_symmetric():
    # ×k and ÷k (equal-magnitude in log) score equally — the asymmetry fix.
    for k in (1.2, 1.5, 1.8):
        assert abs(_near_balance_log(math.log(k)) - _near_balance_log(-math.log(k))) < 1e-12


def test_near_balance_log_corridor_edges():
    assert _near_balance_log(0.0) == 1.0
    assert _near_balance_log(BALANCE_LOG_CORRIDOR) == 0.0       # balance = 2.0
    assert _near_balance_log(-BALANCE_LOG_CORRIDOR) == 0.0      # balance = 0.5
