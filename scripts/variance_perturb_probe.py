"""variance_perturb_probe — gap B: long-period variance_shrink → gentle perturb_K.

The INFLUENCE side of the biological-antenna observable (slow sibling of
fragility→converge_K): when the substrate's posteriors over-tighten at week scale
(`variance_shrink`), a gentle perturb_K shakes the coupling so it stays foolish.

Three checks (§5 «verify the EFFECT, not the proxy»):
  1. DETECTION  — the observer fires `variance_shrink` on a shrinking posterior var.
  2. EFFECT     — perturb_K LOOSENS (adds K-disorder + dips sync R); it does NOT
                  tighten (the §5 trap = a mechanism that did the opposite). A/B
                  against its sibling converge_K, which DOES tighten.
  3. WIRING     — maybe_tick actually calls perturb_K when variance_shrink fires,
                  with magnitude = converge_K_gain × shrink.

NOT verified (honest): whether week-scale anti-rigidity HELPS over a week — that
is a paradigm bet (not live-verifiable), endorsed by the 2026-05-25 audit.

Run (no server, no embedder):  python scripts/variance_perturb_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.phase_dynamics import PhaseDynamics, kuramoto_order_parameter
from process.long_period_observer import LongPeriodObserver, maybe_tick

CONVERGE_K_GAIN = 0.11  # mirrors Runtime.converge_K_gain (structural K-nudge gain)
_fails = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global _fails
    print(f"  {'OK ' if ok else 'XX '} {name}{(' - ' + detail) if detail else ''}")
    if not ok:
        _fails += 1


class _P:
    """Minimal posterior stub (mean / variance)."""
    def __init__(self, mean: float, variance: float):
        self.mean = float(mean)
        self.variance = float(variance)


def _fresh_observer() -> LongPeriodObserver:
    """Timescale-compressed observer so a week-scale signal fires in two samples."""
    return LongPeriodObserver(
        sample_interval_seconds=0.0, analysis_interval_seconds=0.0,
        window_seconds=1e12, min_samples_for_analysis=2, emit_cooldown_seconds=0.0,
    )


def _coupled(seed: int, k: float = 0.20, omega_spread: float = 0.10) -> PhaseDynamics:
    """A modestly-coupled ring with a controlled (small) frequency spread, so the
    baseline partially syncs and there is headroom to loosen / tighten."""
    pd = PhaseDynamics(n_phases=24, seed=seed)
    pd.omega = np.random.default_rng(seed).normal(0.0, omega_spread, 24)
    pd.K[:] = k
    np.fill_diagonal(pd.K, 0.0)
    return pd


def _offdiag(K: np.ndarray) -> np.ndarray:
    return K[~np.eye(K.shape[0], dtype=bool)]


# ── 1. DETECTION ─────────────────────────────────────────────────────────────
print("1. observer detects variance_shrink")
obs_engine = _fresh_observer()
# mean + balance held constant → balance_drift / axis_drift = 0; only variance moves
obs_engine.maybe_sample(ts=0.0, posteriors={"gain": _P(0.5, 0.10)}, balance=0.0)
obs_engine.maybe_sample(ts=10.0, posteriors={"gain": _P(0.5, 0.02)}, balance=0.0)
obs = obs_engine.maybe_analyze(ts=20.0)
ok = obs is not None and obs.kind == "variance_shrink"
check("variance_shrink fired", ok,
      f"{obs.details['from_var']:.3f}->{obs.details['to_var']:.3f}" if ok else str(obs))
shrink = ((obs.details["from_var"] - obs.details["to_var"]) / obs.details["from_var"]) if ok else 0.0
check("shrink fraction in (0.5, 1]", 0.5 < shrink <= 1.0, f"shrink={shrink:.2f}")

mag = CONVERGE_K_GAIN * shrink  # the magnitude the real coupling would apply

# ── 2. EFFECT — perturb loosens, converge tightens (§5 A/B) ──────────────────
print("2. perturb_K loosens (vs converge_K tightens)")

# 2a. K structure (deterministic): perturb injects disorder, converge raises mean
base = _coupled(seed=3)
std0, mean0 = _offdiag(base.K).std(), _offdiag(base.K).mean()
pd_p = _coupled(seed=3); pd_p.perturb_K(magnitude=mag, rng=np.random.default_rng(7))
pd_c = _coupled(seed=3); pd_c.converge_K(magnitude=mag)
check("perturb raises K-disorder (std up)", _offdiag(pd_p.K).std() > std0 + 1e-6,
      f"std {std0:.3f}->{_offdiag(pd_p.K).std():.3f}")
check("perturb does NOT tighten (mean ~flat)", _offdiag(pd_p.K).mean() <= mean0 + 0.02,
      f"mean {mean0:.3f}->{_offdiag(pd_p.K).mean():.3f}")
check("converge tightens (mean up)", _offdiag(pd_c.K).mean() > mean0 + 1e-6,
      f"mean {mean0:.3f}->{_offdiag(pd_c.K).mean():.3f}")

# 2b. Dynamical: from a settled state, perturb dips sync R; converge holds/raises it.
# Averaged over seeds to wash out the noise injection's variance.
def _settled_R(nudge: str | None, perturb_seed: int = 7) -> float:
    pd = _coupled(seed=3, k=0.06, omega_spread=0.7)   # near-critical -> partial sync
    ph = np.random.default_rng(11).normal(0.0, 0.05, 24)
    for _ in range(800):                               # settle (near-critical is slow)
        ph = pd.step(ph)
    if nudge == "perturb":
        pd.perturb_K(magnitude=mag, rng=np.random.default_rng(perturb_seed))
    elif nudge == "converge":
        pd.converge_K(magnitude=mag)
    rs = []
    for _ in range(120):                               # post-nudge averaging window
        ph = pd.step(ph)
        rs.append(kuramoto_order_parameter(ph))
    return float(np.mean(rs))

r_ctrl = _settled_R(None)
r_pert = float(np.mean([_settled_R("perturb", s) for s in (7, 8, 9, 10, 11)]))
r_conv = _settled_R("converge")
print(f"     R(ctrl)={r_ctrl:.3f}  R(perturb avg)={r_pert:.3f}  R(converge)={r_conv:.3f}")
check("baseline is partial-sync (headroom 0.3<R<0.9)", 0.3 < r_ctrl < 0.9,
      f"R_ctrl={r_ctrl:.3f} (else dynamical test is inconclusive)")
check("perturb loosens vs converge (R_pert < R_conv)", r_pert < r_conv,
      f"{r_pert:.3f} < {r_conv:.3f}")
check("perturb does not tighten (R_pert <= R_ctrl + tol)", r_pert <= r_ctrl + 0.02,
      f"{r_pert:.3f} <= {r_ctrl:.3f}")

# ── 3. WIRING — maybe_tick fires perturb_K on variance_shrink ────────────────
print("3. maybe_tick wires variance_shrink -> perturb_K")

class _PD:
    def __init__(self):
        self.calls: list[float] = []
    def perturb_K(self, magnitude: float = 0.1, rng=None):
        self.calls.append(float(magnitude))

class _Sub:
    def __init__(self):
        self.phase_dynamics = _PD()
        self.posteriors = {"gain": _P(0.5, 0.02)}

class _Loop:
    ts = 100.0
    class _S:  # bare state object — balance() is monkeypatched below
        ...
    state = _S()

class _RT:
    """Minimal stub exposing only what maybe_tick touches."""
    converge_K_gain = CONVERGE_K_GAIN
    def __init__(self):
        self.substrate = _Sub()
        self.loop = _Loop()
        self.long_period_observer = _fresh_observer()
        self.long_period_observer.maybe_sample(ts=0.0, posteriors={"gain": _P(0.5, 0.10)}, balance=0.0)
        self.long_period_observer.maybe_sample(ts=10.0, posteriors={"gain": _P(0.5, 0.02)}, balance=0.0)
        self.events: list[tuple] = []
    def _emit_event(self, kind, payload):
        self.events.append((kind, payload))
    def _stage_observation_draft(self, _obs):
        return None

# maybe_tick does `from core.projections import balance` at call time — patch it so
# the stub state (no body) yields a constant balance (→ no balance_drift signal).
import core.projections as _proj  # noqa: E402
_proj.balance = lambda _state: 0.0

rt = _RT()
maybe_tick(rt)
check("biological_antenna emitted (analyze fired)",
      any(k == "biological_antenna" for k, _ in rt.events))
calls = rt.substrate.phase_dynamics.calls
check("perturb_K called exactly once", len(calls) == 1, f"calls={calls}")
if len(calls) == 1:
    check("magnitude = converge_K_gain x shrink", abs(calls[0] - mag) < 1e-9,
          f"{calls[0]:.4f} ~ {mag:.4f}")

print()
if _fails:
    print(f"XX {_fails} check(s) FAILED")
    sys.exit(1)
print("OK all checks passed - gap B: mechanism loosens (not tightens); "
      "week-scale benefit is a paradigm bet.")
