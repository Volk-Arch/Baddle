"""regime_convergence_probe — do the named-state regimes CONVERGE, or flicker?

Igor: «проверить сходимость режимов». The substrate's continuous chem motion projects onto 8 fuzzy
named states (flow/stable/focus/explore/overload/apathy/burnout/insight). The raw argmax flickers at
bucket boundaries even when the substrate's «character» is stable — the drift Igor flagged 2026-05-16
(«то фокус то защита»). The fix lives in two layers (process/projection_smoothing + runtime._smoothed_
named_state): an EMA over proximities + a LEAKY-integrator hysteresis (a challenger commits only on a
NET lead; a 50/50 tie holds the label). This probe drives the REAL smoothing path and checks it:

  A. STABLE state → the label converges to one regime and holds (no flips).
  B. NEAR-TIE oscillation (two regimes ~equal, raw argmax flips every tick) → the smoothed label does
     NOT flicker (leaky integrator holds — the «focus 0.31 ↔ burnout 0.30» case that starved before).
  C. REAL shift (one regime clearly takes over) → the label DOES move, exactly once, within a bounded
     number of ticks (converges to the new regime, doesn't get stuck on the old).

Exit nonzero if a stable state flickers, a near-tie flickers, or a real shift never commits / oscillates.

Run:  python scripts/regime_convergence_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _prox(**weights):
    """A raw proximity dict over NAMED_STATES — given weights, rest tiny, normalised."""
    from core.projections import NAMED_STATES
    base = {n: 0.01 for n in NAMED_STATES}
    base.update(weights)
    tot = sum(base.values())
    return {n: v / tot for n, v in base.items()}


def _run(rt, observations):
    """Feed a sequence of RAW proximity observations through the real EMA + smoothed-label path,
    returning the smoothed label at each tick (exactly what the UI/decision layer sees)."""
    from process.projection_smoothing import _ema_dict, DEFAULT_EMA_ALPHA
    labels = []
    for obs in observations:
        rt._named_state_prox_ema = _ema_dict(rt._named_state_prox_ema, obs, DEFAULT_EMA_ALPHA)
        labels.append(rt._smoothed_named_state())
    return labels


def _flips(labels):
    return sum(1 for a, b in zip(labels, labels[1:]) if a != b)


def main() -> None:
    from api.runtime import Runtime
    from process.projection_smoothing import NAMED_STATE_HYSTERESIS_TICKS

    fails = []

    # ── A. stable state converges and holds ──
    print("=== A. stable state → one regime, holds ===")
    rt = Runtime(auto_load=False)
    labels = _run(rt, [_prox(flow=0.6, focus=0.2)] * 60)
    settled = labels[-1]
    # converged once committed; after commit, zero flips
    commit_i = next((i for i, l in enumerate(labels) if l == "flow"), None)
    tail_flips = _flips(labels[commit_i:]) if commit_i is not None else 99
    print(f"   label → {settled!r}, committed at tick {commit_i}, flips after = {tail_flips}   "
          f"{_ok(settled == 'flow' and tail_flips == 0)}")
    if settled != "flow" or tail_flips != 0:
        fails.append("A: stable state did not converge to a single held regime")

    # ── B. near-tie oscillation must NOT flicker ──
    print("\n=== B. near-tie (focus↔burnout, raw flips every tick) → smoothed holds ===")
    rt = Runtime(auto_load=False)
    osc = []
    for i in range(80):
        osc.append(_prox(focus=0.31, burnout=0.30) if i % 2 == 0
                   else _prox(focus=0.30, burnout=0.31))
    labels = _run(rt, osc)
    f = _flips(labels)
    # the raw argmax flips ~80 times; the smoothed label must barely move (EMA → one side, held)
    print(f"   smoothed flips over 80 oscillating ticks: {f}   (raw would be ~79)   {_ok(f <= 2)}")
    print(f"   settled on: {labels[-1]!r}")
    if f > 2:
        fails.append(f"B: near-tie flickered ({f} flips) — leaky hysteresis not holding")

    # ── C. real shift commits once, within bounded ticks ──
    print("\n=== C. real shift (flow → burnout) → moves once, bounded ===")
    rt = Runtime(auto_load=False)
    seq = [_prox(flow=0.6, focus=0.2)] * 40 + [_prox(burnout=0.7, overload=0.2)] * 60
    labels = _run(rt, seq)
    transitions = _flips(labels)
    moved_to = labels[-1]
    # find when it committed to burnout after the shift at tick 40
    after = labels[40:]
    commit_after = next((i for i, l in enumerate(after) if l == "burnout"), None)
    bound = NAMED_STATE_HYSTERESIS_TICKS + 25      # hysteresis + EMA lag headroom
    ok_c = (moved_to == "burnout" and commit_after is not None
            and commit_after <= bound and transitions <= 2)
    print(f"   {labels[0]!r} → {moved_to!r}; committed {commit_after} ticks after shift "
          f"(≤{bound}); total transitions={transitions}   {_ok(ok_c)}")
    if not ok_c:
        fails.append("C: real shift didn't commit once within bounds (stuck or oscillating)")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — regimes don't converge cleanly:")
        for x in fails:
            print(f"    ✗ {x}")
        sys.exit(1)
    print("  PASS — stable states hold, near-ties don't flicker, real shifts commit once.")
    print("  The named-state regimes converge (EMA + leaky-integrator hysteresis).")


if __name__ == "__main__":
    main()
