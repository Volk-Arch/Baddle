"""Agency probe — verify the action→outcome→feedback loop is now FED.

Run from repo root:  python scripts/agency_probe.py

Background: the machinery (action_log.outcome_rpe slot, the prospective brake
`_check_prospective_outcome_rpe`, the felt-sense agency axis via
`_pending_felt_agency`) was built but DORMANT — no producer ever wrote an
action's outcome. `_record_action` fired twice, never with an outcome, so the
brake iterated an all-None column and the agency axis only decayed.

This probe drives the producer (now wired into the dialog/task RPE paths) and
checks, with no LLM:
  A. emission logs a "respond" action and holds it pending its outcome.
  B. the reply's dialog-RPE feeds the agency axis AND backfills the entry.
  C. a stale/None RPE neither feeds agency nor backfills (honest: outcome unknown).
  D. an empty emission clears the pending hold.
  E. a task outcome also feeds the agency axis.
  F. the fed evidence actually reaches the felt-sense agency axis (felt[1] moves,
     precision[1] climbs, the pending slot is consumed by the tick).
  G. the prospective brake's input column is now POPULATED (non-None outcomes
     exist + query_similar surfaces them) — was structurally impossible before.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from api.runtime import Runtime


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    rt = Runtime(auto_load=False)
    rng = np.random.default_rng(0)

    print("=== A. emission logs a 'respond' action, held pending ===")
    n_before = len(rt.action_log)
    rt._track_response_for_dialog_rpe("Привет, как ощущения?")
    entry = rt._pending_outcome_entry
    a1 = entry is not None and entry.action == "respond"
    a2 = entry is not None and entry.outcome_rpe is None
    a3 = len(rt.action_log) == n_before + 1
    print(f"   pending entry is 'respond':     {_ok(a1)}  ({entry.action if entry else None!r})")
    print(f"   outcome still unknown (None):   {_ok(a2)}")
    print(f"   action_log grew by one:         {_ok(a3)}  ({n_before}->{len(rt.action_log)})")

    print("\n=== B. reply RPE feeds agency + backfills the entry ===")
    rt.loop._pending_felt_agency = None
    rt._apply_dialog_feedback(0.9)        # delta = 0.9 - 0.5 = +0.4 (effective)
    b1 = abs((rt.loop._pending_felt_agency or 0.0) - 0.4) < 1e-9
    b2 = entry is not None and abs((entry.outcome_rpe or 0.0) - 0.4) < 1e-9
    b3 = rt._pending_outcome_entry is None
    print(f"   agency axis fed delta=+0.4:     {_ok(b1)}  ({rt.loop._pending_felt_agency})")
    print(f"   entry.outcome_rpe backfilled:   {_ok(b2)}  ({entry.outcome_rpe if entry else None})")
    print(f"   pending hold cleared:           {_ok(b3)}")

    print("\n=== C. stale/None RPE: no agency, no backfill, hold retained ===")
    rt._track_response_for_dialog_rpe("вторая реплика")
    entry2 = rt._pending_outcome_entry
    rt.loop._pending_felt_agency = None
    rt._apply_dialog_feedback(None)       # user paused / first turn → no outcome
    c1 = rt.loop._pending_felt_agency is None
    c2 = entry2 is not None and entry2.outcome_rpe is None
    c3 = rt._pending_outcome_entry is entry2     # still pending (not cleared)
    print(f"   agency untouched (None):        {_ok(c1)}")
    print(f"   entry NOT backfilled:           {_ok(c2)}")
    print(f"   hold retained for next reply:   {_ok(c3)}")

    print("\n=== D. empty emission clears the pending hold ===")
    rt._track_response_for_dialog_rpe("")
    d1 = rt._pending_outcome_entry is None
    print(f"   pending hold is None:           {_ok(d1)}")

    print("\n=== E. task outcome feeds the agency axis ===")
    rt.loop._pending_felt_agency = None

    class _Node:
        extras = {"expected_success": 0.7}        # no deadline → actual 1.0
    rpe = rt._attribute_task_rpe(_Node(), "complete")   # rpe = 1.0 - 0.7 = +0.3
    e1 = rpe is not None and abs(rpe - 0.3) < 1e-9
    e2 = abs((rt.loop._pending_felt_agency or 0.0) - 0.3) < 1e-9
    print(f"   task rpe computed +0.3:         {_ok(e1)}  ({rpe})")
    print(f"   agency axis fed +0.3:           {_ok(e2)}  ({rt.loop._pending_felt_agency})")

    print("\n=== F. fed evidence reaches the felt-sense agency axis ===")
    rt2 = Runtime(auto_load=False)
    rng2 = np.random.default_rng(1)
    felt1_before = float(rt2.substrate.felt[1])
    prec1_before = float(rt2.substrate.felt_precision[1])
    for _ in range(300):
        rt2._track_response_for_dialog_rpe("реплика")
        rt2._apply_dialog_feedback(0.15)   # delta = -0.35 (repeatedly ineffective)
        rt2.loop.tick(rng=rng2)
    felt1_after = float(rt2.substrate.felt[1])
    prec1_after = float(rt2.substrate.felt_precision[1])
    consumed = rt2.loop._pending_felt_agency is None
    f1 = felt1_after < felt1_before - 1e-4         # agency felt drifts negative
    f2 = prec1_after > prec1_before                # precision (evidence) climbs
    print(f"   felt[1] agency dropped:         {_ok(f1)}  ({felt1_before:.4f} -> {felt1_after:.4f})")
    print(f"   precision[1] climbed (evidence):{_ok(f2)}  ({prec1_before:.1f} -> {prec1_after:.1f})")
    print(f"   tick consumed the pending slot: {_ok(consumed)}")

    print("\n=== G. prospective brake input is now POPULATED ===")
    fed = [e for e in rt2.action_log.recent(500) if e.outcome_rpe is not None]
    hits = rt2.action_log.query_similar(
        rt2._current_phase_signature(), k=10, metric="circular",
    )
    g1 = len(fed) > 0
    g2 = len(hits) > 0
    print(f"   entries carrying an outcome:    {_ok(g1)}  ({len(fed)} with outcome_rpe)")
    print(f"   query_similar surfaces them:    {_ok(g2)}  ({len(hits)} hits)")
    print("   -> before this change: 0 entries ever carried an outcome, so the")
    print("      brake's aggregation always early-returned. Now it has signal.")

    checks = [a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, e1, e2, f1, f2, consumed, g1, g2]
    print(f"\n=== {sum(checks)}/{len(checks)} checks passed ===")


if __name__ == "__main__":
    main()
