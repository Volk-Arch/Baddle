"""Zeigarnik probe — an open loop holds reactivation charge until it closes.

Biological frame (Lewin 1926 / Zeigarnik 1927): an unfinished intention holds a
*quasi-need* (a tension system) that keeps it ACCESSIBLE — unfinished tasks are
recalled ~2× better than finished ones; completing the task DISCHARGES the
tension and accessibility drops. This is a MEMORY/REACTIVATION effect first, a
mood effect second.

In Baddle that primitive — open-ness → pull-to-reactivate — already lives for
THOUGHTS: a hypothesis carries `node.alpha/beta`, and `_node_uncertainty`
(Beta-posterior variance) peaks for the un-closed (mid-belief, low evidence),
weighting `_pick_seed` so the substrate returns to what it hasn't settled.

Goals and tasks are unfinished intentions too — but their `node.alpha/beta`
stays at the dataclass default (2.5/2.5). Their REAL Beta lives in `extras`,
and it means a DIFFERENT thing (a prediction about whether the USER will
complete, read only by the UI `goal_belief` CI). So an open goal holds NO
reactivation charge: it pulls attention no harder than a closed one, and a
fresh goal looks *more settled* than a fresh thought. This probe measures that
gap (DIAGNOSIS), then asserts the corrected behaviour (TARGET).

Run from repo root:  python scripts/zeigarnik_probe.py
"""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from memory.graph import ActionGraph
from process.goals import add_goal, complete_goal, miss_goal
from process.scout import _node_uncertainty, _pick_seed
from process.tasks import add_task, complete_task


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


class _Thought:
    """A frontier thought node — the reactivation charge an open loop should match."""

    def __init__(self, a: float, b: float) -> None:
        self.alpha, self.beta = a, b
        self.embedding, self.text = [0.0], "x"


def main() -> None:
    g = ActionGraph()

    gid = add_goal(g, "написать главу книги")
    open_goal = g.get_node(gid)

    cid = add_goal(g, "сделанное дело")
    complete_goal(g, cid)            # substrate=None — outcome side-effects are guarded no-ops
    done_goal = g.get_node(cid)

    mid = add_goal(g, "просроченная цель")
    miss_goal(g, mid)
    missed_goal = g.get_node(mid)

    tid = add_task(g, "купить молоко")
    open_task = g.get_node(tid)

    dtid = add_task(g, "сделанная задача")
    complete_task(g, dtid)
    done_task = g.get_node(dtid)

    u_open = _node_uncertainty(open_goal)
    u_done = _node_uncertainty(done_goal)
    u_missed = _node_uncertainty(missed_goal)
    u_task = _node_uncertainty(open_task)
    u_task_done = _node_uncertainty(done_task)
    u_frontier = _node_uncertainty(_Thought(1.0, 1.0))

    print("=== measured: reactivation charge on open vs closed loops ===")
    print(f"  open goal      node-Beta α={open_goal.alpha} β={open_goal.beta} → uncertainty {u_open:.4f}")
    print(f"  completed goal node-Beta α={done_goal.alpha} β={done_goal.beta} → uncertainty {u_done:.4f}")
    print(f"  missed goal    node-Beta α={missed_goal.alpha} β={missed_goal.beta} → uncertainty {u_missed:.4f}")
    print(f"  open task      node-Beta α={open_task.alpha} β={open_task.beta} → uncertainty {u_task:.4f}")
    print(f"  done task      node-Beta α={done_task.alpha} β={done_task.beta} → uncertainty {u_task_done:.4f}")
    print(f"  fresh thought  (frontier 1,1)                  → uncertainty {u_frontier:.4f}")
    print(f"  [goal extras-Beta — SEPARATE UI belief about the user, not charge: "
          f"open α={open_goal.extras.get('alpha')} done α={done_goal.extras.get('alpha')}]")

    # Scout reactivation — the Zeigarnik asymmetry is per-item: an OPEN loop is
    # reactivated more than a CLOSED one. Test it head-to-head (1 open vs 1 done):
    # a closed loop keeps PARTIAL charge (Zeigarnik: finished ≈ half-recalled, not
    # zero), so the honest claim is «open > closed», not «open dwarfs a pile of
    # closed». A real pull draws the open loop well above the 50/50 toss.
    pool = [open_goal, done_goal]
    rng = random.Random(0)
    hits = sum(1 for _ in range(2000) if _pick_seed(pool, None, rng) is open_goal)

    print("\n=== TARGET: the open loop holds the charge, closing discharges it ===")
    t1 = u_open >= u_frontier * 0.9
    t2 = u_done < u_open * 0.6
    t3 = u_missed < u_open * 0.6
    t4 = u_task >= u_frontier * 0.9
    t5 = u_task_done < u_task * 0.6
    t6 = hits > 1200
    print(f"  T1 fresh open goal charged (≥ frontier):  {_ok(t1)}  ({u_open:.4f} vs {u_frontier:.4f})")
    print(f"  T2 completion discharges the goal:        {_ok(t2)}  ({u_done:.4f} < {u_open:.4f})")
    print(f"  T3 miss closes the loop too:              {_ok(t3)}  ({u_missed:.4f} < {u_open:.4f})")
    print(f"  T4 fresh open task charged:               {_ok(t4)}  ({u_task:.4f} vs {u_frontier:.4f})")
    print(f"  T5 completion discharges the task:        {_ok(t5)}  ({u_task_done:.4f} < {u_task:.4f})")
    print(f"  T6 open loop out-pulls a closed one:      {_ok(t6)}  ({hits}/2000 open vs done, 50/50≈1000)")

    checks = [t1, t2, t3, t4, t5, t6]
    npass = sum(bool(x) for x in checks)
    print(f"\n=== {npass}/{len(checks)} target checks passed ===")
    sys.exit(0 if npass == len(checks) else 1)


if __name__ == "__main__":
    main()
