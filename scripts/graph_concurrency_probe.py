"""Graph concurrency probe — add_node is thread-safe.

The auto-tick daemon (scout/REM add_node) and the Flask request handlers
(chat/goals/tasks add_node) call add_node on ONE shared graph from DIFFERENT
threads. The id-assignment `new_id = len(nodes)` and the `append` are two
bytecodes — not atomic under the GIL — so a concurrent add can interleave:
two nodes get the SAME id AND node.id drifts from its list index. That breaks
`get_node(id)` (it indexes by position), so every `/<int:task_id>` /
`/<int:goal_id>` endpoint 404s or hits the wrong node on a live server.

(The original guess was physical prune removal — but delete_node is soft
(scope='deleted', no shift), so the real cause is the concurrent add, not
pruning.)

This hammers add_node from many threads at once and asserts the invariant.
Without the lock c2/c3 fail (duplicate ids / id≠index); with it, all pass.

Run from repo root:  python scripts/graph_concurrency_probe.py
"""
from __future__ import annotations

import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from memory.graph import ActionGraph


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    g = ActionGraph()
    n_threads, per = 8, 250
    total = n_threads * per
    barrier = threading.Barrier(n_threads)

    def worker(tag: int) -> None:
        barrier.wait()                       # release together → maximal contention
        for i in range(per):
            g.add_node(f"t{tag}-{i}")

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ids = [n.id for n in g.nodes]
    c1 = len(g.nodes) == total                                  # no lost appends
    c2 = len(set(ids)) == total                                 # ids all unique (no race dup)
    c3 = all(i == n.id for i, n in enumerate(g.nodes))          # id == index invariant
    c4 = all(g.get_node(i) is not None and g.get_node(i).id == i
             for i in range(total))                            # get_node(id) lands right

    print(f"=== add_node under {n_threads} threads × {per} (concurrent) ===")
    print(f"   nodes created : {len(g.nodes)}/{total}        {_ok(c1)}")
    print(f"   ids unique    : {len(set(ids))}/{total}        {_ok(c2)}")
    print(f"   id == index   : {_ok(c3)}")
    print(f"   get_node(id)  : {_ok(c4)}")

    # Tombstone — delete frees the heavy content (embedding+extras) but keeps the
    # slot (id==index) and the edges (by id).
    g.get_node(5).embedding = [0.1] * 768
    g.get_node(5).extras = {"phases_at_creation": [0.0] * 64}
    g.add_edge(0, 5, "supports")
    g.delete_node(5)
    d5 = g.get_node(5)
    c5 = d5 is not None and d5.scope == "deleted" and d5.embedding is None and not d5.extras
    c6 = all(i == n.id for i, n in enumerate(g.nodes))                    # no shift after delete
    c7 = [0, 5] in [list(p) for p in g.edges.get("supports", [])]        # edge (by id) intact
    print(f"\n=== tombstone: free content, keep slot + edges ===")
    print(f"   content freed (embedding/extras): {_ok(c5)}")
    print(f"   no index shift after delete:      {_ok(c6)}")
    print(f"   edge (by id) survives tombstone:  {_ok(c7)}")

    checks = [c1, c2, c3, c4, c5, c6, c7]
    print(f"\n=== {sum(checks)}/{len(checks)} checks passed ===")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
