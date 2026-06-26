"""role_kin_use_probe — does recall USE a persisted role_kin edge? (closes persist→use)

Igor 2026-06-24. The drift persists a structural analogy as a role_kin edge (_maybe_role_bridge). This checks
the OTHER half: in chat.execute, recall pulls the linked node DIRECTLY from a role_kin edge — без re-deriving
via role_match. Isolated: no co-occ accumulated (role_match returns nothing), only the hand-planted edge, so
a hit proves role_kin USE itself.

Run (real embedder):  python scripts/role_kin_use_probe.py
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime  # noqa: E402
from process.chat import execute  # noqa: E402


def main() -> None:
    rt = Runtime(auto_load=False)
    papa = rt.graph.add_node("папа мама сын дочь", node_type="user_message", topic="chat")
    stol = rt.graph.add_node("столица город регион село", node_type="user_message", topic="chat")
    rt.graph.add_node("дождь холодный осенний день", node_type="user_message", topic="chat")
    rt.graph.add_edge(papa, stol, "role_kin")    # persisted analogy, as the drift would have left it

    execute(rt, "папа учит детей дома вечером", wave_only=True)
    ret = rt._last_rag_cache.get("retrieved", [])
    ids = [nid for nid, _ in ret]
    print("retrieved:", [(rt.graph.get_node(n).text[:24] if rt.graph.get_node(n) else "?") for n in ids])

    pulled = stol in ids
    print("\n── verdict ──")
    print(f"   столица node pulled via role_kin edge: {pulled}")
    print("   " + (
        "PERSIST→USE CLOSED — recall pulled the role-mate node straight from the persisted role_kin edge,\n"
        "   no role_match re-derivation. The analogy found at rest is now recalled directly. Full cycle live:\n"
        "   recall · drift · persist · recall-from-memory."
        if pulled else
        "FAIL — role_kin edge wasn't used in recall (the input word's carrier didn't match, or the edge path "
        "didn't fire)."))
    if not pulled:
        sys.exit(1)


if __name__ == "__main__":
    main()
