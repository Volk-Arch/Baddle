"""graph_word_index_probe — does the inverted word→ids index return EXACTLY what the old O(all nodes) scan did?

Igor 2026-06-25 (big-graph optimisation). The topology slice-2 used to find mate-carrier nodes by scanning
every graph node each turn (`for cnode in rt.graph.nodes`), violating F11 «one walk per turn». ActionGraph now
keeps an inverted index word→{node ids}; `nodes_with_words` looks up O(query + hits) instead. This probe pins
the index to the scan it replaces — same nodes, same filters — so the optimisation is provably behaviour-neutral:

  1. EQUIVALENCE — for many random word-queries, nodes_with_words(words, types) == the brute-force scan.
  2. LIVENESS — a deleted / archived node drops out (scope-filtered at lookup, not maintained on the index).
  3. ROUND-TRIP — to_dict → from_dict rebuilds the index; lookups match the original. Persistence rebuild too.

No embedder, no LLM — pure graph.  Run:  python scripts/graph_word_index_probe.py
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

from memory.graph import ActionGraph, _index_tokens  # noqa: E402

TYPES = ("user_message", "baddle_response", "wave_response")

TEXTS = [
    ("солнце в центре системы, земля и марс по орбитам", "user_message"),
    ("папа в центре семьи, мама и сын рядом", "user_message"),
    ("столица в центре страны", "baddle_response"),
    ("ядро держит атом, протон и электрон", "wave_response"),
    ("вожак в центре стаи волков", "user_message"),
    ("просто служебная заметка без ролей", "thought"),          # wrong type — must be filtered out
    ("солнце греет камень днём", "baddle_response"),
    ("галактика держит звёзды и планеты", "user_message"),
]


def brute(graph, words, types):
    """The OLD logic: scan every node, keep live + typed nodes whose tokens intersect `words`."""
    out = []
    wset = set(words)
    for n in graph.nodes:
        if (getattr(n, "scope", "graph") == "graph"
                and getattr(n, "type", "") in types
                and wset & _index_tokens(getattr(n, "text", ""))):
            out.append(n.id)
    return sorted(out)


def main() -> None:
    g = ActionGraph()
    ids = [g.add_node(t, node_type=ty) for t, ty in TEXTS]

    queries = [
        {"солнце"}, {"центре"}, {"ядро", "атом"}, {"папа", "звёзды"},
        {"солнце", "галактика", "столица"}, {"камень"}, {"заметка"}, {"нетакого"},
    ]
    checks = []
    for q in queries:
        idx_res = sorted(g.nodes_with_words(q, types=TYPES))
        scan_res = brute(g, q, TYPES)
        checks.append((f"lookup == scan for {sorted(q)}", idx_res == scan_res, idx_res, scan_res))

    # Liveness — delete one node, archive another; both must vanish from lookups.
    g.delete_node(ids[0])                       # «солнце … системы» (user_message)
    g.nodes[ids[6]].scope = "archived"          # «солнце греет камень» (baddle_response)
    after = sorted(g.nodes_with_words({"солнце"}, types=TYPES))
    checks.append(("deleted + archived nodes drop from lookup", after == brute(g, {"солнце"}, TYPES), after, brute(g, {"солнце"}, TYPES)))

    # Round-trip — to_dict → from_dict rebuilds the index identically.
    g2 = ActionGraph.from_dict(g.to_dict())
    rt_ok = all(
        sorted(g2.nodes_with_words(q, types=TYPES)) == sorted(g.nodes_with_words(q, types=TYPES))
        for q in queries
    )
    checks.append(("from_dict rebuild matches", rt_ok, None, None))
    # And the rebuilt index is non-empty (it actually rebuilt, not silently empty).
    checks.append(("rebuilt index non-empty", bool(g2._word_index), None, None))

    print("── word-index vs full scan ──")
    ok_all = True
    for label, ok, *detail in checks:
        ok_all = ok_all and ok
        line = f"   {'✓' if ok else '✗'}  {label}"
        if not ok and detail and detail[0] is not None:
            line += f"   (index {detail[0]} vs scan {detail[1]})"
        print(line)

    print("\n   " + (
        "INDEX IS BEHAVIOUR-NEUTRAL — the word→ids lookup returns exactly the nodes the O(all nodes) scan did\n"
        "   (same liveness + type filters), survives a save/load rebuild, and is now O(query + hits). The\n"
        "   topology channel scales to a large graph without re-walking it every turn."
        if ok_all else
        "MISMATCH — the index diverged from the scan (see ✗ above); the optimisation is NOT behaviour-neutral."))
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
