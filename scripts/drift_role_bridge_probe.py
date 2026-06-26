"""drift_role_bridge_probe — does a structural analogy surface in the DRIFT? (slice: блуждание)

Igor 2026-06-24. _maybe_role_bridge wires the topology channel into the daydream drift: from a drifting
thought, role_match finds a role-mate in another domain (папа → солнце) and surfaces its carrier node — a
spontaneous structural analogy at rest, orthogonal to the causal/phase wander. This drives it directly:
fill a graph with role-mates across domains, drift on «папа», and check the role-mate (солнце) surfaces,
once (dedup converges).

Run (real embedder):  python scripts/drift_role_bridge_probe.py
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
from process.role_topology import accumulate_cooc  # noqa: E402

DOMAINS = {
    "семья":   dict(centre="папа",    periph=["мама", "сын", "дочь"]),
    "система": dict(centre="солнце",  periph=["земля", "марс", "юпитер"]),
    "страна":  dict(centre="столица", periph=["город", "регион", "село"]),
}


def main() -> None:
    rt = Runtime(auto_load=False)
    corpus = []
    for d in DOMAINS.values():
        for p in d["periph"]:
            corpus += [f"{d['centre']} {p}"] * 3
        corpus.append(f"{d['centre']} " + " ".join(d["periph"]))
    # co-occ via accumulate_cooc, NOT ingest_text_to_wave — the full ingest triggers autonomic activity
    # (briefings / inner voice) that generates text and pollutes a word's co-occ non-deterministically, so
    # role_match flips between runs (Igor: «фоном забивается»). Tests stay isolated + fast + deterministic;
    # the live ingest path is covered by live_topology_probe and the end-to-end preview.
    for s in corpus:
        rt.graph.add_node(s, node_type="user_message", topic="chat")
    accumulate_cooc(rt, corpus)

    events = []
    _orig_emit = rt._emit_event
    rt._emit_event = lambda kind, payload: (events.append((kind, payload)) if kind == "role_bridge" else None)
    rt.substrate.energy = 1.0

    drift_thought = "папа заботится о детях каждый день"
    print(f"drift thought: «{drift_thought}»")
    rt._maybe_role_bridge(drift_thought)
    print(f"role_bridge events: {events}")
    kin_edges = rt.graph.get_edges("role_kin")
    kin_texts = [(rt.graph.get_node(a).text, rt.graph.get_node(b).text) for a, b in kin_edges]
    print(f"role_kin edges (persisted): {kin_texts}")

    # dedup: a second drift on the same pair shouldn't re-surface
    before = len(events)
    rt._maybe_role_bridge(drift_thought)
    deduped = len(events) == before

    print("\n── verdict ──")
    fired = bool(events)
    src_mate = (events[0][1].get("src"), events[0][1].get("mate")) if fired else (None, None)
    surfaced_node = rt.graph.get_node(events[0][1]["node_id"]).text if fired else None
    cross_domain = fired and src_mate[1] in {"солнце", "столица"}      # role-mate is another domain's centre
    persisted = bool(kin_edges)
    print(f"   fired: {fired}  src→mate: {src_mate}  surfaced: «{surfaced_node}»")
    print(f"   cross-domain role-mate: {cross_domain}   dedup on repeat: {deduped}   persisted (role_kin): {persisted}")
    ok = fired and cross_domain and deduped and persisted
    print("   " + (
        "BLUЖDANIE + PERSISTENCE LIVE — the drift on «папа» surfaced a role-mate from another domain as a\n"
        "   spontaneous structural analogy (by FORM not meaning), converged (dedup), and the connection was\n"
        "   KEPT as a role_kin edge — recalled directly later. The topology channel wanders at rest and remembers."
        if ok else
        "NOT firing — " + ("no role-bridge surfaced. " if not fired else "")
        + ("role-mate wasn't a cross-domain centre. " if fired and not cross_domain else "")
        + ("no dedup on repeat. " if not deduped else "")
        + ("connection not persisted as role_kin. " if fired and not persisted else "")))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
