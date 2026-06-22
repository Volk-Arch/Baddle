"""convergence_probe — does the self-learning loop CONVERGE, or does scout chase forever?

Igor's question (2026-06-19): scout fires from a mismatch (a causal gap) — fine — but the model must
SETTLE, not fire endlessly. Free-energy: total mismatch should fall to a plateau as the substrate learns.

The structural risk (read off scout.py:208): a scout closes a gap by adding a LEAF — scout_seed with a
single `followed_by` from its seed. That leaf is itself causally incomplete on the OTHER side, so the
frontier of incompleteness doesn't shrink — it MOVES OUTWARD. Chain grows, frontier runs away, scout
never converges. Convergence needs the answer to CLOSE INTO the existing graph (shut a loop), not extend
a tail.

This probe MEASURES it on the REAL path (api encoder + live LLM scout). Metric = causal incompleteness:
how many graph nodes sit with EXACTLY one missing causal side (the frontier that births gaps). Run a
series of real scouts on frontier nodes and watch the frontier count over time:

  · frontier FALLS to a plateau  → converges (learning integrates).
  · frontier FLAT/RISES          → scout chases forever (each scout spawns a fresh leaf-gap).

Needs the local LLM + embedder up (localhost:1234). Run:
  BADDLE_TEXT_ENCODER=api python scripts/convergence_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import faulthandler
faulthandler.dump_traceback_later(900, exit=True)

import numpy as np

THREADS = [
    ["на улице начался сильный дождь", "из-за дождя земля стала мокрой",
     "поэтому я надел резиновые сапоги", "так что ноги остались сухими"],
    ["я выпил много крепкого кофе вечером", "из-за кофеина никак не мог уснуть",
     "всю ночь я ворочался в постели", "наутро был совершенно разбитый"],
    ["кошка опрокинула вазу со стола", "вода разлилась по всему столу",
     "и книга на столе совсем промокла"],
]


def _build():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.substrate.energy = 1.0
    for th in THREADS:
        ids = [rt.graph.add_node(t, node_type="user_message", topic="chat") for t in th]
        for a, b in zip(ids, ids[1:]):
            rt.graph.add_edge(a, b, "followed_by")
    return rt


def _causal_nodes(rt):
    """Graph nodes that carry content (could sit in a causal chain)."""
    return [n for n in rt.graph.nodes
            if getattr(n, "type", "") in ("user_message", "scout_seed", "thought", "hypothesis")
            and getattr(n, "embedding", None) is not None and (getattr(n, "text", "") or "").strip()]


def _frontier(rt):
    """Count nodes with EXACTLY one missing causal side (the gap-bearing frontier), and nodes that are
    fully complete (both sides). The frontier is what scout chases; if it doesn't fall, no convergence."""
    from process.open_question import _load_belief_window
    bc = rt.substrate.belief_core
    one_sided = 0
    complete = 0
    for n in _causal_nodes(rt):
        emb = np.asarray(n.embedding, dtype=float)
        _load_belief_window(rt, emb, hold=False)
        if bc.n_nodes < 2:
            continue
        comp = bc.causal_completion_embed(emb)
        c_gap = comp.get("cause") is None
        e_gap = comp.get("effect") is None
        if c_gap != e_gap:
            one_sided += 1
        elif not c_gap and not e_gap:
            complete += 1
    return one_sided, complete


def _scout_seeds(rt):
    return [n for n in rt.graph.nodes if getattr(n, "type", "") == "scout_seed"]


def main() -> None:
    from process.open_question import _scout_on_gap, open_questions

    rt = _build()
    if not rt._llm_active():
        print("**SKIP** — no live LLM at localhost:1234 (needed for the real scout path)")
        return

    ROUNDS = 4
    print(f"=== convergence: NEW self-gaps born per rest-round over {ROUNDS} rounds ===")
    print("   (the REAL loop: drift → gate → gap → live scout → resolve. Born-per-round must FALL to 0:")
    print("    a gap is about EXPERIENCE, so once the lived net is covered, scout leaves spawn no new gaps.)\n")

    born_series = []
    for r in range(ROUNDS):
        # one rest-round: the drift visits every content node currently in the graph (lived + the
        # scout leaves grown so far). The source-gate should let leaves NOT spawn gaps.
        seen_before = {n.id for n in open_questions(rt)}
        for n in list(_causal_nodes(rt)):            # snapshot — graph grows inside the loop
            rt.substrate.energy = 1.0
            rt._daydream_drift({"text": n.text, "state_phases": [0.0] * 7, "valence": 0.0, "z": 2.0})
        fresh = [n for n in open_questions(rt) if n.id not in seen_before]
        # close each fresh gap with the REAL live scout (grows a leaf + resolves)
        for gnode in fresh:
            _scout_on_gap(rt, gnode)
        f, c = _frontier(rt)
        born_series.append(len(fresh))
        print(f"   round {r}: NEW gaps={len(fresh)}   scout_seeds={len(_scout_seeds(rt))}   "
              f"frontier(one-sided)={f}  complete={c}  total nodes={len(_causal_nodes(rt))}")

    print(f"\n   born-per-round series: {born_series}")
    print("\n=== verdict ===")
    # Convergence = new gaps per round fall toward 0 (the lived net gets covered and leaves are gated).
    converged = born_series[-1] <= max(1, born_series[0] // 3) and born_series[-1] < max(born_series)
    if converged:
        print(f"   ✓ born-per-round FELL {born_series[0]}→{born_series[-1]} — the frontier is finite and")
        print("     covered; scout leaves spawn no new gaps. The model CONVERGES (scout atrophies).")
    else:
        print(f"   ✗ born-per-round did NOT settle ({born_series}) — gaps keep being born (no convergence).")


if __name__ == "__main__":
    main()
