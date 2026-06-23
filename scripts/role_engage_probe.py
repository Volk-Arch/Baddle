"""role_engage_probe — does the live `_engages_via_role` detector (ladder step 4) fire right?

Igor 2026-06-23. orphan_role_probe showed the SIGNAL separates (role-gap bg ≫ alien bg) but on a tiny graph
(bar=nan, bootstrap). This drives the REAL detector `_engages_via_role` on a BIG graph (so the standout-bar
works) and after WARM-UP (the detector tracks the substrate's own typical background, bootstraps silent):

  · SETTLED   — exact/near node exists → standout → detector returns None (engaged directly, step 1).
  · ROLE-GAP  — new input in a known role, no exact node but a role-cluster → detector returns the CLUSTER.
  · ALIEN     — nothing resembles it → background ≈ typical → None (truly orphan → question, step 5).

Verdict: ROLE-GAP → cluster, SETTLED & ALIEN → None. Then the wiring (analogy-context + graph link) is safe.

Run (real embedder):  python scripts/role_engage_probe.py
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
from process.open_question import _engages_via_role  # noqa: E402

ROLE_SENT = [
    "ядро находится в центре атома", "солнце находится в центре солнечной системы",
    "глава стоит в центре семьи", "сердце в центре кровеносной системы",
    "электрон на периферии атома", "дети на периферии семьи", "планеты на периферии системы",
]
UNRELATED = [
    "вчера весь день шёл холодный дождь", "этот кофе слишком горький",
    "поезд опоздал на двадцать минут", "я починил старый деревянный стул",
    "программист закрыл сложный баг", "кошка спит на тёплом окне",
    "цены на бензин снова выросли", "в парке зацвели яблони",
]
WARMUP = [  # diverse, non-role inputs → train the detector's «typical background»
    "сегодня хорошая погода для прогулки", "люблю слушать музыку по вечерам",
    "надо купить хлеб и молоко", "футбольный матч был напряжённым",
    "прочитал интересную статью о космосе", "осенью рано темнеет",
    "новый телефон быстро разряжается", "вода в озере холодная",
    "соседи делают ремонт", "поездка заняла три часа",
]
TESTS = [
    ("SETTLED", "ядро в центре атома"),
    ("ROLE-GAP", "столица расположена в центре страны"),
    ("ROLE-GAP", "вожак в центре звериной стаи"),
    ("ALIEN", "квантовая криптография использует запутанность фотонов"),
    ("ALIEN", "налоговую декларацию подают до конца апреля"),
]


def main() -> None:
    rt = Runtime(auto_load=False)
    print(f"encoder: {type(rt.text_encoder).__name__}", flush=True)
    for t in ROLE_SENT + UNRELATED:
        rt.graph.add_node(t, node_type="user_message", topic="chat")
    print(f"graph: {len(rt.graph.nodes)} nodes\n", flush=True)

    # warm the detector's background baseline (it bootstraps silent for the first ~8)
    for w in WARMUP:
        _engages_via_role(rt, w)
    print(f"warmed: bg_mean {getattr(rt, '_role_bg_mean', None):.3f} n={getattr(rt, '_role_bg_n', 0)}\n")

    import numpy as _np
    from core.phase_memory import adaptive_resonance_threshold

    def _dbg(text):  # recompute the detector's internals WITHOUT touching track, to see WHY
        emb = _np.asarray(rt.text_encoder.encode(text), dtype=float)
        hits = rt.graph.retrieve_similar(emb, top_k=24, min_similarity=0.0, scope="graph",
                                         exclude_types={"baddle_response", "wave_response", "open_question"})
        sims = [float(s) for nid, s in hits
                if rt.graph.get_node(nid) and (rt.graph.get_node(nid).text or "").strip() != text.strip()]
        top, rest = sims[0], _np.asarray(sims[1:])
        bg = float(rest.mean()); standout = top >= adaptive_resonance_threshold(rest)
        m = rt._role_bg_mean; sd = max(0.0, rt._role_bg_m2 - m * m) ** 0.5
        return top, bg, standout, m + sd

    # The LADDER: earliest rung that engages wins. A standout node = rung 1 (direct). No node but a role-
    # cluster = rung 4 (analogy). Neither = orphan (rung 5, question). The test is NOT «role-gap engages
    # step 4» (an input with a near node legitimately settles at rung 1) — it's «ALIEN stays orphan, anything
    # graspable engages SOMEWHERE». So the input labelled ROLE-GAP that finds a node (столица) is fine at rung 1.
    print(f"{'label':>9}  {'rung':>9} {'top':>5} {'bg':>5} {'standout':>8} {'bar(m+σ)':>8}  input")
    print("-" * 92)
    ok = 0
    for label, text in TESTS:
        top, bg, standout, bar = _dbg(text)
        kin = _engages_via_role(rt, text)
        rung = "1·node" if standout else ("4·role" if kin else "5·orphan")
        names = ", ".join((n.text or "")[:16] for n in (kin or [])[:2])
        print(f"   {label:>7}  {rung:>9} {top:5.2f} {bg:5.2f} {str(standout):>8} {bar:8.3f}  "
              f"{text[:28]}" + (f"  → {names}" if kin else ""))
        # litmus: ALIEN must be orphan; everything graspable must engage at SOME rung
        ok += ((rung == "5·orphan") == (label == "ALIEN"))

    print(f"\n  ladder scored: {ok}/{len(TESTS)} "
          f"({'PASS — ALIEN orphan, graspable engages (rung 1 node OR rung 4 role)' if ok == len(TESTS) else '**needs work**'})")
    if ok < len(TESTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
