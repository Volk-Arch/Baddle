"""analogy_niche_probe — how WIDE is the niche for analogy? (probe-first before building it)

Igor 2026-06-23. Analogy fires in the GAP: the input does NOT settle into a near well and no edge leads —
but there IS a far structural analog to bridge to. The question before building the resonate→bind→resonate
chain: is that niche WIDE (worth it), or a rare edge that `scout` already covers?

Three buckets per input (existing primitives, no new mechanism):
  · SETTLED (A) — a near node exists (top-cosine ≥ close-bar): recognised concretely → no niche, settle wins.
  · NICHE   (B) — NO near node, BUT theme_fit high: the relief's SHAPE resonates with no concrete match
                  (proxy for «a structural analog exists»). This is where an analogy bridge would help.
  · ALIEN   (C) — neither a near node nor resonance: scout / question territory.

Caveat (honest): the structural-analog proxy is theme_fit (distributed field-resonance), NOT full Gentner
role-mapping — it catches «novel-in-a-known-shape», not pure cross-domain isomorphism (atom ↔ solar system).
So B here is the UPPER bound of the within-domain niche; cross-domain analogy would need its own probe.

Run (real embedder for semantics):  python scripts/analogy_niche_probe.py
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

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402

# (label, text). KNOWN = paraphrase of the lore (should settle). GAP = Meori-related but a NEW facet
# (in-theme, no exact node = the niche candidate). ALIEN = other domains (scout territory).
INPUTS = [
    ("KNOWN", "почему у меори бывает большой отлив, когда луны сходятся"),
    ("KNOWN", "сонная вода — тёплое мутное течение, что приходит с юга"),
    ("KNOWN", "лодки у меори плоские, чтобы скользить по мелководью"),
    ("KNOWN", "за дальним камнем начинается глубокая вода, куда не ходят сольники"),
    ("GAP",   "что меори чувствуют в ночь большого отлива"),
    ("GAP",   "чем меори кормят детей в глухой год сонной воды"),
    ("GAP",   "какие песни поют меори, провожая светлую ночь"),
    ("GAP",   "如何 меори учат молодого сольника читать отмель"),
    ("ALIEN", "квартальная выручка компании выросла на двадцать процентов"),
    ("ALIEN", "как перезагрузить роутер, если пропал интернет"),
    ("ALIEN", "рецепт борща со свёклой, капустой и говядиной"),
    ("ALIEN", "настроить уведомления в мобильном приложении банка"),
]


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    bc = rt.substrate.belief_core
    print(f"encoder: {type(enc).__name__}", flush=True)

    # ── train: ingest the Meori world into the graph, then plant the WHOLE relief into belief_core ──
    path = os.path.join(_ROOT, "docs", "etalon", "world_meori.md")
    with open(path, encoding="utf-8") as f:
        rt.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    planted = 0
    for node in rt.graph.nodes:
        emb = getattr(node, "embedding", None)
        if emb:
            try:
                bc.plant_node(str(node.id), bc._project(emb))
                planted += 1
            except Exception:
                pass
    print(f"trained: {len(rt.graph.nodes)} graph nodes, {planted} planted into belief_core relief\n", flush=True)

    rows = []
    for label, text in INPUTS:
        emb = np.asarray(enc.encode(text), dtype=float)
        hits = rt.graph.retrieve_similar(emb, top_k=1, min_similarity=0.0,
                                         exclude_types={"baddle_response", "wave_response"})
        top = float(hits[0][1]) if hits else 0.0          # near node by cosine (RAG handle)
        proj = bc._project(emb)
        _, settle = bc.recognize(proj)                    # REAL settle: does the wave fall into a well?
        tf = float(bc.theme_fit(proj))                    # relief-shape resonance (structural-analog proxy)
        rows.append((label, top, float(settle), tf, text))

    print(f"{'label':>6}  {'cos':>5} {'settle':>6} {'theme':>6}  input")
    print("-" * 92)
    for label, top, settle, tf, text in rows:
        print(f"{label:>6}  {top:5.2f} {settle:6.2f} {tf:6.2f}  {text[:56]}")

    # The niche question is bar-sensitive, so sweep the "settled" bar (on REAL settle-overlap) and watch
    # whether a B·niche band (low settle + high theme) ever opens between A and C.
    THEME = 0.55
    n = len(rows)
    print(f"\n  bucket sweep (theme-bar {THEME}; B = settle<bar AND theme≥{THEME}):")
    print(f"  {'settle-bar':>10}  {'A·settled':>9} {'B·niche':>8} {'C·alien':>8}")
    for bar in (0.50, 0.60, 0.70, 0.80):
        c = {"A": 0, "B": 0, "C": 0}
        for _l, _top, settle, tf, _t in rows:
            c["A" if settle >= bar else ("B" if tf >= THEME else "C")] += 1
        print(f"  {bar:>10.2f}  {c['A']:>9} {c['B']:>8} {c['C']:>8}"
              + ("   ← niche opens" if c["B"] >= n * 0.25 else ""))
    print("\n  read: if B stays ~0 across bars → settle/scout cover everything, within-domain analogy is "
          "ornament. The REAL analogy niche is CROSS-domain structural isomorphism (atom↔solar-system) — "
          "phase-far, so cosine/theme_fit CAN'T see it; that needs a graph-isomorphism metric, not this probe.")


if __name__ == "__main__":
    main()
