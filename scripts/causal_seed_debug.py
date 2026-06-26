"""DEBUG: почему _clean для «отлив» берёт не тот seed (causal_wave_chain дал луны+светоросль, а
causal_chat — «За Дальним камнем»). Печатаем centre_word, nodes_with_words, loaded, выбранный seed.
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np
from api.runtime import Runtime
from process.open_question import _centre_word
from process.book_ingest import split_sentences
from process.role_topology import accumulate_cooc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
q = "почему у меори бывает большой отлив?"


def main():
    rt = Runtime(auto_load=False)
    rt._last_user_activity_ts = __import__("time").time()
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        meori = f.read()
    rt.ingest_book(meori, source="etalon:meori", max_sentences=200)
    accumulate_cooc(rt, split_sentences(meori, max_sentences=200))
    g, enc = rt.graph, rt.text_encoder

    cw = _centre_word(rt, q)
    print(f"centre_word(«{q}») = «{cw}»")
    nids = list(g.nodes_with_words([cw])) if cw and hasattr(g, "nodes_with_words") else []
    print(f"nodes_with_words(«{cw}») = {len(nids)} узлов:")
    for n in nids[:8]:
        node = g.get_node(n)
        print(f"   [{n}] {(node.text[:55] if node and node.text else '?')}")

    # воспроизводим loaded (seed_k=2) + max-cosine seed
    qe = np.asarray(enc.encode(q), dtype=float)
    loaded = {}
    for n in nids:
        node = g.get_node(n)
        if node and node.embedding and float(getattr(node, "confidence", 0.5)) >= 0.4:
            loaded[n] = np.asarray(node.embedding, dtype=float)
        if len(loaded) >= 2:
            break
    print(f"\nloaded (seed_k=2): {[g.get_node(n).text[:45] for n in loaded]}")

    def cos(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na and nb else 0.0
    if loaded:
        best = max(loaded, key=lambda n: cos(qe, loaded[n]))
        print(f"max-cosine seed → [{best}] {g.get_node(best).text[:55]}")

    # прямой вызов _clean
    from process.open_question import _clean_causal_completion
    comp = _clean_causal_completion(rt, qe, query_text=q)
    def side(c, k):
        v = (c or {}).get(k)
        if not v:
            return "—"
        n = g.get_node(int(v[0])) if str(v[0]).isdigit() else None
        return n.text[:45] if n and n.text else str(v[0])
    print(f"\n_clean: cause← {side(comp,'cause')}  effect→ {side(comp,'effect')}")

    # ручной build_window(узел 4) + causal от узла 4 — что даёт окно вокруг отлива
    from core.belief_core import BeliefCore
    src = rt.substrate.belief_core
    loaded2 = {4: np.asarray(g.get_node(4).embedding, float)}
    frontier = {4}
    for _ in range(2):
        nxt = set()
        for rel in ("caused_by", "followed_by"):
            for a, b in g.get_edges(rel):
                for s, d in ((a, b), (b, a)):
                    if s in frontier and d not in loaded2 and len(loaded2) < 6:
                        nd = g.get_node(d)
                        if nd and nd.embedding:
                            loaded2[d] = np.asarray(nd.embedding, float); nxt.add(d)
        frontier = nxt
    print(f"ручное окно: {[(n, g.get_node(n).text[:30]) for n in loaded2]}")
    bc = BeliefCore(n_units=src.n, gain=src.gain)
    for n, e in loaded2.items():
        bc.plant_belief(str(n), e)
    for rel in ("caused_by", "followed_by"):
        for a, b in g.get_edges(rel):
            if a in loaded2 and b in loaded2:
                bc.plant_relation(loaded2[a], loaded2[b])
    c2 = bc.causal_completion_embed(loaded2[4])
    print(f"ручное (от узла 4): cause← {side(c2,'cause')}  effect→ {side(c2,'effect')}")


if __name__ == "__main__":
    main()
