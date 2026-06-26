"""Игорь: можно ли в ВОЛНЕ построить цепь БЕЗ потери края (не уходя на прямой followed_by)?

Гипотеза: край терялся НЕ из-за волны, а из-за того что causal_completion шёл от эмбеддинга ВОПРОСА
(размытого: «почему у меори бывает большой отлив?»), а не от точного УЗЛА цепи. belief_causal_probe давал
ОБА края — там запрос = точный planted-узел. Фикс: causal_completion от фаз SEED-УЗЛА (предложения центр-
слова), не от вопрос-эмбеддинга. Волна цела, цепь от точной точки → оба края.

Сравниваем на ОДНОМ окне (centre-word seed + followed_by цепь):
  Q. causal_completion(ВОПРОС-emb)      — как сейчас (теряет край).
  N. causal_completion(SEED-УЗЕЛ-emb)   — от точного узла цепи (гипотеза: оба края).

Run: python -u scripts/causal_wave_chain_probe.py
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
from core.belief_core import BeliefCore
from process.open_question import _centre_word
from process.book_ingest import split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUERIES = ["почему у меори бывает большой отлив?", "зачем меори жгут костры из светоросли?",
           "отчего возвращается лихорадка?", "почему лодки у меори сделаны плоскими?"]


def main():
    rt = Runtime(auto_load=False)
    rt._last_user_activity_ts = __import__("time").time()
    print(f"# encoder: {type(rt.text_encoder).__name__}", flush=True)
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        meori = f.read()
    rt.ingest_book(meori, source="etalon:meori", max_sentences=200)
    from process.role_topology import accumulate_cooc
    accumulate_cooc(rt, split_sentences(meori, max_sentences=200))
    g, enc = rt.graph, rt.text_encoder
    src = rt.substrate.belief_core
    print("# meori ingested\n", flush=True)

    def emb_of(nid):
        n = g.get_node(nid)
        return np.asarray(n.embedding, dtype=float) if (n and n.embedding) else None

    def build_window(seed_nid, hops=2, cap=6):
        loaded = {seed_nid: emb_of(seed_nid)}
        frontier = {seed_nid}
        for _ in range(hops):
            nxt = set()
            for rel in ("caused_by", "followed_by"):
                for a, b in g.get_edges(rel):
                    for s, d in ((a, b), (b, a)):
                        if s in frontier and d not in loaded and len(loaded) < cap and emb_of(d) is not None:
                            loaded[d] = emb_of(d); nxt.add(d)
            frontier = nxt
        bc = BeliefCore(n_units=src.n, gain=src.gain)
        for nid, e in loaded.items():
            bc.plant_belief(str(nid), e)
        for rel in ("caused_by", "followed_by"):
            for a, b in g.get_edges(rel):
                if a in loaded and b in loaded:
                    bc.plant_relation(loaded[a], loaded[b])
        return bc

    def side(comp, key):
        c = comp.get(key)
        if not c:
            return "—"
        n = g.get_node(int(c[0])) if str(c[0]).isdigit() else None
        return (n.text[:48] if n and n.text else str(c[0])[:48])

    for q in QUERIES:
        cw = _centre_word(rt, q)
        seed_nid = None
        if cw and hasattr(g, "nodes_with_words"):
            for nid in g.nodes_with_words([cw]):
                n = g.get_node(nid)
                if n and n.text and cw in n.text.lower():
                    seed_nid = nid; break
        print(f"## «{q}»  центр-слово «{cw}»")
        if seed_nid is None:
            print("   (seed-узел не найден)\n"); continue
        bc = build_window(seed_nid)
        q_comp = bc.causal_completion_embed(enc.encode(q))                 # от ВОПРОСА
        n_comp = bc.causal_completion_embed(emb_of(seed_nid))              # от УЗЛА
        print(f"   Q вопрос-emb : cause← {side(q_comp,'cause'):<48} effect→ {side(q_comp,'effect')}")
        print(f"   N узел-emb   : cause← {side(n_comp,'cause'):<48} effect→ {side(n_comp,'effect')}")
        print()


if __name__ == "__main__":
    main()
