"""Идея Игоря (2026-06-26): ДВА уровня звезды — внутри предложения (слова→роли) и МЕЖДУ предложениями
(события→причинность). Causal = звезда между предложениями: seed по ЦЕНТР-СЛОВУ вопроса (роль centre, не
RAG-эмбеддинг всего вопроса → мимо seed-промаха узла 2), причина/следствие = followed_by-соседи seed-
предложения (asym между предложениями), служебные узлы отсечены salience.

Сравниваем seed:
  A. RAG-эмбеддинг ВСЕГО вопроса (текущий _clean_causal_completion) — что поднимается top-2?
  B. ЦЕНТР-СЛОВО вопроса (role_class centre/high-star) → предложение, СОДЕРЖАЩЕЕ его → followed_by цепь.
Запросы Меori. Гипотеза: B садится на нужную звезду-между надёжнее A.

Run: python -u scripts/causal_twolevel_probe.py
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
from process.role_topology import accumulate_cooc, role_class, node_role, _tokens
from process.book_ingest import split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUERIES = ["почему у меори бывает большой отлив?", "зачем меори жгут костры из светоросли?",
           "отчего возвращается лихорадка?", "а сонная вода — к чему ведёт?"]


def centre_word(rt, text):
    """ЦЕНТР-слово вопроса = роль-несущий токен с наибольшим star (узел-событие, не служебное)."""
    best, best_star = None, -1.0
    for w in _tokens(text):
        try:
            if role_class(rt, w) is None:
                continue
            r = node_role(rt, w)
            if r is not None and r[0] > best_star:
                best, best_star = w, r[0]
        except Exception:
            continue
    return best


def main():
    rt = Runtime(auto_load=False)
    rt._last_user_activity_ts = __import__("time").time()
    print(f"# encoder: {type(rt.text_encoder).__name__}", flush=True)
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        meori = f.read()
    sents = split_sentences(meori, max_sentences=200)
    rt.ingest_book(meori, source="etalon:meori", max_sentences=200)   # граф + followed_by + co-occ
    accumulate_cooc(rt, sents)
    g = rt.graph
    enc = rt.text_encoder
    # карта предложение-текст → nid (для followed_by цепи)
    print(f"# {len(sents)} предл meori ingested\n", flush=True)

    def sent_neighbours(nid):
        """followed_by соседи узла nid — причина (in) / следствие (out)."""
        causes, effects = [], []
        for a, b in g.get_edges("followed_by"):
            if b == nid:
                n = g.get_node(a)
                if n and n.text:
                    causes.append(n.text[:55])
            if a == nid:
                n = g.get_node(b)
                if n and n.text:
                    effects.append(n.text[:55])
        return causes, effects

    for q in QUERIES:
        print(f"## «{q}»")
        # A. RAG seed (эмбеддинг всего вопроса)
        emb = enc.encode(q)
        hits = g.retrieve_similar(emb, top_k=2, min_similarity=0.0, scope="graph",
                                  exclude_types={"baddle_response", "wave_response", "open_question"})
        a_seed = g.get_node(hits[0][0]).text[:55] if hits else "—"
        print(f"  A RAG-seed:  {a_seed}")
        # B. центр-слово seed
        cw = centre_word(rt, q)
        b_nid = None
        if cw:
            for nid in (g.nodes_with_words([cw]) if hasattr(g, "nodes_with_words") else []):
                n = g.get_node(nid)
                if n and n.text and cw in n.text.lower():
                    b_nid = nid
                    break
            if b_nid is None:                          # fallback — линейный поиск предложения со словом
                for nid, _ in [(h[0], 0) for h in hits] + [(i, 0) for i in range(len(sents))]:
                    pass
        print(f"  B центр-слово: «{cw}»")
        if b_nid is not None:
            n = g.get_node(b_nid)
            print(f"    seed-предл: {n.text[:55]}")
            c, e = sent_neighbours(b_nid)
            print(f"    причина ←  {c or '—'}")
            print(f"    следствие →{e or '—'}")
        else:
            print("    (предложение со словом не найдено через индекс)")
        print()


if __name__ == "__main__":
    main()
