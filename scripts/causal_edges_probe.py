"""Узел 2: откуда брать СИЛЬНЫЕ причинные рёбра? followed_by (порядок текста) зашумлён не-причинными
соседствами (descr. предложения). Гипотеза: причинные МАРКЕРЫ языка («когда X, Y» / «X, потому что Y» /
«поэтому» / «чтобы» / «без X, Y» / «тогда») несут НАПРАВЛЕННУЮ причинность чище.

Сравниваем causal_completion на ОДНОМ субстрате (узлы = предложения meori), но с РАЗНЫМИ рёбрами:
  A. followed_by — n → n+1 (как ingest_book сейчас).
  B. маркер-рёбра — извлечённые из причинных коннекторов (причина → следствие).
Запросы: большой отлив / костры / лихорадка — cause/effect осмысленны и направлены?

Run: python -u scripts/causal_edges_probe.py
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
from api.runtime import Runtime
from core.belief_core import BeliefCore
from process.book_ingest import split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def extract_causal_pairs(sentences):
    """(cause_phrase, effect_phrase) из причинных МАРКЕРОВ. Грубо, по коннектору + запятой — проверяем
    носитель, не парсер. Маркеры RU: когда/потому что/поэтому/чтобы/без/тогда."""
    pairs = []
    for s in sentences:
        low = s.lower()
        # «Когда X, Y» → X → Y (условие-следствие)
        m = re.match(r"когда (.+?),\s*(.+)", low)
        if m:
            pairs.append((m.group(1), m.group(2)))
            continue
        # «X, потому что Y» / «X потому, что Y» → Y → X (следствие, потому что причина)
        m = re.search(r"(.+?)\s*потому,?\s*что\s*(.+)", low)
        if m:
            pairs.append((m.group(2), m.group(1)))
            continue
        # «X, поэтому Y» → X → Y
        m = re.search(r"(.+?),\s*поэтому\s*(.+)", low)
        if m:
            pairs.append((m.group(1), m.group(2)))
            continue
        # «Поэтому Y» (в начале) — связь с ПРЕДЫДУЩИМ предложением (контекст-причина)
        # «Чтобы Y, X» → X → Y (цель)
        m = re.match(r"чтобы (.+?),\s*(.+)", low)
        if m:
            pairs.append((m.group(2), m.group(1)))
            continue
        # «Без X, Y» / «Без X меори Y» → X → Y (X нужен для Y)
        m = re.match(r"без (.+?)\s+(.+)", low)
        if m:
            pairs.append((m.group(1), m.group(2)))
            continue
    return pairs


def build_bc(rt, node_sents, edges):
    """BeliefCore с узлами node_sents и направленными рёбрами edges=[(emb_from, emb_to)]."""
    enc = rt.text_encoder
    bc = BeliefCore(n_units=256, gain=0.1)
    embs = {s: np.asarray(enc.encode(s), dtype=float) for s in node_sents}
    for s in node_sents:
        bc.plant_belief(s, embs[s])
    for a_emb, b_emb in edges:
        bc.plant_relation(a_emb, b_emb)
    return bc, embs


def show(rt, bc, label, queries):
    enc = rt.text_encoder
    print(f"\n#### {label}")
    for q in queries:
        emb = np.asarray(enc.encode(q), dtype=float)
        comp = bc.causal_completion_embed(emb)
        cau, eff = comp.get("cause"), comp.get("effect")
        here = comp.get("here")
        same = cau and eff and str(cau[0]) == str(eff[0])
        flag = "⚠same" if same else "✓dir" if (cau and eff) else "gap"
        print(f"  «{q}»  c_ov {comp['cause_ov']:.2f} e_ov {comp['effect_ov']:.2f}  {flag}")
        print(f"     here   = {str(here)[:66] if here is not None else '?'}")
        if cau:
            print(f"     CAUSE  ← {str(cau[0])[:66]}")
        if eff and not same:
            print(f"     EFFECT → {str(eff[0])[:66]}")


def main():
    rt = Runtime(auto_load=False)
    print(f"# encoder: {type(rt.text_encoder).__name__}", flush=True)
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        sents = split_sentences(f.read(), max_sentences=200)
    print(f"# {len(sents)} предложений meori", flush=True)

    QUERIES = ["почему большой отлив", "зачем жгут костры", "отчего возвращается лихорадка", "сонная вода"]

    # A. followed_by — соседство предложений
    enc = rt.text_encoder
    embs_all = {s: np.asarray(enc.encode(s), dtype=float) for s in sents}
    fb_edges = [(embs_all[sents[i]], embs_all[sents[i + 1]]) for i in range(len(sents) - 1)]
    bc_fb = BeliefCore(n_units=256, gain=0.1)
    for s in sents:
        bc_fb.plant_belief(s, embs_all[s])
    for a, b in fb_edges:
        bc_fb.plant_relation(a, b)
    show(rt, bc_fb, f"A. followed_by ({len(fb_edges)} рёбер, соседство)", QUERIES)

    # B. маркер-рёбра — извлечённые причинные пары (фразы эмбеддятся отдельно)
    pairs = extract_causal_pairs(sents)
    print(f"\n# извлечено {len(pairs)} маркер-пар:")
    for c, e in pairs:
        print(f"   {c[:40]:<42} → {e[:40]}")
    mk_edges = [(np.asarray(enc.encode(c), dtype=float), np.asarray(enc.encode(e), dtype=float)) for c, e in pairs]
    bc_mk = BeliefCore(n_units=256, gain=0.1)
    for s in sents:
        bc_mk.plant_belief(s, embs_all[s])
    for a, b in mk_edges:
        bc_mk.plant_relation(a, b)
    show(rt, bc_mk, f"B. маркер-рёбра ({len(mk_edges)} причинных пар)", QUERIES)

    # C. ИЗОЛЯЦИЯ: запрос = ТОЧНЫЙ текст узла цепи (не вопрос), followed_by рёбра. Если cause/effect чёткие
    # → проблема в форме ЗАПРОСА (вопрос ≠ узел), не в рёбрах. Если слабо → узлы-предложения размыты.
    CHAIN_NODES = [s for s in sents if any(k in s.lower() for k in
                   ("большой отлив", "светоросль", "жемчужн", "тихий отвар", "лихорадк"))][:5]
    show(rt, bc_fb, "C. followed_by, запрос = ТОЧНЫЙ текст узла (изоляция формы запроса)", CHAIN_NODES)

    # D. ИЗОЛЯЦИЯ ЧИСЛА УЗЛОВ: ТОЛЬКО 4 узла чистой цепи (луны→отлив→дно→светоросль) + рёбра между ними.
    # Если cause/effect чёткие (overlap ≫ бара) → размывало ЧИСЛО узлов (нужно УЗКОЕ окно). Если слабо →
    # узлы-предложения размыты сами (нужны концепт-узлы).
    chain4 = sents[3:7]    # «Когда луны сходятся…» → отлив → дно → светоросль
    bc4 = BeliefCore(n_units=256, gain=0.1)
    for s in chain4:
        bc4.plant_belief(s, embs_all[s])
    for i in range(len(chain4) - 1):
        bc4.plant_relation(embs_all[chain4[i]], embs_all[chain4[i + 1]])
    print(f"\n#### D. ТОЛЬКО 4 узла цепи (изоляция ЧИСЛА узлов):")
    for s in chain4:
        print(f"     · {s[:66]}")
    show(rt, bc4, "D. causal_completion на 4-узловой цепи", chain4[1:3])


if __name__ == "__main__":
    main()
