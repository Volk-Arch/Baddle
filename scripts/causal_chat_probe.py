"""Узел 2: почему «причинно»-блок молчит в chat, хотя causal_completion работает в изоляции?

Блок (llm_gateway.py:1087): comp = causal_completion_embed(q_emb), где q_emb = эмбеддинг ПОЛНОГО
вопроса. Молчит, когда comp['cause'] И comp['effect'] оба None. Воспроизводим точный chat-путь на
causal-вопросах tsar + сравниваем с ЧИСТЫМ концептом и УТВЕРЖДЕНИЕМ. Показываем here/cause/effect/
overlaps (близко ли к бару 0.5) и тексты узлов — изолируем виновника (форма вопроса? окно? бар?).

Run: python -u scripts/causal_chat_probe.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
from api.runtime import Runtime
from process.open_question import _load_belief_window

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (метка, текст) — chat-форма (как tsar) vs чистый концепт vs утверждение (как в книге)
CASES = [
    ("chat:почему",   "почему у меори бывает большой отлив?"),
    ("концепт",       "большой отлив"),
    ("утвержд",       "когда луны сходятся, море далеко отступает"),
    ("chat:зачем",    "зачем меори жгут костры из светоросли?"),
    ("концепт",       "костры из светоросли"),
    ("утвержд",       "меори жгут костры из сухой светоросли, чтобы Морок не дул"),
    ("chat:почему",   "почему лодки у меори сделаны плоскими?"),
    ("концепт",       "плоские лодки"),
    ("chat:к чему",   "а сонная вода у них — к чему она ведёт?"),
    ("концепт",       "сонная вода"),
]


def _node_text(rt, key):
    try:
        n = rt.graph.get_node(int(key))
        return (n.text or "")[:70] if n else f"<нет узла {key}>"
    except Exception:
        return f"<{key}>"


def _resolve(rt, bc, key):
    """Resolve a causal key to TEXT — expanding a `chunk:a|b|c` working-memory slot into its members
    (the fix llm_gateway needs: int(chunk-key) raises, but chunk_members → real node ids → text)."""
    if key is None:
        return "—"
    members = bc.chunk_members(str(key))
    keys = members if members else [str(key)]
    txt = []
    for k in keys[:3]:
        try:
            n = rt.graph.get_node(int(k))
            if n and n.text:
                txt.append(n.text[:45])
        except Exception:
            txt.append(f"<{k}?>")
    tag = f"chunk×{len(members)}→ " if members else ""
    return tag + " · ".join(txt) if txt else f"<{key}>"


def main():
    rt = Runtime(auto_load=False)
    rt._last_user_activity_ts = time.time()      # present → быстрый ингест
    print(f"# encoder: {type(rt.text_encoder).__name__}", flush=True)
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    bc = rt.substrate.belief_core
    enc = rt.text_encoder
    print(f"# meori ingested, belief_core n_nodes={bc.n_nodes}\n", flush=True)

    chat_qs = [(l, q) for l, q in CASES if l.startswith("chat")]

    # ДО — accreted held-портрет (как было): chunk-агрегаты, cause=effect, int() в llm_gateway падал.
    print("\n#### ДО — accreted held (k=16): chunk-агрегаты, направленность стёрта")
    for label, q in chat_qs:
        emb = np.asarray(enc.encode(q), dtype=float)
        _load_belief_window(rt, emb, k=16)
        comp = bc.causal_completion_embed(emb)
        cau, eff = comp.get("cause"), comp.get("effect")
        ck, ek = (str(cau[0]) if cau else None), (str(eff[0]) if eff else None)
        is_chunk = (ck or "").startswith("chunk:") or (ek or "").startswith("chunk:")
        same = ck is not None and ck == ek
        print(f"  {q[:38]:<38} {'CHUNK' if is_chunk else 'node'} · "
              f"{'cause=effect' if same else 'cause≠effect' if (cau and eff) else 'gap'}")

    # ПОСЛЕ — _clean_causal_completion: чистое причинное окно, int-ключи, направленность.
    from process.open_question import _clean_causal_completion
    print("\n#### ПОСЛЕ — clean причинное окно (узел 2 фикс): конкретные узлы, направленность")
    for label, q in chat_qs:
        emb = np.asarray(enc.encode(q), dtype=float)
        comp = _clean_causal_completion(rt, emb, query_text=q)
        if not comp:
            print(f"  {q[:38]:<38} → нет причинного окна")
            continue
        cau, eff = comp.get("cause"), comp.get("effect")
        same = cau and eff and str(cau[0]) == str(eff[0])
        flag = "⚠ cause=effect" if same else "✓ направлено" if (cau and eff) else "gap (один край)"
        print(f"  {q[:38]:<38} c_ov {comp['cause_ov']:.2f} e_ov {comp['effect_ov']:.2f}  {flag}")
        if cau:
            print(f"       CAUSE  ← {_node_text(rt, cau[0])}")
        if eff:
            print(f"       EFFECT → {_node_text(rt, eff[0])}")


if __name__ == "__main__":
    main()
