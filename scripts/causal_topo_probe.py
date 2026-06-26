"""Идея Игоря (2026-06-26): причинность через ТОПОЛОГИЮ — asym-направленность co-occ + salience (отсечь
служебные), вместо belief_core W_asym на предложениях (seed-промах в большом графе, узел 2 частит).

Гипотеза: причина слова = его IN-соседи (что предшествует ему в co-occ, _word_cooc_in), следствие = OUT-
соседи (что следует, _word_cooc) — направленность ЛОКАЛЬНА к слову, не зависит от seed-предложения. Служебные
отсекаются тем же salience-гейтом, что и роли (role_class None). «Когда луны сходятся, море отступает —
большим отливом»: перед «отлив» стоят луны/сходятся (причина), после — дно/светоросль (следствие).

Проверяем на ключевых словах Меori: осмысленны ли причина←/следствие→ из co-occ asym, без служебных.
Run: python -u scripts/causal_topo_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime
from process.role_topology import accumulate_cooc, role_class, _tokens
from process.book_ingest import split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def causal_topo(rt, w, k=3):
    """Причина = top IN-соседи (предшествуют w), следствие = top OUT-соседи (следуют) — без служебных."""
    co = getattr(rt, "_word_cooc", {})
    inc = getattr(rt, "_word_cooc_in", {})

    def _rank(d):
        items = sorted(d.get(w, {}).items(), key=lambda kv: -kv[1])
        out = []
        for x, v in items:
            if x == w:
                continue
            try:
                if role_class(rt, x) is None:     # служебное / частотный хаб — не причинный узел
                    continue
            except Exception:
                pass
            out.append((x, round(float(v), 1)))
            if len(out) >= k:
                break
        return out

    return _rank(inc), _rank(co)


def main():
    rt = Runtime(auto_load=False)
    print(f"# encoder: {type(rt.text_encoder).__name__}", flush=True)
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        sents = split_sentences(f.read(), max_sentences=200)
    accumulate_cooc(rt, sents)                     # directed co-occ из порядка слов
    print(f"# {len(sents)} предл meori, co-occ vocab {len(getattr(rt, '_word_cooc', {}))}\n", flush=True)

    WORDS = ["отлив", "светоросль", "соль", "отвар", "лихорадка", "костры", "сольники", "луны"]
    print(f"# причина ← СЛОВО → следствие (co-occ asym, служебные отсечены salience)\n")
    for w in WORDS:
        causes, effects = causal_topo(rt, w)
        print(f"  {', '.join(f'{x}' for x, _ in causes) or '—':>34}  ←  {w:^12}  →  {', '.join(f'{x}' for x, _ in effects) or '—'}")


if __name__ == "__main__":
    main()
