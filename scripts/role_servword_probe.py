"""Узел C: почему «по форме» (role_match) фойрит на СЛУЖЕБНЫХ словах (кстати/если/сам)?

В царь-прогоне role_match цепляло «кстати ~ [солнце,ядро,столица]», а целевое «старший» на analogy-ходе —
нет. Гипотеза: служебное слово появляется в РАЗНЫХ несвязанных контекстах → его соседи не тянутся друг к
другу → star-score = (узел↔соседи)/(между соседями) ложно ВЫСОК → role_class метит "centre" → матчит
реальные центры. Не стоп-лист (подгонка), а probe: ЧТО различает истинный центр от служебного слова?

Меряем role_class / rel_vector / degree / СВЯЗНОСТЬ окрестности (доля пар соседей, co-occ друг с другом)
для: истинных центров · периферии · служебных слов в разных контекстах.

Run: python -u scripts/role_servword_probe.py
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
from process.role_topology import accumulate_cooc, role_class, _rel_vector, role_match


def _neigh_connectivity(rt, word):
    """Доля ПАР соседей слова, которые co-occ друг с другом — связна ли окрестность (один домен)
    или рассыпана (служебное слово в разных контекстах)."""
    co = getattr(rt, "_word_cooc", {})
    nbrs = list(co.get(word, {}))
    if len(nbrs) < 2:
        return 0.0, len(nbrs)
    pairs = connected = 0
    for i in range(len(nbrs)):
        for j in range(i + 1, len(nbrs)):
            pairs += 1
            if nbrs[j] in co.get(nbrs[i], {}):
                connected += 1
    return (connected / pairs if pairs else 0.0), len(nbrs)


def main():
    rt = Runtime(auto_load=False)

    # Истинные центр-периферия кластеры (связные домены, как WORLDS в царе)
    WORLDS = {"солнце": ["земля", "марс", "юпитер"], "ядро": ["электрон", "протон", "нейтрон"],
              "старший": ["сольник", "небо", "пояс"]}
    sents = []
    for c, ps in WORLDS.items():
        for p in ps:
            sents += [f"{c} {p}"] * 3
        sents.append(f"{c} " + " ".join(ps))      # центр со всеми
        sents.append(" ".join(ps))                # периферия связна между собой
    # Служебные слова — как в реальном диалоге: появляются в РАЗНЫХ несвязанных контекстах
    SERV = ["кстати", "если", "сам", "будет"]
    ctxs = ["солнце", "море", "лодка", "память", "вопрос", "время", "ядро"]
    for s in SERV:
        for c in ctxs:
            sents.append(f"{s} {c}")              # служебное + несвязанные между собой слова
    accumulate_cooc(rt, sents)

    print("# слово         класс       star_rel deg_rel clust  asym | deg  связность-окр | role_match\n")
    PROBE = [("ЦЕНТР", "солнце"), ("ЦЕНТР", "старший"), ("ПЕРИФ", "земля"), ("ПЕРИФ", "марс"),
             ("СЛУЖ", "кстати"), ("СЛУЖ", "если"), ("СЛУЖ", "сам"), ("СЛУЖ", "будет")]
    for tag, w in PROBE:
        cls = role_class(rt, w)
        v = _rel_vector(rt, w)
        conn, deg = _neigh_connectivity(rt, w)
        mates = [m for m, _ in role_match(rt, w, k=3)]
        cross = [m for m in mates if m in WORLDS]
        vs = f"{v[0]:.2f} {v[1]:.2f} {v[2]:.2f} {v[3]:+.2f}" if v is not None else "—"
        print(f"{tag:<6}{w:<10} {str(cls):<10} {vs} | {deg:>3}  {conn:>5.2f}        | "
              f"{cross if cross else mates}")


if __name__ == "__main__":
    main()
