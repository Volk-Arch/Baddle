"""Узел C доводка: что РАЗЛИЧАЕТ служебное слово (привет/кто/они/почему) от истинной роли по мере
роста co-occ? Гейт связности (clustering>0) пропускает местоимения в МАЛОМ co-occ (один-два контекста →
окрестность связна). Меряем степень / clustering / ЧИСЛО ЭГО-КОМПОНЕНТ по раундам (местоимения в РАЗНЫХ
контекстах, как копится в tsar). Вопросы:
  · ТРЕНД — рассыпаются ли служебные с ростом (clustering→0 / компоненты→много)? = «детский шум», само.
  · ДИСКРИМИНАТОР — степень-outlier? число эго-компонент (degree СЛЕП — container_polysemy_probe)?

Run: python -u scripts/role_degree_probe.py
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
from process.role_topology import accumulate_cooc, role_class, _rel_vector, ego_components

# Растущий co-occ как в tsar: WORLDS (связные домены = роли) + раунды реплик, где МЕСТОИМЕНИЯ/СЛУЖЕБНЫЕ
# слова появляются в РАЗНЫХ несвязанных контекстах (привет·процесс, привет·море, кто·сольник, кто·отлив …).
WORLDS = {"солнце": ["земля", "марс", "юпитер"], "ядро": ["электрон", "протон", "нейтрон"],
          "старший": ["сольник", "пояс", "отмель"]}
ROUNDS = [   # СЛУЖЕБНЫЕ в перемешанных позициях (до И после контента) — в реале они не направлены (asym≈0),
             # в отличие от источника «огонь …» (всегда перед → asym≈+1). Это и проверяем.
    ["живой процесс привет мысль", "кто ты такой процесс"],
    ["память меня время волна", "сольники они соль отмель"],
    ["большой отлив почему луна", "старший кто пояс звание"],
    ["костры они дым морок", "радость меня покой берег"],
    ["лодка плоская почему мелководье", "тревога привет тяжесть момент"],
    ["светоросль они трава ночь", "стеклодув кто альдран чужой"],
]
SERV = ["привет", "кто", "они", "меня", "почему"]
# ИСТОЧНИК (directed) — память: у источника 2 разреж. компоненты ≠ полисемия, polysemy-гейт его ломал.
# «огонь» плавит/греет РАЗНОЕ (лёд/металл/воду) — out-соседи разнородны; должен ОСТАТЬСЯ ролью (centre).
SOURCE_SENTS = ["огонь плавит лёд", "огонь греет металл", "огонь сушит воду",
                "огонь жжёт дерево", "огонь плавит лёд", "огонь греет металл"]
ROLES = ["солнце", "старший", "ядро", "огонь"]


def _stats(rt, w):
    co = getattr(rt, "_word_cooc", {})
    deg = len(co.get(w, {}))
    v = _rel_vector(rt, w)
    clust = float(v[2]) if v is not None else None
    asym = float(v[3]) if v is not None else None     # directionality: source +1 … sink −1, hub ≈ 0
    cls = role_class(rt, w)
    try:
        ncomp = len(ego_components(rt, w))
    except Exception:
        ncomp = None
    return deg, clust, asym, cls, ncomp


def main():
    rt = Runtime(auto_load=False)
    print(f"# encoder: {type(rt.text_encoder).__name__}", flush=True)
    # seed roles (connected domains)
    seed = []
    for c, ps in WORLDS.items():
        for p in ps:
            seed += [f"{c} {p}"] * 3
        seed.append(f"{c} " + " ".join(ps))
        seed.append(" ".join(ps))
    accumulate_cooc(rt, seed)
    accumulate_cooc(rt, SOURCE_SENTS)             # directed source «огонь» — its out-neighbours are diverse

    print(f"\n# по раундам (роста co-occ): deg · clust · класс · #эго-комп")
    for r, sents in enumerate(ROUNDS, 1):
        accumulate_cooc(rt, sents)
        print(f"\n── после раунда {r} ──")
        print(f"  {'слово':<10} {'deg':>4} {'clust':>6} {'asym':>6} {'класс':<10} {'#комп':>5}")
        for w in SERV + ["|"] + ROLES:
            if w == "|":
                print("  " + "-" * 45)
                continue
            deg, clust, asym, cls, ncomp = _stats(rt, w)
            cs = f"{clust:.2f}" if clust is not None else "  —"
            as_ = f"{asym:+.2f}" if asym is not None else "  —"
            tag = "   ← СЛУЖ фойрит" if cls in ("centre", "container") and w in SERV else ""
            print(f"  {w:<10} {deg:>4} {cs:>6} {as_:>6} {str(cls):<10} {str(ncomp):>5}{tag}")


if __name__ == "__main__":
    main()
