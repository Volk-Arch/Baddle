"""Узел C доводка: есть ли ЛЁГКИЙ способ отсечь СВЕЖЕЕ служебное, или это фундаментально малые данные?

«кстати» на ходе 17 (1-е появление, один контекст) прошло salience: окрестность связна (clustering/asym
высокие). Вопрос: с какого ЧИСЛА появлений служебное расходится с ролью? Роль живёт в ДОМЕННЫХ контекстах
(соседи связны между собой), служебное — в РАЗНОРОДНЫХ (соседи из разных тем, не связаны). Если со 2-го
появления clustering служебного падает ниже роли → salience УЖЕ ловит (фикс не нужен, ход 17 = просто 1-е).
Если различие только с 3+ → малые данные, лёгкого способа нет.

Run: python -u scripts/role_freshword_probe.py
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
from process.role_topology import accumulate_cooc, role_class, _rel_vector

# РОЛЬ «отлив» — СТАБИЛЬНЫЕ доменные соседи (дно/светоросль повторяются вместе → co-occ → clustering высок).
ROLE_CTX = ["отлив обнажает дно светоросль", "отлив дно светоросль ночь", "отлив обнажает дно светоросль"]
# СЛУЖЕБНОЕ «кстати» — РАЗНЫЕ соседи каждый раз (дважды/погода/память не связаны → clustering падает).
SERV_CTX = ["кстати дважды два четыре", "кстати погода дождь холод", "кстати память время бежит"]


def _stat(rt, w):
    v = _rel_vector(rt, w)
    cls = role_class(rt, w)
    if v is None:
        return "—", "—", "—", str(cls)
    return f"{v[0]:.2f}", f"{v[2]:.2f}", f"{abs(v[3]):.2f}", str(cls)


def main():
    rt = Runtime(auto_load=False)
    print(f"# encoder: {type(rt.text_encoder).__name__}")
    print(f"# роль «отлив» (доменные ctx) vs служебное «кстати» (разнородные ctx) по числу появлений\n")
    print(f"# {'появл':<6} | {'отлив: star clust |asym| класс':<38} | кстати: star clust |asym| класс")
    for n in (1, 2, 3):
        accumulate_cooc(rt, [ROLE_CTX[n - 1], SERV_CTX[n - 1]])
        rs = _stat(rt, "отлив")
        ss = _stat(rt, "кстати")
        print(f"  {n:<6} | star {rs[0]} clust {rs[1]} asym {rs[2]} {rs[3]:<8} | "
              f"star {ss[0]} clust {ss[1]} asym {ss[2]} {ss[3]}")
    print("\n# если у «кстати» clust/класс расходится с «отлив» уже при n=2 → salience ловит сам (фикс не нужен)")


if __name__ == "__main__":
    main()
