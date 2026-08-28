"""ФУНКЦИИ-БЛИЗНЕЦЫ ПО ВСЕМУ ДЕРЕВУ — кто делает то же, что уже делает кто-то другой.

⊙ ПОВОД. `cohesion_probe ④` ищет близнецов ВНУТРИ одного пространства `self` и нашёл настоящий
дубль (`_visual_envelope` ≡ `_visual_features["envelope"]`, cos ровно 1.0000). Но копия не обязана
жить в одном классе: четыре копии фронт-энда чтения в `video.py` были МЕТОДАМИ, а `_read_coherence`
рядом — модульной функцией. ⇒ мера должна брать ВСЁ дерево и не зависеть от `self`.

## ВЕЛИЧИНА (названа ДО замера)

Подпись функции = **что она ТРОГАЕТ и ЗОВЁТ**: множество имён атрибутов (`.attr`) ⊕ имён вызываемых
функций. Не текст и не AST-форма: копия, переписанная другими словами, останется копией, если
дёргает те же ручки. Близость — Жаккар по этому множеству.

  ⚠ Это КАНДИДАТЫ, а не вердикт (08-11: из 14 «мёртвых» ложными оказались семь). Совпадение подписи
    бывает у двух ЭКЗЕМПЛЯРОВ ОДНОГО ПАТТЕРНА — `miss_goal`/`record_goal_violation` дёргают одни
    ручки и при этом честно разные. Судит чтение, и вопрос читателю один: **два решения одной
    задачи (дубль) или два разных акта на общем механизме (паттерн)?**

## ЧЕСТНЫЕ ГРАНИЦЫ

  · подпись слепа к КОНСТАНТАМ и к порядку — две функции с одной ручкой и разными числами похожи;
  · маленькие наборы отсеиваются (`MIN_NAMES`): у трёхстрочной обёртки совпадение ничего не значит;
  · `scripts/` не смешиваются с организмом: у проб копипаста законна, но пара проба↔орган важна —
    печатается отдельной секцией («орган переписан внутри пробы» — уже ловилось 07-30).

⊙ ГЕЙТ НА СОДЕРЖАНИЕ: прибор ОБЯЗАН находить `scout`↔`pump` (известная пара, подпись совпадает
1.00). Не нашёл — сломана мера, а не дерево чисто.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/twin_probe.py
     TP_BAR=0.75 — порог Жаккара · TP_MIN=6 — минимум имён в подписи · TP_FULL=1 — все пары
"""
from __future__ import annotations

import ast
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

BAR = float(os.environ.get("TP_BAR", "0.75"))
MIN_NAMES = int(os.environ.get("TP_MIN", "6"))
FULL = os.environ.get("TP_FULL", "") == "1"
SKIP = {"__pycache__", "worktrees", ".venv", ".venv-carla10", ".git", "media", "data",
        "metadrive-src", "node_modules", ".claude", "Carla2"}
ORGANISM = ("api", "core", "process", "memory", "utils", "sensors", "adapters", "radio")


class Fn:
    __slots__ = ("path", "name", "lineno", "lines", "names")

    def __init__(self, path, name, lineno, lines, names):
        self.path, self.name, self.lineno = path, name, lineno
        self.lines, self.names = lines, names

    @property
    def where(self) -> str:
        return f"{self.path}:{self.lineno}"


def signature(node) -> set[str]:
    """ЧТО функция трогает и зовёт — ручки, а не текст."""
    out: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute):
            out.add(sub.attr)
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
            out.add(sub.func.id)
    return out


def functions(roots) -> list[Fn]:
    out: list[Fn] = []
    for root in roots:
        base = os.path.join(_ROOT, root)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, names in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP]
            for n in names:
                if not n.endswith(".py"):
                    continue
                p = os.path.join(dirpath, n)
                rel = os.path.relpath(p, _ROOT).replace(os.sep, "/")
                try:
                    tree = ast.parse(open(p, encoding="utf-8").read())
                except (SyntaxError, UnicodeDecodeError, OSError):
                    continue
                #: ⊗ ВЛОЖЕННАЯ ФУНКЦИЯ ВСЕГДА ПОХОЖА НА СВОЕГО РОДИТЕЛЯ — подпись родителя
                #: ВКЛЮЧАЕТ её собственную (`ast.walk` идёт вглубь), и первые семь пар первого
                #: прогона были ровно такими (`query_action_graph` ↔ `_fn` внутри неё). Берутся
                #: только функции ВЕРХНЕГО уровня модуля и тела класса.
                tops = list(tree.body)
                for item in tree.body:
                    if isinstance(item, ast.ClassDef):
                        tops.extend(item.body)
                for sub in tops:
                    if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    sig = signature(sub)
                    if len(sig) < MIN_NAMES:
                        continue
                    span = (sub.end_lineno or sub.lineno) - sub.lineno + 1
                    out.append(Fn(rel, sub.name, sub.lineno, span, sig))
    return out


def pairs(a: list[Fn], b: "list[Fn] | None" = None) -> list:
    rows = []
    same = b is None
    b = b if b is not None else a
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if same and j <= i:
                continue
            if x.path == y.path and x.name == y.name:
                continue
            inter = len(x.names & y.names)
            if not inter:
                continue
            jac = inter / len(x.names | y.names)
            if jac >= BAR:
                rows.append((jac, inter, x, y))
    rows.sort(key=lambda r: (-r[0], -(r[2].lines + r[3].lines)))
    return rows


def show(tag: str, rows: list, limit: int = 18) -> None:
    print(f"\n{tag}  —  {len(rows)} пар")
    for jac, inter, x, y in (rows if FULL else rows[:limit]):
        print(f"  {jac:.2f} [{inter:>2}]  {x.name} ({x.lines}) {x.where}")
        print(f"             ↔ {y.name} ({y.lines}) {y.where}")
    if len(rows) > limit and not FULL:
        print(f"  … ещё {len(rows) - limit} (TP_FULL=1)")


def main() -> int:
    organism = functions(ORGANISM)
    probes = functions(["scripts"])
    if len(organism) < 100:
        print(f"⚠ ПРИБОР ПУСТ: функций организма {len(organism)} — отказ разбора")
        return 1

    inner = pairs(organism)
    cross = pairs(organism, probes)

    #: ⊙ ГЕЙТ НА СОДЕРЖАНИЕ — известная пара обязана найтись
    canary = any({x.name, y.name} == {"scout", "pump"} for _j, _i, x, y in inner)
    print(f"функций организма {len(organism)} · в пробах {len(probes)} · "
          f"порог {BAR} · минимум имён {MIN_NAMES}")
    print(f"канарейка scout↔pump найдена: {canary}")
    if not canary:
        print("⚠ МЕРА СЛОМАНА: известная пара не найдена — числу ниже верить нельзя")
        return 1

    show("⊗ БЛИЗНЕЦЫ ВНУТРИ ОРГАНИЗМА", inner)
    show("⊙ ОРГАН ↔ ПРОБА (проба переписала орган вместо того, чтобы звать)", cross)
    print("\n⊙ Вопрос читателю по каждой паре: ДВА РЕШЕНИЯ ОДНОЙ ЗАДАЧИ (дубль — снять) "
          "или ДВА АКТА на общем механизме (паттерн — оставить)?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
