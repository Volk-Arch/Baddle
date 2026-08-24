"""twice — ЧТО В ТРАКТЕ СЧИТАЕТСЯ ДВАЖДЫ. Одинаковый расчёт в двух местах есть ДВЕ ПРАВДЫ.

Рамка Игоря (08-26): «искать, что на что заменяется и чтобы не считалось несколько раз».
Прибор статический: нормализует КАЖДОЕ выражение (имена переменных стираются, остаётся ФОРМА
расчёта) и ищет формы, встречающиеся в разных местах. Две копии одной физики расходятся молча —
это тот же класс, что «два места рождения вердикта».

⚠ ПРИБОР ДАЁТ КАНДИДАТОВ, А НЕ ВЕРДИКТ: одинаковая форма бывает у разных вопросов (`a / max(b,eps)`
встречается всюду). Поэтому берётся только ГЛУБОКОЕ выражение — не меньше `MIN_NODES` узлов.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/twice_probe.py
     TW_NODES=… минимум узлов (умолчание 12)
"""
import ast
import collections
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

FILES = ["process/video.py", "process/eye_field.py", "process/scene.py", "process/retina_ops.py",
         "process/figure_ground.py", "process/motion_field.py", "process/affordance_field.py",
         "process/saccade.py", "adapters/phase_visual.py", "api/runtime_sensors.py"]
MIN_NODES = int(os.environ.get("TW_NODES", 12))


class _Blind(ast.NodeTransformer):
    """Стереть ИМЕНА и числа — остаётся форма расчёта."""

    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id="_", ctx=node.ctx), node)

    def visit_Attribute(self, node):
        self.generic_visit(node)
        return ast.copy_location(ast.Attribute(value=node.value, attr="_", ctx=node.ctx), node)


def main() -> int:
    seen = collections.defaultdict(list)
    for rel in FILES:
        p = os.path.join(_ROOT, rel)
        if not os.path.exists(p):
            continue
        src = open(p, encoding="utf-8").read()
        tree = ast.parse(src)
        owner = {}
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for n in ast.walk(fn):
                    owner[id(n)] = fn.name
        for node in ast.walk(tree):
            if not isinstance(node, (ast.BinOp, ast.Call, ast.Compare)):
                continue
            n_nodes = sum(1 for _ in ast.walk(node))
            if n_nodes < MIN_NODES:
                continue
            try:
                blind = _Blind().visit(ast.parse(ast.unparse(node), mode="eval"))
                key = ast.dump(blind)
            except (SyntaxError, ValueError):
                continue
            seen[key].append((rel, owner.get(id(node), "<модуль>"), node.lineno,
                              ast.unparse(node)[:88]))

    dups = {k: v for k, v in seen.items()
            if len({(x[0], x[1]) for x in v}) > 1}
    print("=" * 92)
    print(f"ФОРМ РАСЧЁТА, встречающихся в РАЗНЫХ местах: {len(dups)}   (узлов ≥ {MIN_NODES})")
    print("=" * 92)
    for k, v in sorted(dups.items(), key=lambda kv: -len(kv[1]))[:20]:
        places = sorted({(x[0], x[1], x[2]) for x in v})
        print(f"\n  {v[0][3]}")
        for rel, fn, ln in places:
            print(f"      {rel}:{ln}  {fn}")
    print("\n⚠ Кандидаты, не приговор: одна форма бывает у разных вопросов. Проверять по существу.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
