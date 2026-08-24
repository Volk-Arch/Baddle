"""value_census — СКОЛЬКО ВЕЛИЧИН ТРАКТ СЧИТАЕТ И КТО ИХ ЧИТАЕТ.

Рамка Игоря (08-25): «множество параметров, которые считаются, вероятно не нужны». Прибор отвечает
на один вопрос: у КАЖДОЙ опубликованной величины — кто читатель, и не проба ли он один.

    ⊗ НИКТО          публикуется и не читается нигде             ⇒ мёртвый провод
    ⚠ ТОЛЬКО ПРОБЫ   в проде не читает никто                     ⇒ орган без потребителя
    ✓ ПРОД           читает тракт/акт                            ⇒ живая

⚠ Прибор ЗАНИЖАЕТ мёртвость: чтение внутри хозяина засчитывается, `getattr` по строке ловится не
всегда. Поэтому «мертво N%» сказать нельзя; можно сказать «у N величин читателей нуль или один».

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/value_census.py
     VC_ALL=1 — печатать все имена, а не только подозреваемых
"""
import ast
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

TRACT = ["process/video.py", "process/eye_field.py", "process/scene.py", "process/retina_ops.py",
         "process/figure_ground.py", "process/motion_field.py", "process/affordance_field.py",
         "process/saccade.py", "adapters/phase_visual.py"]
PROD = ["api", "process", "core", "adapters", "memory", "utils", "sensors"]


def _files(dirs):
    out = []
    for d in dirs:
        for root, _dn, fn in os.walk(os.path.join(_ROOT, d)):
            if "__pycache__" in root:
                continue
            out += [os.path.join(root, f) for f in fn if f.endswith(".py")]
    return out


def main() -> int:
    published = {}                      # имя → файл, где публикуется
    for rel in TRACT:
        p = os.path.join(_ROOT, rel)
        src = open(p, encoding="utf-8").read()
        for node in ast.walk(ast.parse(src)):
            tgts = []
            if isinstance(node, ast.Assign):
                tgts = node.targets
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                tgts = [node.target]
            for t in tgts:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) \
                        and t.value.id == "self":
                    published.setdefault(t.attr, rel)

    prod_src = {f: open(f, encoding="utf-8").read()
                for f in _files(PROD) if "__pycache__" not in f}
    probe_src = {f: open(f, encoding="utf-8").read() for f in _files(["scripts"])}

    rows = []
    for name, home in sorted(published.items()):
        pat = re.compile(r"(?:\.|getattr\([^,]+,\s*[\"'])" + re.escape(name) + r"(?![\w])")
        in_prod = sum(1 for f, s in prod_src.items()
                      if f.endswith(os.path.basename(home)) is False and pat.search(s))
        in_home = len(pat.findall(prod_src.get(os.path.join(_ROOT, home.replace("/", os.sep)), "")))
        in_probe = sum(1 for s in probe_src.values() if pat.search(s))
        rows.append((name, home, in_prod, in_home, in_probe))

    dead = [r for r in rows if r[2] == 0 and r[4] == 0]
    probe_only = [r for r in rows if r[2] == 0 and r[4] > 0]
    live = [r for r in rows if r[2] > 0]
    print("=" * 92)
    print(f"ВЕЛИЧИН, ОПУБЛИКОВАННЫХ ТРАКТОМ: {len(rows)}")
    print(f"  ⊗ не читает НИКТО (даже проба)      {len(dead):4d}"
          f"   ⇒ мёртвый провод либо чтение внутри хозяина")
    print(f"  ⚠ читают ТОЛЬКО ПРОБЫ               {len(probe_only):4d}   ⇒ орган без потребителя")
    print(f"  ✓ читает прод                       {len(live):4d}")
    print("=" * 92)
    for title, group in (("⊗ НЕ ЧИТАЕТ НИКТО", dead), ("⚠ ТОЛЬКО ПРОБЫ", probe_only)):
        print(f"\n{title}")
        for name, home, _pr, hm, pb in sorted(group, key=lambda r: (r[1], r[0])):
            print(f"    {name:24s} {home:28s} внутри хозяина {hm:3d} · проб {pb}")
    if os.environ.get("VC_ALL"):
        print("\n✓ ЖИВЫЕ")
        for name, home, pr, hm, pb in sorted(live, key=lambda r: -r[2]):
            print(f"    {name:24s} {home:28s} файлов прода {pr:3d} · проб {pb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
