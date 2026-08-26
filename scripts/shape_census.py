"""shape_census — СКОЛЬКО СТРОК КОДА ЛЕЖИТ НА КАЖДОМ ЭТАЖЕ ЗРИТЕЛЬНОГО ТРАКТА.

## ⊙ ПОВОД

`docs/vision-field.md` §12bis ссылается на `shape_census`, которого в дереве НЕТ, а его числа
(08-25) устарели: 08-27 снесены `scene.py`, `eye_field.py` и поле доступности, и перепись стала
описывать то, чего нет. Док, ссылающийся на несуществующий прибор, есть та же болезнь, что и
объявление без исполнения.

## ⊙ ЧТО СЧИТАЕТСЯ И ПОЧЕМУ ИМЕННО ТАК

Считается **КОД**, а не строки: пустые, комментарии и докстринги не в счёт. У дома проза в тракте
занимает больше половины файла и она НАМЕРЕННА (в ней живут запреты и числа) — но мерить форму
надо тем, что исполняется.

Форма, относительно которой всё раскладывается (рамка Игоря 08-25):

    два глаза ⊕ время ⊕ корректоры  ──▶  Ψ(x)  ──▶  ВОПРОСЫ  ──▶  ПРИМИТИВЫ
                                                   в единицах σ    объекты · пол · путь

⊙ Габоры в эту форму НЕ входят и стоя́т ДО неё: они ОЦЕНЩИК внутри EVIDENCE. Их считаем отдельной
строкой именно затем, чтобы про них не забывали — они лежат в `adapters/`, а не в `process/`.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/shape_census.py
"""
from __future__ import annotations

import ast
import io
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

#: ⊙ ЭТАЖИ. Файл целиком либо ИМЕНА функций внутри файла — иначе `video.py` (1326 строк) слился бы
#: в одну строку переписи, а в нём лежат ДВА разных этажа: канал глубины и оркестрация тика.
FLOORS = [
    ("⓪ ОЦЕНЩИК — банк Габоров ⊕ оптика", [("adapters/phase_visual.py", None)]),
    ("① КАНАЛ ГЛУБИНЫ — стерео, сшивка, вердикт", [
        ("process/video.py", {"_phase_at", "_earned_disparity", "triangulate", "_sample_angles",
                              "_gaze_pose", "_frac_from_angle", "phase_noise_px"})]),
    ("② СЕТЧАТКА — углы, следы, популяция, σ", [("process/retina_ops.py", None)]),
    ("③ ПОЛЕ — состояние ⊕ три операции", [
        ("process/vision_core.py", {"__init__", "grid", "_blank", "advect", "settle", "evidence",
                                    "_regrid", "of", "law", "focal", "step", "extents", "turned",
                                    "_view_on_angles", "_align_right"})]),
    ("④ ВОПРОСЫ К ПОЛЮ — чтения по требованию", [
        ("process/vision_core.py", {"_q_z", "_q_floor", "_q_flow", "_q_unlike",
                                    "_q_regions", "_q_chroma_edge", "_q_absorb", "surfaces",
                                    "_surfaces", "resid", "__getattr__"})]),
    ("⑤ ВЕРДИКТ ⊕ ОЧЕРТАНИЯ", [("process/figure_ground.py", None)]),
    ("⑥ ВЗГЛЯД", [("process/saccade.py", None)]),
    ("⑦ ТЕЛО — корректоры", [("process/body.py", None)]),
    ("⑧ ОРКЕСТРАЦИЯ ТИКА — всё остальное в video.py", [("process/video.py", "ОСТАТОК")]),
]


def _code_lines(node, src_lines):
    """Строк КОДА в узле: без пустых, без комментариев, без докстринга."""
    a, b = node.lineno, getattr(node, "end_lineno", node.lineno)
    skip = set()
    for n in ast.walk(node):
        if (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, str)):
            skip.update(range(n.lineno, getattr(n.value, "end_lineno", n.lineno) + 1))
    k = 0
    for i in range(a, b + 1):
        if i in skip:
            continue
        s = src_lines[i - 1].strip()
        if s and not s.startswith("#"):
            k += 1
    return k


def _file_census(path):
    """→ (всего строк, код всего, {имя функции: код}). Верхний уровень тоже считается."""
    src = io.open(os.path.join(_ROOT, path), encoding="utf-8").read()
    lines = src.split("\n")
    tree = ast.parse(src)
    per = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            per[n.name] = per.get(n.name, 0) + _code_lines(n, lines)
    total_code = _code_lines(tree, lines) if hasattr(tree, "lineno") else sum(
        1 for s in lines if s.strip() and not s.strip().startswith("#"))
    # ⚠ верх модуля считается отдельно: докстринг модуля из него уже вычтен обходом выше не будет,
    #   поэтому берём разность «всё минус функции» только для справки.
    return len(lines), total_code, per


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    files = {}
    for _, parts in FLOORS:
        for path, _sel in parts:
            if path not in files:
                files[path] = _file_census(path)

    rows, used = [], {}
    for name, parts in FLOORS:
        k = 0
        for path, sel in parts:
            n_all, n_code, per = files[path]
            if sel is None:
                k += n_code
                used.setdefault(path, set()).update(per)
            elif sel == "ОСТАТОК":
                # ⊙ ОСТАТОК СЧИТАЕТСЯ ОТ ФАЙЛА ЦЕЛИКОМ, а не суммой функций: иначе код верхнего
                #   уровня модуля выпал бы из переписи молча — а это ровно та дыра, которой
                #   перепись и не должна иметь.
                k += n_code - sum(per[nm] for nm in used.get(path, set()) if nm in per)
            else:
                got = {nm for nm in sel if nm in per}
                k += sum(per[nm] for nm in got)
                used.setdefault(path, set()).update(got)
                miss = sel - got
                if miss:
                    rows.append(("  ⚠ не найдено в " + path, sorted(miss)))
        rows.append((name, k))

    tot = sum(v for n, v in rows if isinstance(v, int))
    print(f"\n  ЭТАЖ                                            строк кода    доля")
    for n, v in rows:
        if isinstance(v, int):
            print(f"  {n:46s} {v:8d}   {v / max(tot, 1) * 100:5.1f}%")
        else:
            print(f"  {n}: {', '.join(v)}")
    print(f"  {'ИТОГО':46s} {tot:8d}")

    print("\n  ФАЙЛЫ ЦЕЛИКОМ — строк всего против строк кода (проза = разность)")
    for path in sorted(files):
        n_all, n_code, _ = files[path]
        print(f"      {path:34s} всего {n_all:5d}   код {n_code:5d}   "
              f"проза {(n_all - n_code) / max(n_all, 1) * 100:4.0f}%")
    print("\n  ⊙ Проза НАМЕРЕННА: в ней живут запреты и числа, которыми они куплены.")
    print("  ⊙ Габоры считаются ОТДЕЛЬНОЙ строкой и лежат в `adapters/`, а не в `process/` —")
    print("    именно потому про них и забывают, когда чертят форму тракта.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
