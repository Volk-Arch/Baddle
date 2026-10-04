"""edge_meaning_judge — ОТЛИЧАЕТ ЛИ ПРОЖИТЫЙ СМЫСЛ КРАЯ БОРДЮР ОТ РАЗМЕТКИ (Игорь 10-04: «субстрат должен понять, что ямы и
бордюры — это больно, чёткая связь»).

Смысл края — наименьшие квадраты боли на чтения края (`Cone.meaning_to_dict`, Рескорла–Вагнер по многим признакам), прожитые
исходом; судья ставит его на края, что глаз держал на записи (`media/<запись>/edges.npz`: `edge_truth.py` ⊕ `map_truth.py
<запись> edges` — истина карты, судье, не органу) и меряет AUC ожидаемой боли: бордюр против разметки, ближе 15 м, вне
перекрёстков. Без связки — потолок самих чтений: веса, найденные на первой половине кадров, судятся на второй.

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/edge_meaning_judge.py [связка.json …]   env: RT_SET (запись,
carla_ring_0919)"""
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ground(name: str = "carla_ring_0919"):
    """(чтения с единицей впереди, бордюр ли, кадр) у краёв ближе 15 м — бордюры и разметка; None — истины краёв нет."""
    path = os.path.join(_ROOT, "media", name, "edges.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path)
    if "lab" not in z.files:
        return None
    D, lab = z["rows"], z["lab"]
    sel = (D[:, 3] < 15.0) & np.isin(lab, (1, 2))
    return np.c_[np.ones(int(sel.sum())), D[sel, 4:]], (lab[sel] == 2).astype(float), D[sel, 0], [str(c) for c in z["cols"][4:]]


def auc(score, y) -> float:
    r = np.argsort(np.argsort(score)) + 1.0
    npos = float(y.sum())
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))


def judge(meaning: dict, name: str = "carla_ring_0919") -> "float | None":
    """AUC ожидаемой боли прожитого смысла, бордюр против разметки; None — истины краёв нет или чтения не те."""
    g = ground(name)
    if g is None or list(meaning["readings"]) != g[3]:
        return None
    w = np.linalg.solve(np.asarray(meaning["A"], dtype=float), np.asarray(meaning["z"], dtype=float))
    return auc(np.clip(g[0] @ w, 0.0, 1.0), g[1])


def main() -> int:
    name = os.environ.get("RT_SET", "carla_ring_0919")
    g = ground(name)
    if g is None:
        print(f"нет истины краёв: edge_truth.py {name} ⊕ map_truth.py {name} edges")
        return 1
    X, y, k, cols = g
    print(f"чтения {cols} · бордюров {int(y.sum())} · разметки {int((1 - y).sum())}")
    if len(sys.argv) == 1:
        tr = k < np.median(k)
        w = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        print(f"потолок чтений — веса первой половины кадров на второй: AUC {auc(X[~tr] @ w, y[~tr]):.3f} · веса {np.round(w, 3)}")
    for path in sys.argv[1:]:
        m = json.load(open(path, encoding="utf-8"))["meaning"]
        print(f"{path}: AUC бордюр против разметки {judge(m, name):.3f} · веса "
              f"{np.round(np.linalg.solve(np.asarray(m['A']), np.asarray(m['z'])), 3)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
