"""map_truth — ИСТИНА КАРТЫ МИРА ВДОЛЬ ДУГ для записи: где можно ехать, спрашивается у самой карты мира, офлайн.

`carla.Map` собирается из файла карты (`Carla2/…/OpenDrive/Town10HD_Opt.xodr`) БЕЗ симулятора и отвечает про любую точку
земли: полоса движения · обочина · тротуар · ничего. Это истина того же рода, что ось полосы у живого судьи
(`carla_host`: `get_waypoint`), а не семантика записи. Для каждого кадра записи от позы тела проводится население дуг
(кривизна −0.08…+0.08 1/м, вправо — плюс) и на каждом метре дуги до 50 м спрашивается карта. Пишет
`media/<запись>/arcs.npz`: `idx` (кадры) · `kappas` · `s_grid` · `lab` (кадр × дуга × метр: 1 — полоса движения, 2 —
обочина, 3 — тротуар, 0 — ничего, 4 — прочее) · `junc` (ближайшая полоса — перекрёсток: внутри перекрёстка карта молчит на
асфальте, такие «ничего» — неизвестность, не край) · `body` (кадр: в перекрёстке ли тело · метров до оси ближайшей полосы).
Проверено 09-20: учитель лежит в 6…7 см от оси полосы по карте; на входе в изгиб кольца самая свободная дуга карты
κ +0.032 при дуге учителя +0.027…0.039. Читает `record_judge arcs`.

Идёт в окружении CARLA (без torch):
    PYTHONIOENCODING=utf-8 .venv-carla10/Scripts/python.exe scripts/map_truth.py carla_ring_0919 [шаг кадров = 2]
    … map_truth.py carla_ring_0919 edges — называет края, что держит глаз (`edge_truth.py` → `media/<запись>/edges.npz`):
    0 внутри полосы движения · 1 разметка (граница двух полос движения) · 2 бордюр (граница полосы движения и не-движения) ·
    3 вне дороги · 4 перекрёсток (карта на асфальте молчит); пишет `lab` в тот же файл.
"""
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import carla  # noqa: E402

from world import record as R  # noqa: E402
from world.record import Recording  # noqa: E402

XODR = os.path.join(_ROOT, "Carla2", "CarlaUnreal", "Content", "Carla", "Maps", "OpenDrive", "Town10HD_Opt.xodr")
KAPPAS = np.linspace(-0.08, 0.08, 21)          # дуги, 1/м, вправо — плюс
S_GRID = np.arange(1.0, 51.0, 1.0)             # вдоль дуги, м


def edges(cmap, name) -> int:
    """Края, что держит глаз, — карте: бордюр, разметка, внутри, вне, перекрёсток (полоса границы — 0.35 м от края полосы)."""
    lt = carla.LaneType
    path = os.path.join(_ROOT, "media", name, "edges.npz")
    z = dict(np.load(path))
    D = z["rows"]
    lab = np.full(len(D), 5, dtype=np.int8)
    for j in range(len(D)):
        x, y = float(D[j, 1]), float(D[j, 2])
        wp = cmap.get_waypoint(carla.Location(x, y, 0.0), project_to_road=True, lane_type=lt.Any)
        if wp is None:
            lab[j] = 3
            continue
        if wp.is_junction:
            lab[j] = 4
            continue
        c, rv = wp.transform.location, wp.transform.get_right_vector()
        d = (x - c.x) * rv.x + (y - c.y) * rv.y
        here = wp.lane_type == lt.Driving
        if abs(d) <= 0.5 * wp.lane_width - 0.35:
            lab[j] = 0 if here else 3
            continue
        nb = wp.get_right_lane() if d > 0 else wp.get_left_lane()
        there = nb is not None and nb.lane_type == lt.Driving
        lab[j] = 1 if here and there else (2 if here != there else 3)
    z["lab"] = lab
    np.savez_compressed(path, **z)
    print(f"записано {path}: " + " · ".join(f"{n} {int((lab == i).sum())}" for i, n in
                                            enumerate(("внутри", "разметка", "бордюр", "вне", "перекрёсток"))))
    return 0


def main() -> int:
    name = sys.argv[1]
    with open(XODR, "r", encoding="utf-8") as fh:
        cmap = carla.Map("Town10HD_Opt", fh.read())
    if len(sys.argv) > 2 and sys.argv[2] == "edges":
        return edges(cmap, name)
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    lt = carla.LaneType
    code = {lt.Driving: 1, lt.Shoulder: 2, lt.Sidewalk: 3}

    def ask(x, y):
        loc = carla.Location(x=float(x), y=float(y), z=0.0)
        w = cmap.get_waypoint(loc, project_to_road=False, lane_type=lt.Any)
        wd = cmap.get_waypoint(loc, project_to_road=True, lane_type=lt.Driving)
        return (0 if w is None else code.get(w.lane_type, 4), bool(wd is not None and wd.is_junction),
                float(loc.distance(wd.transform.location)) if wd is not None else float("nan"))

    rec = Recording(name)
    idx = np.arange(0, rec.n, step)
    lab = np.full((idx.size, KAPPAS.size, S_GRID.size), -1, np.int8)
    junc = np.zeros(lab.shape, bool)
    body = np.zeros((idx.size, 2))
    t0 = time.time()
    for n, i in enumerate(idx):
        x0, y0, yaw = float(rec.poses[i, 0]), float(rec.poses[i, 1]), np.radians(float(rec.poses[i, R.POSE_COLS.index("yaw")]))
        c, s = np.cos(yaw), np.sin(yaw)
        for a, k in enumerate(KAPPAS):
            fw, rg = (S_GRID, np.zeros_like(S_GRID)) if abs(k) < 1e-9 else (np.sin(k * S_GRID) / k, (1.0 - np.cos(k * S_GRID)) / k)
            for j in range(S_GRID.size):
                lab[n, a, j], junc[n, a, j], _d = ask(x0 + fw[j] * c - rg[j] * s, y0 + fw[j] * s + rg[j] * c)
        _c, j0, d0 = ask(x0, y0)
        body[n] = (float(j0), d0)
        if n % 200 == 0:
            print(f"{name}: {n}/{idx.size} кадров, {time.time() - t0:.0f} с", flush=True)
    out = os.path.join(rec.dir, "arcs.npz")
    np.savez_compressed(out, idx=idx, kappas=KAPPAS, s_grid=S_GRID, lab=lab, junc=junc, body=body)
    print(f"записано {out}: {idx.size} кадров, учитель от оси полосы (медиана) {np.nanmedian(body[:, 1]):.2f} м")
    return 0


if __name__ == "__main__":
    sys.exit(main())
