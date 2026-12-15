"""edge_truth — ЧТО ГЛАЗ ДЕРЖИТ КРАЕМ ЗЕМЛИ И ЧТО ЭТО ЗА КРАЙ НА САМОМ ДЕЛЕ (судье смысла края, `lives_judge edges`).

Шаг 1 (здесь, `.venv`): запись идёт через живой тракт, и всякий край, который конус кладёт в ближнее пространство
(`Cone.keep`: вперёд · вбок · чтения `READINGS`), пишется вместе со своим местом в мире по истинной позе записи (поза — судье,
не органу): `media/<запись>/edges.npz` (`rows`: кадр · X · Y · дальность, м · чтения; `cols`). Шаг 2 — карта мира называет
каждый край (`map_truth.py <запись> edges`, `.venv-carla10`): бордюр (граница полосы движения и не-движения), разметка (граница
двух полос движения), внутри полосы, вне дороги, перекрёсток. Чтения меняются вместе с органом: правка чтений края
(`witnesses.ground_lines` · `cells_t` через `Cone._read`) — снять заново.

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/edge_truth.py <запись — снятая от покоя> [кадров = 1500]
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402


def main() -> int:
    import body.path as C
    from house.runtime import Runtime
    from world.carla_host import CAM_X_M
    from world.record import POSE_COLS, Recording
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    name = sys.argv[1]
    rec = Recording(name)
    n = min(rec.n, int(sys.argv[2]) if len(sys.argv) > 2 else 1500)
    rt = Runtime(auto_load=False)
    at = {"k": 0}
    rows = []
    keep = C.Cone.keep

    def kept(self, stand, edges, cand, eyes, t):
        if len(edges):
            eh = float(rec.law_at(at["k"])["eye_h"])
            p = rec.poses[at["k"]]
            yaw = np.radians(float(p[POSE_COLS.index("yaw")]))
            x0, y0 = float(p[POSE_COLS.index("x")]), float(p[POSE_COLS.index("y")])
            f, s = CAM_X_M + edges[:, 0] * eh, edges[:, 1] * eh             # от корня кузова, вправо — плюс (оси CARLA)
            rows.append(np.c_[np.full(len(edges), at["k"]), x0 + f * np.cos(yaw) - s * np.sin(yaw),
                              y0 + f * np.sin(yaw) + s * np.cos(yaw), edges[:, 0] * eh, edges[:, 2:]])
        return keep(self, stand, edges, cand, eyes, t)

    C.Cone.keep = kept
    from world.sources import replay
    for k in range(n):
        at["k"] = k
        replay(rt, rec, k)
    out = os.path.join(rec.dir, "edges.npz")
    np.savez_compressed(out, rows=np.concatenate(rows), cols=np.array(["k", "X", "Y", "dist_m"] + list(C.READINGS)))
    print(f"записано {out}: {sum(len(r) for r in rows)} краёв за {n} кадров — теперь map_truth.py {name} edges")
    return 0


if __name__ == "__main__":
    sys.exit(main())
