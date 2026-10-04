"""edge_truth — ЧТО ГЛАЗ ДЕРЖИТ КРАЕМ ЗЕМЛИ И ЧТО ЭТО ЗА КРАЙ НА САМОМ ДЕЛЕ (судье смысла края, `edge_meaning_judge`).

Шаг 1 (здесь, `.venv`): запись идёт через живой тракт, и всякий край, который конус кладёт в ближнее пространство
(`Cone.keep`: вперёд · вбок · чтения `READINGS`), пишется вместе со своим местом в мире по истинной позе записи (поза — судье,
не органу): `media/<запись>/edges.npz` (`rows`: кадр · X · Y · дальность, м · чтения; `cols`). Шаг 2 — карта мира называет
каждый край (`map_truth.py <запись> edges`, `.venv-carla10`): бордюр (граница полосы движения и не-движения), разметка (граница
двух полос движения), внутри полосы, вне дороги, перекрёсток. Чтения меняются вместе с органом: правка `Cone._lines` — снять
заново.

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/edge_truth.py [запись = carla_ring_0919] [кадров = 1500]
"""
import os
import sys

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402


def main() -> int:
    import process.cone as C
    from api.runtime import Runtime
    from process.carla_host import CAM_X_M
    from utils.recording import POSE_COLS, Recording
    name = sys.argv[1] if len(sys.argv) > 1 else "carla_ring_0919"
    rec = Recording(name)
    n = min(rec.n, int(sys.argv[2]) if len(sys.argv) > 2 else 1500)
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    rt._stream()
    at = {"k": 0}
    rows = []
    keep = C.Cone.keep

    def kept(self, stand, edges):
        if len(edges):
            eh = float(rec.law_at(at["k"])["eye_h"])
            p = rec.poses[at["k"]]
            yaw = np.radians(float(p[POSE_COLS.index("yaw")]))
            x0, y0 = float(p[POSE_COLS.index("x")]), float(p[POSE_COLS.index("y")])
            f, s = CAM_X_M + edges[:, 0] * eh, edges[:, 1] * eh             # от корня кузова, вправо — плюс (оси CARLA)
            rows.append(np.c_[np.full(len(edges), at["k"]), x0 + f * np.cos(yaw) - s * np.sin(yaw),
                              y0 + f * np.sin(yaw) + s * np.cos(yaw), edges[:, 0] * eh, edges[:, 2:]])
        return keep(self, stand, edges)

    C.Cone.keep = kept
    for k in range(n):
        at["k"] = k
        fk = rec.feed_kwargs(k)
        rec.drive(rt._video_stream.body, k)
        rt.wheel.live_frame(False, 0.0, fk["law"], rec.dt, parvo=False)
        rt.feed_video_frame(rec.frame(k), frame_right=fk["frame_right"], depth_law=fk["law"], dt=rec.dt, parvo=True)
        rt.wheel._motor_emit({}, fk["law"])
        rt.live(rec.dt)
    out = os.path.join(rec.dir, "edges.npz")
    np.savez_compressed(out, rows=np.concatenate(rows), cols=np.array(["k", "X", "Y", "dist_m"] + list(C.READINGS)))
    print(f"записано {out}: {sum(len(r) for r in rows)} краёв за {n} кадров — теперь map_truth.py {name} edges")
    return 0


if __name__ == "__main__":
    sys.exit(main())
