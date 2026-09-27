"""record_continuity_probe — ОБЪЕКТНЫЙ ФАЙЛ НА ЗАПИСИ (роадмап 2): вещь есть то, на что села саккада; «та же» — что мир
ПЕРЕНЁС. Судья — перенос ПО ПОЗЕ ТЕЛА ⊕ ДАЛЬНОСТЬ ЗАПИСИ (истина мира), НЕ семантика (`docs/eye.md` §13;
Игорь 09-06). Глубина здесь — у судьи, не у органа (орган дальность в перенос не берёт, 09-08).

Прямой участок записи, единственный путь входа (`feed_video_frame` → `Stream` → `look_moment`: один
взгляд на миг), поворот тела — приором поля. Судья переносит ПРОШЛУЮ посадку как точку мира: пиксель ⊕ дальность → точка → поза сдвинулась →
направление СЕЙЧАС. Если новая посадка легла в фовеальную полосу этого направления (глаз сел на ту же
точку мира), вырыта ли ТА ЖЕ яма, что и прошлой посадкой? Соперник — прошлая посадка, перенесённая
ПЕРЕПУТАННОЙ позой (сдвиг другого кадра).
⊗ Первая редакция (09-09) проверяла связь тем же правилом, каким орган её делает (файл накрыл посадку
  → та же яма): 14/14 против 14/14 у соперника — тавтология, снята.

⚠ ПРЕ-РЕГИСТРАЦИЯ:
  ⓐ ДОЛЯ «та же яма» среди посадок на перенесённую точку — у своей позы выше, чем у перепутанной.
  ⓑ печатается: сколько посадок вообще легло на перенесённую точку (глаз возвращается к вещам?), ям к концу.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/record_continuity_probe.py   RC_N=40 RC_START=300
"""
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")

import numpy as np                                                        # noqa: E402

from adapters.eye import default_eye, focal_px, _BAND_EDGES               # noqa: E402
from process.saccade import gaze_frac                                     # noqa: E402
from utils.recording import Recording, FRAME_DT, POSE_COLS                # noqa: E402

N, START = int(os.environ.get("RC_N", 160)), int(os.environ.get("RC_START", 300))   # на 40 кадрах возвратов взгляда нет — судить нечего


def world_point(px, py, z, pose, shape, f):
    """Пиксель ⊕ дальность вдоль оси → точка мира (x, y, высота над глазом) при позе (x, y, yaw°)."""
    H, W = shape
    X = (px - W * 0.5) / f * z                      # вправо
    Y = -(py - H * 0.5) / f * z                     # вверх
    psi = math.radians(float(pose[2]))
    fwd, right = (math.cos(psi), math.sin(psi)), (-math.sin(psi), math.cos(psi))
    return (pose[0] + z * fwd[0] + X * right[0], pose[1] + z * fwd[1] + X * right[1], Y)


def direction(P, pose):
    """Точка мира → направление от оси камеры при позе: (рад вправо, рад вверх) или None (за спиной)."""
    psi = math.radians(float(pose[2]))
    fwd, right = (math.cos(psi), math.sin(psi)), (-math.sin(psi), math.cos(psi))
    d = (P[0] - pose[0], P[1] - pose[1])
    Z = d[0] * fwd[0] + d[1] * fwd[1]
    X = d[0] * right[0] + d[1] * right[1]
    if Z <= 0.5:
        return None
    return (math.atan(X / Z), math.atan(P[2] / Z))


def main():
    from api.runtime import Runtime
    rec, rt = Recording("carla_full"), Runtime()
    # ⊙ ИСТИНА СУДЬИ — метры записи (`depths.npy`, небо = 1000): судит перенос, органу не подаётся (орган кормится
    #   парой через `feed_kwargs`; даровой ветви у записи нет с 09-13)
    depths = np.load(os.path.join(rec.dir, "depths.npy"), mmap_mode="r")
    ci = {c: k for k, c in enumerate(POSE_COLS)}
    poses = rec.poses[:, [ci["x"], ci["y"], ci["yaw"]]]
    eye = default_eye()
    fov = float(eye._ang[1][_BAND_EDGES[1]])
    rng = np.random.default_rng(5)
    # миг живого пути — у его узнавания (`Vision.recognise_moment`), как его берёт судья записи: органы не трогаются
    moments = []
    vs = rt._stream()
    rt.vision.recognise_moment = lambda m, _o=rt.vision.recognise_moment: (moments.append(m), _o(m))[1]
    shape = np.asarray(rec.frame(START)).shape[:2]
    f = focal_px(90.0, shape[1])
    lands = []                                                  # (кадр, (px, py), взгляд, яма)
    for i in range(START, START + N):
        kw = rec.feed_kwargs(i)
        rec.drive(vs.body, i)                                    # каналы кадра — телу потока
        rt.feed_video_frame(np.asarray(rec.frame(i), np.uint8),
                            frame_right=np.asarray(kw["frame_right"], np.uint8),
                            frame_wide=kw.get("frame_wide"), depth_law=kw["law"], dt=rec.dt, parvo=True)
        m = moments[-1]
        act = m["look"]["act"]
        dug = m["dug"]
        if act is None or dug is None:             # взгляд в полёте ямы не роет — это не посадка
            lands.append(None)
            continue
        # пиксель посадки — из взгляда тем же законом, каким глаз переводит угол (`saccade.gaze_frac`):
        # истина судьи лежит в пикселях записи
        gx, gy = gaze_frac(act, shape, 90.0)
        lands.append((i, (int(round(gx * shape[1])), int(round(gy * shape[0]))), tuple(act),
                      int(dug["w"]) if dug is not None else -1))
    own = {"try": 0, "hit": 0}
    shuf = {"try": 0, "hit": 0}
    for k in range(1, len(lands)):
        a, b = lands[k - 1], lands[k]
        if a is None or b is None:
            continue
        ia, ib = a[0], b[0]
        dm = np.asarray(depths[ia], dtype=float)
        px, py = a[1]
        z = float(dm[min(int(py * dm.shape[0] / shape[0]), dm.shape[0] - 1),
                    min(int(px * dm.shape[1] / shape[1]), dm.shape[1] - 1)])
        if not np.isfinite(z) or z <= 0.0:
            continue
        P = world_point(px, py, z, poses[ia], shape, f)
        for tag, pose_now in (("own", poses[ib]),
                              ("shuf", poses[ia] + (poses[rng.integers(START + 1, START + N)] - poses[rng.integers(START, START + N - 1)]))):
            d = direction(P, pose_now)
            if d is None:
                continue
            act = b[2]
            if math.hypot(act[0] - d[0], act[1] - d[1]) <= fov:      # глаз сел на перенесённую точку
                acc = own if tag == "own" else shuf
                acc["try"] += 1
                acc["hit"] += int(b[3] == a[3] and a[3] >= 0)
    t = rt.thing._things
    print("=" * 88)
    print(f"ОБЪЕКТНЫЙ ФАЙЛ НА ЗАПИСИ (роадмап 2) — кадры {START}…{START + N - 1}, 1 фиксация, поворот тела приором")
    print(f"  ⓐ посадка на точку мира, перенесённую позой ⊕ дальностью → та же яма:")
    print(f"       своя поза      {own['hit']}/{own['try']}  ({100 * own['hit'] / max(1, own['try']):.0f}%)")
    print(f"       перепутанная   {shuf['hit']}/{shuf['try']}  ({100 * shuf['hit'] / max(1, shuf['try']):.0f}%)")
    print(f"  ⓑ ям к концу {t.n_wells} на {N} кадров · посадок на перенесённую точку {own['try']} (возвраты глаза к вещам)")
    ok = own["try"] > 0 and (own["hit"] / own["try"]) > (shuf["hit"] / max(1, shuf["try"]))
    print(f"  ⇒ {'ФАЙЛ ЖИВЁТ ПЕРЕНОСОМ МИРА' if ok else '⊗ перенос не отличает вещь от перепутанного'}")
    print("=" * 88)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
