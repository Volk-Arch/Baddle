"""blindspot_probe — СЛЕПОЕ ПЯТНО: достраивает ли стоячее поле то, чего глаз не видит (прибор без бара ⊕ картинка).

У человека диск зрительного нерва стоит на 15.5° к виску и 1.5° ниже горизонта, ~5.5° × 7.5°, и мозг дыру не
замечает: достраивает окружением. Сетчатке ТРАКТА вырезается то же место (клетки, чьи центры легли в диск, — у
сетчатки в 550 клеток их четыре); нетронутый глаз читает те же кадры — это истина, тракту её не показывают. Клетка
пятна для поля — невидящая (`seen = False`): в сравнение с предсказанием она не входит, и держит поле в ней одно —
своё перенесённое предсказание. На кадр: согласие поля с истиной в пятне (комплексная корреляция мод), против согласия
на видимых клетках и против ЧУЖОГО кадра (истина двухсекундной давности в тех же клетках), ⊕ громкость поля в пятне
против истинной.

Что показывает (мерено 09-19, `carla_live20`, 400 кадров): видимое 0.99 · пятно 0.37 · чужой кадр 0.30 · громкость
10…40% истинной — поле достраивает пятно только ХОДОМ МИРА (перенос заносит то, что соседи видели мигом раньше) и
слабо; стоя, без движения, в пятне пусто. Пространственного достраивания по соседям у поля нет (боковое `_complete` —
`planning/rejected.md`). Пятно слева от фовеи на `carla_full` (24 клетки, `START=300 N_FRAMES=300 BS_RINGS=8:14
BS_SPOKES=3,4,5,6`): видимое 0.88 · пятно 0.32 · чужой кадр 0.09 · громкость 0.40 — то же.

Картинка — лента мигов: камера · глаз тракта (в пятне пусто) · поле · истина, вырезано вокруг пятна
(`media/blindspot/<set>_<start>.png`; media вне git).

usage: RT_SET=carla_live20 [START=0] [N_FRAMES=400] [BS_RINGS=a:b BS_SPOKES=i,j,…] [BS_SNAPS=1,4,10,25,60,150,300]
       PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/blindspot_probe.py
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
import adapters.eye as _eye  # noqa: E402
from field_render_probe import synth  # noqa: E402
from utils.recording import open_set  # noqa: E402

#: Диск зрительного нерва правого глаза в поле зрения, град: центр (к виску — вправо, ниже горизонта) и полуоси.
DISC_AT, DISC_HALF = (15.5, -1.5), (2.75, 3.75)
WRONG_AGO = 40                       # «чужой кадр» — истина этих же клеток столько кадров назад


def disc_cells(eye) -> np.ndarray:
    """Клетки сетчатки, накрывающие диск: кольца, чей охват пересекает его по эксцентриситету, × спицы, чей азимут
    лежит в его угловом размахе, — разметка у самой сетчатки, номеров клеток здесь нет."""
    edge = np.degrees(np.asarray(eye._ang[1], dtype=float))
    lo, hi = DISC_AT[0] - DISC_HALF[0], DISC_AT[0] + DISC_HALF[0]
    rings = np.flatnonzero((edge[1:] > lo) & (edge[:-1] < hi))
    a0 = np.arctan2(DISC_AT[1] - DISC_HALF[1], DISC_AT[0])
    a1 = np.arctan2(DISC_AT[1] + DISC_HALF[1], DISC_AT[0])
    al = (np.asarray(eye._alpha, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi
    spokes = np.flatnonzero((al >= a0) & (al <= a1))
    hole = np.zeros((eye.rings, eye.spokes), dtype=bool)
    hole[np.ix_(rings, spokes)] = True
    return hole


def asked_cells(eye) -> np.ndarray:
    """Пятно, названное ручками: `BS_RINGS=a:b` (полуинтервал колец) ⊕ `BS_SPOKES=i,j,…`; без ручек — диск."""
    rr, ss = os.environ.get("BS_RINGS"), os.environ.get("BS_SPOKES")
    if not rr or not ss:
        return disc_cells(eye)
    a, b = (int(x) for x in rr.split(":"))
    hole = np.zeros((eye.rings, eye.spokes), dtype=bool)
    hole[np.ix_(np.arange(a, b), np.array([int(x) for x in ss.split(",")]))] = True
    return hole


def outline(eye, hole, shape, fov_deg: float) -> np.ndarray:
    """Контур пятна в пикселях кадра: дуги по крайним кольцам, стороны по крайним спицам (пятно — один сектор)."""
    h, w = int(shape[0]), int(shape[1])
    f = _eye.focal_px(fov_deg, w)
    edge = np.asarray(eye._ang[1], dtype=float)
    rings, spokes = np.flatnonzero(hole.any(axis=1)), np.flatnonzero(hole.any(axis=0))
    step = 2.0 * np.pi / eye.spokes
    al = (np.asarray(eye._alpha, dtype=float)[spokes] + np.pi) % (2.0 * np.pi) - np.pi
    arc = np.linspace(al.min() - 0.5 * step, al.max() + 0.5 * step, 40)
    ring = np.concatenate([np.full(40, edge[rings.min()]), np.full(40, edge[rings.max() + 1])])
    ang = np.concatenate([arc, arc[::-1]])
    return np.stack([w * 0.5 + f * np.tan(ring * np.cos(ang)), h * 0.5 - f * np.tan(ring * np.sin(ang))],
                    axis=1).astype(np.int32)


def agree(a, b) -> float:
    """Комплексная корреляция мод: фаза и громкость разом."""
    num = abs(complex((a * np.conj(b)).sum()))
    den = float(np.sqrt((np.abs(a) ** 2).sum() * (np.abs(b) ** 2).sum()))
    return num / den if den > 1e-12 else float("nan")


def main() -> int:
    start, n = int(os.environ.get("START", 0)), int(os.environ.get("N_FRAMES", 400))
    rec = open_set(n=start + n)                               # `N_FRAMES` — сколько прожить ОТ `START`, не от начала
    if rec is None:
        print(f"  [SKIP] no recording media/{os.environ['RT_SET']}")
        return 1
    n = min(rec.n - start, n)
    snaps_at = [int(s) for s in os.environ.get("BS_SNAPS", "1,4,10,25,60,150,300").split(",") if s.strip()]
    truth_eye = _eye.Eye()
    hole = asked_cells(truth_eye)
    gather = _eye.Eye._gather_t
    torch, dev = _eye._torch()
    lit = torch.as_tensor(~hole, device=dev)

    class TractEye(_eye.Eye):
        """Глаз тракта с дырой в сетчатке: клетка пятна молчит и объявляет себя невидящей."""

        def _gather_t(self, octs, cx, cy, sigma, oct_i, base=0, only=None, keep=None):
            z, mean, inside = gather(self, octs, cx, cy, sigma, oct_i, base, only, keep)
            return z * lit[..., None], mean * lit, inside & ~hole

    _eye._DEFAULT = TractEye()                                # у тракта — глаз с пятном; `truth_eye` нетронут
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    law = rec.law
    fov = float(law["fov_deg"])
    print(f"{rec.name}: frames {start}…{start + n} · blind spot {int(hole.sum())} cells "
          f"(rings {np.flatnonzero(hole.any(axis=1)).tolist()} × spokes {np.flatnonzero(hole.any(axis=0)).tolist()})",
          flush=True)
    rows, snaps, hist = [], {}, []
    t0 = time.time()
    for k in range(n):
        i = start + k
        fk = rec.feed_kwargs(i)
        vs = rt._video_stream
        if vs is not None:
            rec.drive(vs.body, i)
        frame = rec.frame(i)
        rt.feed_video_frame(frame, frame_right=fk.get("frame_right"), depth_law=fk.get("law"), dt=rec.dt, parvo=True)
        ie = rt.vision.field()
        if ie.n < 2:
            continue
        pre = rt.vision.eye_frame(frame, fk.get("frame_right"), fk.get("frame_wide"))[2]
        wide = fk.get("frame_wide")
        truth = truth_eye.look(truth_eye.frames(frame, fk.get("frame_right"), fov_deg=fov, wide=wide,
                                                wide_fov=law["wide_fov"] if wide is not None else 150.0), gaze=ie._g0)
        V, Z = ie.V.cpu().numpy(), np.asarray(truth.z)
        spot = hole & np.asarray(truth.seen, dtype=bool)
        seen = np.asarray(pre.seen, dtype=bool)
        if not spot.any():
            continue
        wrong = hist[-WRONG_AGO] if len(hist) >= WRONG_AGO else None
        hist.append(Z[hole].copy())
        rows.append((agree(V[spot], Z[spot]), agree(V[seen], Z[seen]),
                     agree(V[hole], wrong) if wrong is not None else float("nan"),
                     float(np.abs(V[spot]).mean()) / max(float(np.abs(Z[spot]).mean()), 1e-12)))
        if k in snaps_at:
            snaps[k] = (np.ascontiguousarray(np.asarray(frame)[..., :3]), np.asarray(pre.z).copy(), V.copy(), Z.copy(),
                        ie._g0, rows[-1][0])
    if not rows:
        print("  [SKIP] the spot never met the camera")
        return 1
    r = np.array(rows)
    print(f"agreement field↔truth (complex correlation of modes), median over {len(r)} frames · {time.time() - t0:.0f} s:")
    print(f"   SEEN cells {np.nanmedian(r[:, 1]):.3f} · BLIND SPOT {np.nanmedian(r[:, 0]):.3f} "
          f"(p10 {np.nanpercentile(r[:, 0], 10):.3f} · p90 {np.nanpercentile(r[:, 0], 90):.3f}) · "
          f"spot against a WRONG frame {np.nanmedian(r[:, 2]):.3f}")
    print(f"   loudness of the field in the spot against the truth: median {np.nanmedian(r[:, 3]):.2f}")
    if snaps:
        print("saved", _filmstrip(rec, snaps, hole, fov, start))
    return 0


def _filmstrip(rec, snaps, hole, fov: float, start: int) -> str:
    """Лента мигов: камера · глаз тракта · поле · истина, вырезано вокруг пятна, одной шкалой серого на строку."""
    eye = _eye.Eye()
    shape = next(iter(snaps.values()))[0].shape[:2]
    poly = outline(eye, hole, shape, fov)
    x0, y0 = np.maximum(poly.min(axis=0) - 90, 0)
    x1, y1 = np.minimum(poly.max(axis=0) + 90, (shape[1], shape[0]))
    strips = []
    for k in sorted(snaps):
        frame, zt, V, Z, gaze, ag = snaps[k]
        ims = [synth(eye, m, shape, fov, gaze) for m in (zt, V, Z)]
        s = 3.0 * float(np.std(ims[2])) or 1.0
        pans = [frame.copy()] + [cv2.cvtColor(np.clip(128.0 + 127.0 * m / s, 0, 255).astype(np.uint8),
                                              cv2.COLOR_GRAY2RGB) for m in ims]
        crops = []
        for j, p in enumerate(pans):
            cv2.polylines(p, [poly], True, (255, 60, 60) if j else (255, 255, 0), 2, cv2.LINE_AA)
            c = p[y0:y1, x0:x1]
            crops.append(cv2.resize(c, (c.shape[1] * 2, c.shape[0] * 2), interpolation=cv2.INTER_LINEAR))
        row = np.concatenate(crops, axis=1)
        txt = f"frame {start + k}  t = {k * rec.dt:.2f} s  spot agreement {ag:.2f}"       # шрифт OpenCV без кириллицы
        cv2.rectangle(row, (0, 0), (12 + 10 * len(txt), 26), (0, 0, 0), -1)
        cv2.putText(row, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        strips.append(row)
    head = np.zeros((30, strips[0].shape[1], 3), np.uint8)
    cw = strips[0].shape[1] // 4
    for j, t in enumerate(("camera", "eye: the spot sees nothing", "field V: what it fills in", "truth: pristine eye")):
        cv2.putText(head, t, (j * cw + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    out_dir = os.path.join(_ROOT, "media", "blindspot")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{rec.name}_{start}.png")
    cv2.imwrite(path, cv2.cvtColor(np.concatenate([head] + strips, axis=0), cv2.COLOR_RGB2BGR))
    return path


if __name__ == "__main__":
    sys.exit(main())
