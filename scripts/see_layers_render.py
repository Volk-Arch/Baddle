"""see_layers_render — КАК ВИДИТ СУБСТРАТ: один кадр записи, разложенный по слоям тракта (картинка, не гейт).

Шесть панелей одного мига — всё, кроме последней, в геометрии самой камеры:
    1 camera          кадр острой камеры как снят
    2 cell mosaic     каждая клетка сетчатки закрашена средним цветом своего следа (кольцо между своими краями ×
                      сектор своей спицы): сколько мира достаётся одной клетке — половина колец лежит внутри 4.5°
    3 gabors, raw     сопряжённый синтез мод клеток ДО делительной нормировки (`field_render_probe.synth`): у клетки
                      восемь ориентаций на ОДНОМ, своём масштабе и снятое среднее — остаётся рябь краёв
    4 gabors, normed  то же после нормировки — это глаз и отдаёт (`Sight.z`): контраст выпал, пустая дорога звучит
                      так же громко, как фасад
    5 field V         синтез стоячего поля — что субстрат ДЕРЖИТ к этому мигу
    6 cortex          кадр в координатах самого поля: строка — логарифм эксцентриситета (фовея сверху), столбец — угол;
                      поле живёт здесь, в плоскость кадра его разворачивает только художник
Вторая картинка — та же мозаика у обоих классов клеток одной сетчатки (`SL_CELLS` — клетка в центре, град): сетчатка
выводится из фовеи (`vision.eye.FOVEA_HALF_DEG`) и клетки в центре — у мелких это пиксель камеры, у крупных
`LARGE_CELL_DEG`. Мелкими клетками шаг мира не шагает (короткая несущая заворачивает фазу тем же ходом мира за кадр) — это
путь формы, не поля.

Файлы: `media/see_layers/<set>_f<кадр>.png` ⊕ `…_retinas.png` (media вне git).

usage: RT_SET=carla_live20 [AT=100] [SL_CELLS=0.088,0.7] PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/see_layers_render.py
"""
import os
import sys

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

from house.determinism import pin  # noqa: E402

pin()
from house.device import torch_device  # noqa: E402
from vision.eye import FINE_CELL_DEG, LARGE_CELL_DEG, Eye, _decorrelate_t, _map_plan, _map_read  # noqa: E402
from vision.optics import PINHOLE, _channels, focal, frames  # noqa: E402
from field_render_probe import synth  # noqa: E402
from world.record import open_set  # noqa: E402


def _polar(shape, fov_deg: float):
    """Эксцентриситет и азимут направления каждого пикселя от оси камеры, рад — закон `Eye._grid` обратно."""
    h, w = int(shape[0]), int(shape[1])
    f = focal(PINHOLE, fov_deg, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    tx, ty = np.arctan((xx - w * 0.5) / f), np.arctan((h * 0.5 - yy) / f)
    return np.hypot(tx, ty), np.arctan2(ty, tx) % (2.0 * np.pi)


def cells_of(eye, shape, fov_deg: float):
    """Какой клетке принадлежит пиксель → (кольцо, спица) по кадру. Клетка сидит НА своей спице: след — ± полшага."""
    ecc, ang = _polar(shape, fov_deg)
    edge = np.asarray(eye._ang[1])
    ring = np.clip(np.searchsorted(edge, ecc, side="right") - 1, 0, eye.rings - 1)
    step = 2.0 * np.pi / eye.spokes
    return ring, np.floor((ang + 0.5 * step) / step).astype(int) % eye.spokes


def mosaic(frame, eye, fov_deg: float, dark: float = 0.55) -> np.ndarray:
    """Кадр, усреднённый по следам клеток, с тонкой сеткой их границ."""
    h, w = frame.shape[:2]
    ring, spoke = cells_of(eye, (h, w), fov_deg)
    cid = (ring * eye.spokes + spoke).ravel()
    n = np.bincount(cid, minlength=eye.rings * eye.spokes).astype(np.float64)
    out = np.zeros(frame.shape, dtype=np.float64)
    for c in range(3):
        s = np.bincount(cid, weights=frame[..., c].astype(np.float64).ravel(), minlength=n.size)
        out[..., c] = (s / np.maximum(n, 1.0))[cid].reshape(h, w)
    out[cell_borders(ring, spoke)] *= dark
    return out.astype(np.uint8)


def cell_borders(ring, spoke) -> np.ndarray:
    return ((np.diff(ring, axis=1, prepend=ring[:, :1]) != 0) | (np.diff(spoke, axis=1, prepend=spoke[:, :1]) != 0)
            | (np.diff(ring, axis=0, prepend=ring[:1]) != 0) | (np.diff(spoke, axis=0, prepend=spoke[:1]) != 0))


def cortex(frame, eye, fov_deg: float, rows: int = 176, cols: int = 400) -> np.ndarray:
    """Кадр на непрерывной лог-полярной сетке: строка — логарифм эксцентриситета, столбец — угол."""
    h, w = frame.shape[:2]
    f = focal(PINHOLE, fov_deg, w)
    k = np.log(1.0 + eye.ext / eye.thf)
    e = eye.thf * (np.exp((np.arange(rows) + 0.5) / rows * k) - 1.0)
    a = (np.arange(cols) + 0.5) / cols * 2.0 * np.pi
    tx, ty = e[:, None] * np.cos(a)[None, :], e[:, None] * np.sin(a)[None, :]
    ok = (np.abs(tx) < 0.5 * np.pi) & (np.abs(ty) < 0.5 * np.pi)
    mx = (w * 0.5 + f * np.tan(np.where(ok, tx, 0.0))).astype(np.float32)
    my = (h * 0.5 - f * np.tan(np.where(ok, ty, 0.0))).astype(np.float32)
    img = cv2.remap(frame, mx, my, cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 40, 40))
    img[~(ok & (mx >= 0) & (mx < w) & (my >= 0) & (my < h))] = (40, 40, 40)
    return img


def signed8(a, scale: "float | None" = None) -> np.ndarray:
    s = float(scale) if scale else (3.0 * float(np.std(a)) or 1.0)
    return np.clip(128.0 + 127.0 * np.asarray(a, dtype=np.float32) / s, 0, 255).astype(np.uint8)


def label(img, text: str) -> np.ndarray:                     # шрифт OpenCV без кириллицы
    img = img.copy()
    cv2.rectangle(img, (0, 0), (10 + 9 * len(text), 24), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> int:
    rec = open_set()
    if rec is None:
        print(f"  [SKIP] no recording media/{os.environ['RT_SET']}")
        return 1
    at = min(rec.n - 1, int(os.environ.get("AT", 100)))
    out_dir = os.path.join(_ROOT, "media", "see_layers")
    os.makedirs(out_dir, exist_ok=True)
    from house.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    fov = float(rec.law["fov_deg"])
    if float(rec.law["toe"]):
        raise SystemExit("see_layers_render рисует параллельную камеру; запись с разворотом глаз — нет")
    for i in range(at + 1):                                   # поле проживает запись до этого мига, как живьём
        fk = rec.feed_kwargs(i)
        vs = rt._video_stream
        if vs is not None:
            rec.drive(vs.body, i)
        rt.feed_video_frame(rec.frame(i), frame_right=fk.get("frame_right"), depth_law=fk.get("law"),
                            dt=rec.dt, parvo=True)
    frame = np.ascontiguousarray(np.asarray(rec.frame(at))[..., :3])
    ie = rt.vision.field()
    eye, gaze = ie.eye, ie._g0
    shape = _channels(frame, colour=False)[0].shape
    fr = frames(frame, None, fov_deg=fov)
    torch, dev = torch_device()
    # крупные клетки читают камеру так, как читает глаз, — отсчётами законом источника (`_map_plan`, `_map_read`)
    gd = eye._grid_t(fr.geo, torch.as_tensor(np.asarray(gaze, dtype=float), device=dev), 0)
    z_raw_t, _m, _c = _map_read(fr.grey, _map_plan(fr.geo, 0, gd[0], gd[1], eye._geom_t().sig, fr.grey)[0])
    z_raw_t, seen = z_raw_t * gd[2][..., None], gd[2]
    z_raw, z_norm, seen = z_raw_t.cpu().numpy(), _decorrelate_t(z_raw_t).cpu().numpy(), seen.cpu().numpy()
    print(f"{rec.name} f{at}: {eye.rings} x {eye.spokes} = {eye.rings * eye.spokes} cells, seen {int(seen.sum())} · "
          f"half of the rings lie inside {np.degrees(eye._ang[1][eye.rings // 2]):.1f} deg · "
          f"cell at 15 deg is {_width_at(eye, 15.0):.1f} deg wide", flush=True)

    def grey3(a):
        return cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)

    pans = [label(frame, "1 camera"),
            label(mosaic(frame, eye, fov), f"2 cell mosaic: {eye.rings * eye.spokes} cells"),
            label(grey3(signed8(synth(eye, z_raw, shape, fov, gaze))), "3 gabors, raw"),
            label(grey3(signed8(synth(eye, z_norm, shape, fov, gaze))), "4 gabors, normalised (eye)"),
            label(grey3(signed8(synth(eye, ie.V.cpu().numpy(), shape, fov, gaze))), "5 standing field V"),
            label(cv2.resize(cortex(frame, eye, fov), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST),
                  "6 cortex: rows = log eccentricity, cols = angle")]
    grid = np.concatenate([np.concatenate(pans[j:j + 2], axis=1) for j in (0, 2, 4)], axis=0)
    path = os.path.join(out_dir, f"{rec.name}_f{at:05d}.png")
    cv2.imwrite(path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print("saved", path)

    cells = [float(s) for s in os.environ.get("SL_CELLS", f"{FINE_CELL_DEG},{LARGE_CELL_DEG}").split(",") if s.strip()]
    if cells:
        strip = []
        for c in cells:
            e2 = Eye(c)
            strip.append(label(mosaic(frame, e2, fov, dark=0.8),
                               f"cell in the centre {c:.2f} deg: {e2.rings}x{e2.spokes} = {e2.rings * e2.spokes} cells, "
                               f"cell at 15 deg = {_width_at(e2, 15.0):.1f} deg"))
        path = os.path.join(out_dir, f"{rec.name}_f{at:05d}_retinas.png")
        cv2.imwrite(path, cv2.cvtColor(np.concatenate(strip, axis=0), cv2.COLOR_RGB2BGR))
        print("saved", path)
    return 0


def _width_at(eye, deg: float) -> float:
    """Угловая ширина кольца, держащего эксцентриситет `deg`, град."""
    edge = np.degrees(np.asarray(eye._ang[1]))
    r = int(np.clip(np.searchsorted(edge, deg, side="right") - 1, 0, eye.rings - 1))
    return float(edge[r + 1] - edge[r])


if __name__ == "__main__":
    sys.exit(main())
