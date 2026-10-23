"""render — картинки тракта на записи одним прибором (media вне git); подкоманда — что рисовать.
layers    миг по слоям: камера · мозаика клеток · габоры до и после нормировки · стоячее поле · кадр в координатах поля
          (лог-эксцентриситет × угол) ⊕ мозаика сетчаток с другой клеткой в центре (SL_CELLS); без бара.
field     поле обратно в картинку каждые FR_EVERY кадров: кадр · глаз (синтез `Sight.z`) · ждало (синтез предсказания P) ·
          необъяснённое (mu). Бары (пре-рег. 09-12): ⓐ глаз на своём синтезе — медиана комплексной корреляции мод ≥ 0.5;
          ⓑ медиана corr(ждало, глаз) ≥ 0.3 и на кадрах-событиях ниже, чем на прочих.
world     видео: кадр левого глаза ⊕ плотный слой поля в углах головы на ±75° линейно, вставка фовеи ±ZOOM°; печать без бара —
          доля кадров, где поле держит светлоту правее +45° головы.
album     два круга: клетки места, где тело было на круге 1, и где второй круг снова в них (узнал) ⊕ след взгляда круга 1;
          без бара.
blindspot сетчатке тракта вырезан диск зрительного нерва (15.5° к виску, 1.5° ниже; своё пятно — BS_RINGS · BS_SPOKES), истина —
          глаз без пятна; без бара: согласие поля с истиной в пятне, на видимых, против чужого кадра, громкость ⊕ лента.
env: RT_SET (carla_live2048) · N_FRAMES · OUT_DIR; layers AT SL_CELLS · field FR_EVERY · world W STILLS ZOOM ZPX ·
     blindspot START BS_RINGS BS_SPOKES BS_SNAPS
usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/render.py <layers|field|world|album|blindspot> [OUT_DIR]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checks import ROOT, Bar, pin, runtime, setup_path, table  # noqa: E402

setup_path()
os.environ.setdefault("RT_SET", "carla_live2048")
SUBS = ("layers", "field", "world", "album", "blindspot")
SUB = sys.argv[1] if len(sys.argv) > 1 else ""

pin()
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from house.device import torch_device  # noqa: E402
from house.laws import TORN  # noqa: E402
from vision.eye import ORIENTS, _SIGMA_MIN, _ring_kernels  # noqa: E402
from vision.optics import _octaves, focal  # noqa: E402
from world.record import open_set  # noqa: E402


def _n() -> "int | None":
    """`N_FRAMES` — сколько кадров записи прожить; нет — вся."""
    return int(os.environ["N_FRAMES"]) if os.environ.get("N_FRAMES") else None


def out_dir(default: str) -> str:
    d = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("OUT_DIR") or os.path.join(ROOT, "media", default)
    os.makedirs(d, exist_ok=True)
    return d


def lived(rec, rt, idx):
    """Кадры `idx` записи прожиты домом через дверь, как живьём (`replay`: тонкий такт, глаз, часы) → (i, fk, кадр)."""
    from world.sources import replay
    for i in idx:
        replay(rt, rec, i)
        yield i, rec.feed_kwargs(i), rec.frame(i)


def no_record(name: str) -> list:
    return [Bar("запись", f"нет media/{name}", "", False)]


# ── сопряжённый глаз: моды клеток → картинка (путь `Eye._gather` обратно: клетка рисуется на своей октаве своим ядром,
#    октавы складываются повтором, нормировка — покрытием огибающих) — на холсте углов головы, затем в кадр камеры
def sphere_of(shape, fov_deg: float):
    """Холст прибора — углы головы ровным шагом 1/f, охват ровной дырочной камеры этого кадра."""
    from types import SimpleNamespace
    h, w = int(shape[0]), int(shape[1])
    f = focal(fov_deg, w)
    hx, hy = float(np.arctan(0.5 * w / f)), float(np.arctan(0.5 * h / f))
    return SimpleNamespace(x0=-hx, y1=hy, step=1.0 / f, w=int(np.ceil(2.0 * hx * f)) + 1, h=int(np.ceil(2.0 * hy * f)) + 1)


def grid_on(eye, sp, gaze) -> tuple:
    """Клетки класса `eye` на холсте при взгляде `gaze`: центр в узлах холста, σ в узлах, октава."""
    from vision.eye import OCTAVES
    ecc = eye._ang[0]
    sig = eye._ang_sig()
    ax = float(gaze[0]) + ecc[:, None] * np.cos(eye._alpha)[None, :]
    ay = float(gaze[1]) + ecc[:, None] * np.sin(eye._alpha)[None, :]
    sigma = np.clip(sig / sp.step, _SIGMA_MIN, 0.5 * min(sp.h, sp.w))
    return ((ax - sp.x0) / sp.step, (sp.y1 - ay) / sp.step, sigma,
            np.clip(np.floor(np.log2(sigma / _SIGMA_MIN)), 0, OCTAVES - 1).astype(int))


def to_camera(img, sp, shape, fov_deg: float) -> np.ndarray:
    """Холст → кадр ровной дырочной камеры: направление точки кадра (atan x/f, atan y/f) — узел холста."""
    h, w = int(shape[0]), int(shape[1])
    f = focal(fov_deg, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    tx, ty = np.arctan((xx - 0.5 * w) / f), np.arctan((0.5 * h - yy) / f)
    mx, my = ((tx - sp.x0) / sp.step).astype(np.float32), ((sp.y1 - ty) / sp.step).astype(np.float32)
    return cv2.remap(np.asarray(img, dtype=np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def synth(eye, V, shape, fov_deg: float, gaze) -> np.ndarray:
    """Моды клеток → картинка кадра. `V` — (кольца, спицы, ORIENTS) комплексные."""
    sp = sphere_of(shape, fov_deg)
    cam = (int(shape[0]), int(shape[1]))
    h, w = sp.h, sp.w
    cx, cy, sigma, oct_i = grid_on(eye, sp, gaze)
    n_oct = len(_octaves(np.zeros((h, w), np.float32)))
    canv = [np.zeros((max(1, h >> o), max(1, w >> o)), np.float32) for o in range(n_oct)]
    wgt = [np.zeros_like(c) for c in canv]
    th = np.asarray(eye._theta, dtype=float)
    cth, sth = np.cos(th), np.sin(th)
    V = np.asarray(V)
    for r in range(V.shape[0]):
        o = min(max(0, int(oct_i[r])), n_oct - 1)
        sc = 2 ** o
        s_o = max(_SIGMA_MIN, float(sigma[r]) / sc)
        ker_t, rad, k = _ring_kernels([s_o])
        ker, k = (ker_t[0, :, :ORIENTS] + 1j * ker_t[0, :, ORIENTS:2 * ORIENTS]).T.cpu().numpy().astype(np.complex64), float(k[0])
        side = 2 * rad + 1
        kk = np.conj(ker.reshape(ORIENTS, side, side))
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
        env = np.exp(-(xx * xx + yy * yy) / (2.0 * s_o * s_o)).astype(np.float32)
        px, py = (cx[r] - 0.5 * (sc - 1)) / sc, (cy[r] - 0.5 * (sc - 1)) / sc    # узел октавы — на 2^o·j + (2^o − 1)/2
        ipx, ipy = np.round(px).astype(int), np.round(py).astype(int)
        H, W = canv[o].shape
        for s in range(V.shape[1]):
            v = V[r, s]
            if not (0 <= ipx[s] < W and 0 <= ipy[s] < H) or not np.any(v):
                continue
            dx, dy = float(px[s] - ipx[s]), float(py[s] - ipy[s])
            v = v * np.exp(-1j * k * (dx * cth + dy * sth))            # несущая обратно в целый отсчёт
            patch = np.real(np.tensordot(v, kk, axes=(0, 0))).astype(np.float32)
            y0, y1 = ipy[s] - rad, ipy[s] + rad + 1
            x0, x1 = ipx[s] - rad, ipx[s] + rad + 1
            cy0, cy1, cx0, cx1 = max(0, y0), min(H, y1), max(0, x0), min(W, x1)
            sl = (slice(cy0 - y0, side - (y1 - cy1)), slice(cx0 - x0, side - (x1 - cx1)))
            canv[o][cy0:cy1, cx0:cx1] += patch[sl]
            wgt[o][cy0:cy1, cx0:cx1] += env[sl]
    out = np.zeros((h, w), np.float32)
    for o in range(n_oct):
        top = float(wgt[o].max()) if wgt[o].size else 0.0
        cv = canv[o] / (wgt[o] + 0.25 * (top if top > 0 else 1.0))
        up = np.repeat(np.repeat(cv, 2 ** o, axis=0), 2 ** o, axis=1)
        if o:
            up = box(up, 2 ** (o - 1))                               # октава ложится гладко, а не квадратами
        out[:min(h, up.shape[0]), :min(w, up.shape[1])] += up[:h, :w]
    return to_camera(out, sp, cam, fov_deg)


def blobs(eye, val, shape, fov_deg: float, gaze) -> np.ndarray:
    """Скаляр на клетку → картинка кадра гауссовыми пятнами ширины σ клетки."""
    sp = sphere_of(shape, fov_deg)
    cam = (int(shape[0]), int(shape[1]))
    h, w = sp.h, sp.w
    cx, cy, sigma = grid_on(eye, sp, gaze)[:3]
    num = np.zeros((h, w), np.float32)
    den = np.zeros((h, w), np.float32)
    val = np.asarray(val, dtype=np.float32)
    for r in range(val.shape[0]):
        s_r = float(sigma[r])
        rad = int(min(2.5 * s_r, 0.25 * min(h, w)))
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
        env = np.exp(-(xx * xx + yy * yy) / (2.0 * s_r * s_r)).astype(np.float32)
        side = 2 * rad + 1
        for s in range(val.shape[1]):
            ix, iy = int(round(float(cx[r][s]))), int(round(float(cy[r][s])))
            if not (0 <= ix < w and 0 <= iy < h):
                continue
            y0, y1, x0, x1 = iy - rad, iy + rad + 1, ix - rad, ix + rad + 1
            cy0, cy1, cx0, cx1 = max(0, y0), min(h, y1), max(0, x0), min(w, x1)
            sl = (slice(cy0 - y0, side - (y1 - cy1)), slice(cx0 - x0, side - (x1 - cx1)))
            num[cy0:cy1, cx0:cx1] += env[sl] * float(val[r, s])
            den[cy0:cy1, cx0:cx1] += env[sl]
    return to_camera(num / np.maximum(den, 1e-6), sp, cam, fov_deg)


def box(a: np.ndarray, k: int) -> np.ndarray:
    """Коробочное размытие k×k через кумулятивные суммы."""
    p = np.pad(a, ((k, k), (k, k)), mode="edge").astype(np.float64)
    cs = np.cumsum(np.cumsum(p, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    h, w = a.shape
    n = 2 * k + 1
    out = (cs[n:n + h, n:n + w] - cs[0:h, n:n + w] - cs[n:n + h, 0:w] + cs[0:h, 0:w]) / float(n * n)
    return out.astype(np.float32)


def half(a: np.ndarray) -> np.ndarray:
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    q = a[:h, :w]
    return (q[0::2, 0::2] + q[0::2, 1::2] + q[1::2, 0::2] + q[1::2, 1::2]) * 0.25


def signed8(a, scale: "float | None" = None) -> np.ndarray:
    """Знаковое → серое вокруг 128, шкала — три σ (или своя)."""
    a = np.asarray(a, dtype=np.float32)
    s = float(scale) if scale else (3.0 * float(np.std(a)) or 1.0)
    return np.clip(128.0 + 127.0 * a / s, 0, 255).astype(np.uint8)


def unit8(a) -> np.ndarray:
    """Доля 0…1 → серое."""
    return np.clip(255.0 * np.asarray(a, dtype=np.float32), 0, 255).astype(np.uint8)


def label(img, text: str) -> np.ndarray:                     # шрифт OpenCV без кириллицы
    img = img.copy()
    cv2.rectangle(img, (0, 0), (10 + 9 * len(text), 24), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def agree(a, b) -> float:
    """Комплексная корреляция мод: фаза и громкость разом."""
    num = abs(complex((a * np.conj(b)).sum()))
    den = float(np.sqrt((np.abs(a) ** 2).sum() * (np.abs(b) ** 2).sum()))
    return num / den if den > 1e-12 else float("nan")


def look(eye, fr, gaze):
    """Взгляд класса `eye` на кадры `fr` (`Frames`) у `gaze` (рад) без сведения — тело взгляда мига (`Eye.look_spec`;
    мелкие клетки — парво) прямо, вне записи; наружу снимает `Eye.sight_of`."""
    from types import SimpleNamespace
    from vision.eye import parvo_eye, source_of
    torch, dev = torch_device()
    g = (float(gaze[0]), float(gaze[1]))
    out = eye.look_spec(fr, parvo_eye()).fn(torch.tensor((g[0], g[1], 0.0), dtype=torch.float64, device=dev))
    return eye.sight_of(SimpleNamespace(out=out, fr=fr, g=g, v=0.0, source=source_of(fr)))


def parallel(rec) -> None:
    if float(rec.law["toe"]):
        raise SystemExit(f"render {SUB} рисует параллельную камеру; запись с разворотом глаз — нет")


# ── layers
def width_at(eye, deg: float) -> float:
    """Угловая ширина кольца, вмещающего эксцентриситет `deg`, град."""
    from vision.eye import cell_of
    edge = np.degrees(np.asarray(eye._ang[1]))
    r = int(cell_of(eye, np.radians(deg), 0.0)[0])
    return float(edge[r + 1] - edge[r])


def cells_of(eye, shape, fov_deg: float):
    """Какой клетке принадлежит пиксель (`cell_of`) → (кольцо, спица); клетка сидит НА своей спице: след — ± полшага."""
    from vision.eye import cell_of
    h, w = int(shape[0]), int(shape[1])
    f = focal(fov_deg, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    tx, ty = np.arctan((xx - w * 0.5) / f), np.arctan((h * 0.5 - yy) / f)
    return cell_of(eye, tx, ty)[:2]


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
    border = ((np.diff(ring, axis=1, prepend=ring[:, :1]) != 0) | (np.diff(spoke, axis=1, prepend=spoke[:, :1]) != 0)
              | (np.diff(ring, axis=0, prepend=ring[:1]) != 0) | (np.diff(spoke, axis=0, prepend=spoke[:1]) != 0))
    out[border] *= dark
    return out.astype(np.uint8)


def cortex(frame, eye, fov_deg: float, rows: int = 176, cols: int = 400) -> np.ndarray:
    """Кадр на непрерывной лог-полярной сетке: строка — логарифм эксцентриситета, столбец — угол."""
    h, w = frame.shape[:2]
    f = focal(fov_deg, w)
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


def layers() -> list:
    from vision.eye import FINE_CELL_DEG, LARGE_CELL_DEG, Eye, _decorrelate_t, _map_plan, _map_read
    from vision.optics import frames
    rec = open_set(os.environ["RT_SET"], _n())
    if rec is None:
        return no_record(os.environ["RT_SET"])
    parallel(rec)
    at = min(rec.n - 1, int(os.environ.get("AT", 100)))
    od = out_dir("see_layers")
    rt = runtime()
    fov = float(rec.law["fov_deg"])
    for _ in lived(rec, rt, range(at + 1)):                  # поле проживает запись до этого мига, как живьём
        pass
    frame = np.ascontiguousarray(np.asarray(rec.frame(at))[..., :3])
    ie = rt.vision._inner
    eye, gaze = ie.eye, ie._g0
    shape = frame.shape[:2]
    fr = frames(frame, None, fov_deg=fov)
    torch, dev = torch_device()
    # крупные клетки читают камеру, как читает глаз, — отсчётами законом источника (`_map_plan`, `_map_read`)
    gd = eye._grid_t(fr.geo, torch.as_tensor(np.asarray(gaze, dtype=float), device=dev), 0)
    z_raw_t, _m, _c = _map_read(fr.grey, _map_plan(fr.geo, 0, gd[0], gd[1], eye._map_sig(fr.geo), fr.grey)[0])
    z_raw_t, seen = z_raw_t * gd[2][..., None], gd[2]
    z_raw, z_norm, seen = z_raw_t.cpu().numpy(), _decorrelate_t(z_raw_t).cpu().numpy(), seen.cpu().numpy()

    def grey3(a):
        return cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    pans = [label(frame, "1 camera"),
            label(mosaic(frame, eye, fov), f"2 cell mosaic: {eye.rings * eye.spokes} cells"),
            label(grey3(signed8(synth(eye, z_raw, shape, fov, gaze))), "3 gabors, raw"),
            label(grey3(signed8(synth(eye, z_norm, shape, fov, gaze))), "4 gabors, normalised (eye)"),
            label(grey3(signed8(synth(eye, ie.V.cpu().numpy(), shape, fov, gaze))), "5 standing field V"),
            label(cv2.resize(cortex(frame, eye, fov), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST),
                  "6 cortex: rows = log eccentricity, cols = angle")]
    path = os.path.join(od, f"{rec.name}_f{at:05d}.png")
    cv2.imwrite(path, cv2.cvtColor(np.concatenate([np.concatenate(pans[j:j + 2], axis=1) for j in (0, 2, 4)], axis=0),
                                   cv2.COLOR_RGB2BGR))
    bars = [Bar(f"{rec.name} f{at}: клетки", f"{eye.rings} × {eye.spokes} = {eye.rings * eye.spokes}, видно {int(seen.sum())} · "
                f"половина колец внутри {np.degrees(eye._ang[1][eye.rings // 2]):.1f}° · клетка на 15° шириной "
                f"{width_at(eye, 15.0):.1f}°", "", None),
            Bar("слои", path, "", None)]
    cells = [float(s) for s in os.environ.get("SL_CELLS", f"{FINE_CELL_DEG},{LARGE_CELL_DEG}").split(",") if s.strip()]
    if cells:
        strip = []
        for c in cells:
            e2 = Eye(c)
            strip.append(label(mosaic(frame, e2, fov, dark=0.8),
                               f"cell in the centre {c:.2f} deg: {e2.rings}x{e2.spokes} = {e2.rings * e2.spokes} cells, "
                               f"cell at 15 deg = {width_at(e2, 15.0):.1f} deg"))
        path = os.path.join(od, f"{rec.name}_f{at:05d}_retinas.png")
        cv2.imwrite(path, cv2.cvtColor(np.concatenate(strip, axis=0), cv2.COLOR_RGB2BGR))
        bars.append(Bar("сетчатки", path, "", None))
    return bars


# ── field
def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64) - float(a.mean())
    b = b.ravel().astype(np.float64) - float(b.mean())
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-12 else 0.0


def field() -> list:
    from PIL import Image, ImageDraw
    from vision.optics import frames
    rec = open_set(os.environ["RT_SET"], _n())
    if rec is None:
        return no_record(os.environ["RT_SET"])
    parallel(rec)
    n = min(rec.n, int(os.environ.get("N_FRAMES", 600)))
    every = max(1, int(os.environ.get("FR_EVERY", 25)))
    od = out_dir(os.path.join("field_render", rec.name))
    rt = runtime()
    fov = float(rec.law["fov_deg"])
    print(f"{rec.name}: {n} of {rec.n} frames · every {every} → {od}", flush=True)
    t0 = time.time()
    rows: list = []
    seen = {"torn": False, "saccade": True}                   # разрыв мира и саккада мига — из снимка мига (`Vision.see`)
    _see = rt.vision.see

    def see(*a, **kw):
        m = _see(*a, **kw)
        seen["torn"], seen["saccade"] = m["surprise"] >= TORN, bool(m["saccade"])
        return m
    rt.vision.see = see
    for i, _fk, frame in lived(rec, rt, range(n)):
        if i % every:
            continue
        ie = rt.vision._inner
        sight = rt.vision._sight                              # взгляд, которым поле шагнуло в этот миг
        if sight is None or ie.unexplained is None or i < 1:            # поле шагнуло хоть дважды
            continue
        eye = ie.eye
        g = np.asarray(frame)[..., :3].astype(np.float32).mean(axis=-1)      # светлота — среднее R, G, B, как у глаза
        shape = g.shape
        gaze = ie._g0
        z = np.asarray(sight.z)
        P = ie._P0.cpu().numpy()                                # что поле ждало на этом шаге — его предсказание
        eye_img = synth(eye, z, shape, fov, gaze)
        exp_img = synth(eye, P, shape, fov, gaze)
        mu_img = blobs(eye, ie.unexplained, shape, fov, gaze)
        # ⓐ глаз смотрит на свой синтез (серое — тремя плоскостями): комплексная корреляция мод там, где видели оба
        again = look(eye, frames(np.repeat(eye_img[..., None], 3, axis=2), None, fov_deg=fov), gaze)
        both = np.asarray(sight.seen, dtype=bool) & np.asarray(again.seen, dtype=bool)
        z2 = np.asarray(again.z)
        num = abs(complex((z2[both] * np.conj(z[both])).sum()))
        den = float(np.sqrt((np.abs(z[both]) ** 2).sum() * (np.abs(z2[both]) ** 2).sum()))
        c_ren = num / den if den > 1e-12 else 0.0
        c_fld = corr(half(exp_img), half(eye_img))
        # объяснено (как ④): 1 − необъяснённое × телесный угол видимых клеток; шаг саккады не судил
        a = ie._area[:, None] * np.asarray(sight.seen, dtype=bool)
        tot = float(a.sum())
        expl = (float("nan") if seen["saccade"] else
                1.0 - float((np.asarray(ie.unexplained, dtype=float) * a).sum()) / tot if tot > 0.0 else 0.0)
        rows.append((i, c_ren, c_fld, expl, bool(seen["torn"])))
        print(f"  f{i:05d}  ren {c_ren:.3f}  ждало~глаз {c_fld:+.3f}  explained {expl:.3f}"
              f"{'  TORN' if seen['torn'] else ''}  · {time.time() - t0:.0f} s", flush=True)
        # полоса из четырёх панелей вдвое меньше кадра; перед уменьшением — сглаживание (λ фовеи 4 px)
        pans = [unit8(half(g) / 255.0), signed8(half(box(eye_img, 1))), signed8(half(box(exp_img, 1))), unit8(half(mu_img))]
        strip = Image.fromarray(np.concatenate(pans, axis=1))
        d = ImageDraw.Draw(strip)
        ph, pw = pans[0].shape
        f_px = focal(fov, shape[1]) * 0.5                    # фокус источника на половинной панели
        ox, oy = 2 * pw + pw * 0.5, ph * 0.5                    # панель ЖДАЛО: ось головы ⊕ торможение возврата
        d.line([(ox - 6, oy), (ox + 6, oy)], fill=255)
        d.line([(ox, oy - 6), (ox, oy + 6)], fill=255)
        if rt.gaze.ior is not None:                           # торможение возврата — слой мелких клеток, рад головы
            from vision.eye import cell_dirs, parvo_eye
            pe = parvo_eye()
            ix, iy = cell_dirs(np.asarray(pe.ecc_of(), dtype=float), pe.alpha, rt.gaze._ior_at)
            for x_, y_, v in zip(ix.ravel(), iy.ravel(), rt.gaze.ior.ravel()):
                if v > 0.0:
                    d.point((ox + f_px * np.tan(float(x_) - float(gaze[0])), oy - f_px * np.tan(float(y_) - float(gaze[1]))),
                            fill=int(round(255 * float(v))))
        for j, name in enumerate(("frame", "eye", "expected", "unexplained")):   # шрифт PIL без кириллицы
            d.text((j * pw + 4, 2), name, fill=255)
        strip.save(os.path.join(od, f"f{i:05d}.png"))
    if not rows:
        return [Bar("нарисовано", "ничего", "", False)]
    ren = np.array([r[1] for r in rows])
    fld = np.array([r[2] for r in rows])
    ev = np.array([r[4] for r in rows])
    med_ren, med_fld = float(np.median(ren)), float(np.median(fld))
    ev_fld = float(np.median(fld[ev])) if ev.any() else float("nan")
    rest_fld = float(np.median(fld[~ev])) if (~ev).any() else float("nan")
    return [Bar("ⓐ рисовальщик честен: медиана corr(z, глаз на синтезе)", f"{med_ren:.3f}", "≥ 0.5", med_ren >= 0.5),
            Bar("ⓑ поле держит мир: медиана corr(ждало, глаз); события против прочих",
                f"{med_fld:.3f}; события {ev_fld:.3f} против {rest_fld:.3f}", "≥ 0.3 и события ниже прочих",
                med_fld >= 0.3 and (not ev.any() or ev_fld < rest_fld)),
            Bar("кадров нарисовано", f"{len(rows)} → {od}", "", None)]


# ── world
def field_colour(fld, tx, ty, g, eye):
    """Лучи головы (tx, ty; рад) → цвет плотного слоя поля, каким он держит их (клетки сетчатки `eye` от взгляда `g`,
    `cell_of`)."""
    from vision.eye import cell_of
    ring, spoke, inside = cell_of(eye, tx - float(g[0]), ty - float(g[1]))
    L = fld.lum.detach().cpu().numpy().astype(np.float64)[ring, spoke]
    C = fld.col.detach().cpu().numpy()[ring, spoke]
    a, b = C.real.astype(np.float64), C.imag.astype(np.float64)
    S = 2.0 * L + 2.0 * b / 3.0
    rgb = np.stack([(S + a) / 2.0, (S - a) / 2.0, L - 2.0 * b / 3.0], axis=-1)
    return np.clip(np.where(inside[..., None], rgb, 0.0), 0, 255).astype(np.uint8)


def camera_at(cam, tx, ty, fov, left):
    """Лучи головы → точки кадра левого глаза его законом (`gaze_frac`); вне кадра — чёрное."""
    from vision.optics import gaze_frac
    h, w = cam.shape[:2]
    u, v = gaze_frac((tx, ty), (h, w), fov, left)
    u, v = u * w, v * h
    ok = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    out = cam[np.clip(v, 0, h - 1).astype(int), np.clip(u, 0, w - 1).astype(int)]
    return np.where(ok[..., None], out, 0).astype(np.uint8)


def world() -> list:
    from vision.eye import FIELD_HALF_DEG, cell_dirs, parvo_eye
    from vision.optics import eye_cams, gaze_frac, optics_of
    rec = open_set(os.environ["RT_SET"], _n())
    if rec is None:
        return no_record(os.environ["RT_SET"])
    stem = os.path.join(out_dir("field_world"), rec.name)
    W = int(os.environ.get("W", "960"))
    stills = {int(x) for x in os.environ.get("STILLS", "200,400,600").split(",")}
    zoom = float(os.environ.get("ZOOM", "6"))                     # полуширина вставки фовеи, град
    zpx = int(os.environ.get("ZPX", "200"))                       # её сторона, точек
    rt = runtime()
    pe = parvo_eye()
    ex, _ey = cell_dirs(pe._ang[0], pe._alpha)                  # клетки поля от взгляда, рад
    crescent, writer, saved = [], None, []
    for i, fk, frame in lived(rec, rt, range(rec.n)):
        law = fk["law"]
        fld = rt.vision._inner
        if fld.lum is None or rt.gaze.eye is None:
            continue
        planes = law["planes"] if "planes" in law else "RGB"
        cam = np.asarray(frame)[..., :3]
        cam = cam[..., ::-1] if planes.upper().startswith("BGR") else cam
        h0, w0 = cam.shape[:2]
        H = int(round(W * h0 / w0))
        fov = float(law["fov_deg"])
        f = focal(fov, W)
        opt = optics_of(law)
        left = eye_cams(opt["toe_deg"])[0]                       # камера левого глаза — законом источника
        dpx = W / (2.0 * FIELD_HALF_DEG)                          # поле — в углах головы, линейно: точек на градус
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        tx, ty = np.radians((xx - W * 0.5) / dpx), np.radians((H * 0.5 - yy) / dpx)
        g = rt.gaze.eye
        crescent.append(bool((fld.lum.detach().cpu().numpy()[float(g[0]) + ex > np.radians(45.0)] > 0.0).any()))
        rgb = field_colour(fld, tx, ty, g, pe)
        # вставка фовеи: ±zoom° вокруг взгляда — кадр левого глаза и поле рядом, одним масштабом
        zy, zx = np.mgrid[0:zpx, 0:zpx].astype(np.float64)
        ztx = float(g[0]) + np.radians((zx - zpx * 0.5) * 2.0 * zoom / zpx)
        zty = float(g[1]) + np.radians((zpx * 0.5 - zy) * 2.0 * zoom / zpx)
        zc = camera_at(cam, ztx, zty, fov, left)
        zf = field_colour(fld, ztx, zty, g, pe)
        r2 = int(round(2.5 * zpx / (2.0 * zoom)))
        for z_ in (zc, zf):
            cv2.circle(z_, (zpx // 2, zpx // 2), r2, (0, 220, 0), 1, cv2.LINE_AA)
        rgb[0:zpx, 0:zpx] = zc
        rgb[0:zpx, zpx + 4:2 * zpx + 4] = zf
        camr = cv2.resize(cam, (W, H), interpolation=cv2.INTER_AREA)
        u, v = gaze_frac(g, (H, W), fov, left)                  # взгляд на кадре левого глаза — его законом
        bgr = cv2.cvtColor(np.concatenate([camr, rgb], axis=1), cv2.COLOR_RGB2BGR)
        cv2.circle(bgr, (int(round(u * W)), int(round(v * H))), max(3, int(f * np.tan(np.radians(2.5)))), (0, 220, 0), 1,
                   cv2.LINE_AA)
        cv2.circle(bgr, (W + int(round(W * 0.5 + np.degrees(float(g[0])) * dpx)), int(round(H * 0.5 - np.degrees(float(g[1])) * dpx))),
                   max(3, int(round(2.5 * dpx))), (0, 220, 0), 1, cv2.LINE_AA)
        cv2.putText(bgr, "left eye", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bgr, f"camera | field, +-{zoom:.0f} deg at the gaze", (W + 4, zpx + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bgr, f"standing field, head angles +-{FIELD_HALF_DEG:.0f} deg linear, frame {i}", (W + 2 * zpx + 16, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(stem + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / float(np.median(np.diff(rec.t[:rec.n]))), (2 * W, H))
        writer.write(bgr)
        if i in stills:
            saved.append(f"{stem}_f{i:04d}.png")
            cv2.imwrite(saved[-1], bgr)
        if i % 100 == 0:
            print(f"  frame {i}/{rec.n}", flush=True)
    if writer is not None:
        writer.release()
    return [Bar("видео", stem + ".mp4" + (f" ⊕ {len(saved)} кадров" if saved else ""), "", None if writer is not None else False),
            Bar("доля кадров, где поле держит светлоту правее +45° головы",
                f"{np.mean(crescent) if crescent else float('nan'):.2f} из {len(crescent)}", "", None)]


# ── album
def album() -> list:
    from PIL import Image, ImageDraw
    from world.record import POSE_COLS
    from world.sources import fovea_on_frame
    od = out_dir("album")
    rec = open_set(os.environ["RT_SET"], _n())
    if rec is None:
        return no_record(os.environ["RT_SET"])
    laps = rec.poses[:, POSE_COLS.index("lap")].astype(int)
    end2 = int(np.flatnonzero(laps >= 2)[0]) if (laps >= 2).any() else min(rec.n, 2 * (rec.n // 3))
    times = rec.t[:rec.n]
    rt = runtime()
    fov, place = [], []
    for i, _fk, frame in lived(rec, rt, range(end2)):
        f = fovea_on_frame(rt, frame.shape)
        fov.append((f["cx"], f["cy"], f["r"]) if f else (np.nan, np.nan, np.nan))
        here = rt.place.where()                                 # клетка места, где тело (сборка среды) | None
        place.append(here)
        if i % 400 == 0:
            print(f"  кадр {i}/{end2} · клетка {here}", flush=True)
    fov = np.asarray(fov, dtype=float)
    # первый кадр каждой клетки, где тело было на круге 1, и первый кадр на круге 2, где тело снова в ней — узнал
    first_dig, first_rec = {}, {}
    for i in range(end2):
        w = place[i]
        if w is None:
            continue
        if laps[i] == 0 and w not in first_dig:
            first_dig[w] = i
        if laps[i] >= 1 and w in first_dig and w not in first_rec:
            first_rec[w] = i
    H, W = rec.frame(0).shape[:2]
    th = 240
    tw = int(W * th / H)
    rows = sorted(first_dig, key=lambda w: first_dig[w])         # клетки — в порядке, в каком тело в них побывало
    rows = rows[::max(1, -(-len(rows) // 40))]                  # клеток сотни: в альбом и album.txt — не больше 40, равным шагом
    canvas = Image.new("RGB", (2 * tw + 30, len(rows) * (th + 24) + 10), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    def tile(i, y, x, title):
        im = Image.fromarray(np.ascontiguousarray(rec.frame(i)[..., :3])).resize((tw, th))
        d = ImageDraw.Draw(im)
        cx, cy, r = fov[i]
        if np.isfinite(cx):
            R = max(6, int(r * min(tw, th)))
            d.ellipse([cx * tw - R, cy * th - R, cx * tw + R, cy * th + R], outline=(255, 220, 40), width=3)
        canvas.paste(im, (x, y))
        draw.text((x + 4, y + th + 4), title, fill=(230, 230, 230))

    lines = []
    for k, w in enumerate(rows):
        y = 10 + k * (th + 24)
        i0 = first_dig[w]
        tile(i0, y, 10, f"клетка {w}: тело в ней на круге 1, кадр {i0}, t {times[i0]:.1f} с")
        if w in first_rec:
            i1 = first_rec[w]
            tile(i1, y, tw + 20, f"узнана на круге 2, кадр {i1}, t {times[i1]:.1f} с")
            lines.append(f"{w}: lap 1 {i0} → recognised {i1} (+{times[i1] - times[i0]:.0f} s)")
        else:
            draw.text((tw + 24, y + th // 2), "на втором круге не узнана", fill=(220, 90, 90))
            lines.append(f"{w}: lap 1 {i0} → not recognised on lap 2")
    canvas.save(os.path.join(od, "album_places.png"))
    # след взгляда: все фовеи круга 1 на одном кадре ⊕ доля по кольцам
    base = Image.fromarray(np.ascontiguousarray(rec.frame(end2 // 3)[..., :3])).convert("RGB")
    d = ImageDraw.Draw(base)
    m = laps[:end2] == 0
    for cx, cy, r in fov[m]:
        if np.isfinite(cx):
            d.ellipse([cx * W - 3, cy * H - 3, cx * W + 3, cy * H + 3], fill=(255, 220, 40))
    base.save(os.path.join(od, "album_gaze.png"))
    ecc = np.hypot((fov[m, 0] - 0.5) * W, (fov[m, 1] - 0.5) * H) / (0.5 * H)
    ecc = ecc[np.isfinite(ecc)]
    bands = [(0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 9.0)]
    shares = [float(((ecc >= a) & (ecc < b)).mean()) for a, b in bands]
    txt = [f"{rec.name}: кадров {end2} · клеток {len(rows)} · узнано на круге 2: {len(first_rec)} из {len(rows)}",
           "взгляд на круге 1 по эксцентриситету (доли полукадра): " + " · ".join(f"{a}…{b}: {s:.0%}" for (a, b), s in zip(bands, shares)),
           *lines]
    with open(os.path.join(od, "album.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt) + "\n")
    return ([Bar(f"{rec.name}: кадров {end2}", f"клеток {len(rows)} · узнано на круге 2: {len(first_rec)} из {len(rows)}", "", None),
             Bar("взгляд на круге 1 по эксцентриситету (доли полукадра)",
                 " · ".join(f"{a}…{b}: {s:.0%}" for (a, b), s in zip(bands, shares)), "", None)]
            + [Bar(ln.split(":")[0], ln.split(": ", 1)[1], "", None) for ln in lines]
            + [Bar("альбом", f"{od}/album_places.png · album_gaze.png · album.txt", "", None)])


# ── blindspot
#: диск зрительного нерва правого глаза в поле зрения, град: центр (к виску — вправо, ниже горизонта) и полуоси
DISC_AT, DISC_HALF = (15.5, -1.5), (2.75, 3.75)
WRONG_AGO = 40                       # «чужой кадр» — истина этих же клеток столько кадров назад


def spot_cells(eye) -> np.ndarray:
    """Клетки пятна: `BS_RINGS=a:b` ⊕ `BS_SPOKES=i,j,…`; без них — диск: кольца, чей охват пересекает его по эксцентриситету,
    × спицы, чей азимут лежит в его угловом размахе."""
    hole = np.zeros((eye.rings, eye.spokes), dtype=bool)
    rr, ss = os.environ.get("BS_RINGS"), os.environ.get("BS_SPOKES")
    if rr and ss:
        a, b = (int(x) for x in rr.split(":"))
        hole[np.ix_(np.arange(a, b), np.array([int(x) for x in ss.split(",")]))] = True
        return hole
    edge = np.degrees(np.asarray(eye._ang[1], dtype=float))
    lo, hi = DISC_AT[0] - DISC_HALF[0], DISC_AT[0] + DISC_HALF[0]
    rings = np.flatnonzero((edge[1:] > lo) & (edge[:-1] < hi))
    a0 = np.arctan2(DISC_AT[1] - DISC_HALF[1], DISC_AT[0])
    a1 = np.arctan2(DISC_AT[1] + DISC_HALF[1], DISC_AT[0])
    al = (np.asarray(eye._alpha, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi
    hole[np.ix_(rings, np.flatnonzero((al >= a0) & (al <= a1)))] = True
    return hole


def outline(eye, hole, shape, fov_deg: float) -> np.ndarray:
    """Контур пятна в пикселях кадра: дуги по крайним кольцам, стороны по крайним спицам."""
    h, w = int(shape[0]), int(shape[1])
    f = focal(fov_deg, w)
    edge = np.asarray(eye._ang[1], dtype=float)
    rings, spokes = np.flatnonzero(hole.any(axis=1)), np.flatnonzero(hole.any(axis=0))
    step = 2.0 * np.pi / eye.spokes
    al = (np.asarray(eye._alpha, dtype=float)[spokes] + np.pi) % (2.0 * np.pi) - np.pi
    arc = np.linspace(al.min() - 0.5 * step, al.max() + 0.5 * step, 40)
    ring = np.concatenate([np.full(40, edge[rings.min()]), np.full(40, edge[rings.max() + 1])])
    ang = np.concatenate([arc, arc[::-1]])
    return np.stack([w * 0.5 + f * np.tan(ring * np.cos(ang)), h * 0.5 - f * np.tan(ring * np.sin(ang))],
                    axis=1).astype(np.int32)


def blindspot() -> list:
    import vision.eye as _eye
    from vision.optics import frames
    start, n = int(os.environ.get("START", 0)), int(os.environ.get("N_FRAMES", 400))
    rec = open_set(os.environ["RT_SET"], start + n)          # `N_FRAMES` — сколько прожить ОТ `START`
    if rec is None:
        return no_record(os.environ["RT_SET"])
    n = min(rec.n - start, n)
    snaps_at = [int(s) for s in os.environ.get("BS_SNAPS", "1,4,10,25,60,150,300").split(",") if s.strip()]
    truth_eye = _eye.Eye()
    hole = spot_cells(truth_eye)
    grid_t = _eye.Eye._grid_t
    torch, dev = torch_device()
    lit = torch.as_tensor(~hole, device=dev)

    class TractEye(_eye.Eye):
        """Глаз тракта с дырой в сетчатке: клетка пятна объявляет себя невидящей обоим глазам — и молчит (`_read_look`
        множит прочтение на «видит ли»)."""

        def _grid_t(self, geo, gaze, k=0):
            ax, ay, seen = grid_t(self, geo, gaze, k)
            return ax, ay, seen & lit

    _eye._DEFAULT = TractEye()                                # у тракта — глаз с пятном; `truth_eye` нетронут
    rt = runtime()
    law = rec.law
    fov = float(law["fov_deg"])
    print(f"{rec.name}: frames {start}…{start + n} · blind spot {int(hole.sum())} cells "
          f"(rings {np.flatnonzero(hole.any(axis=1)).tolist()} × spokes {np.flatnonzero(hole.any(axis=0)).tolist()})",
          flush=True)
    rows, snaps, hist = [], {}, []
    t0 = time.time()
    for i, fk, frame in lived(rec, rt, range(start, start + n)):
        k = i - start
        ie = rt.vision._inner
        if k < 1:                                           # поле шагнуло хоть дважды
            continue
        pre = rt.vision._sight                              # взгляд мига, которым поле шагнуло
        truth = look(truth_eye, frames(frame, fk["frame_right"], fov_deg=fov, toe_deg=law["toe"]), ie._g0)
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
        return [Bar("пятно", "ни разу не легло в кадр", "", False)]
    r = np.array(rows)
    bars = [Bar(f"согласие поля с истиной, медиана по {len(r)} кадрам ({time.time() - t0:.0f} с): видимые клетки",
                f"{np.nanmedian(r[:, 1]):.3f}", "", None),
            Bar("пятно (p10 · p90)", f"{np.nanmedian(r[:, 0]):.3f} ({np.nanpercentile(r[:, 0], 10):.3f} · "
                f"{np.nanpercentile(r[:, 0], 90):.3f})", "", None),
            Bar("пятно против чужого кадра", f"{np.nanmedian(r[:, 2]):.3f}", "", None),
            Bar("громкость поля в пятне против истины, медиана", f"{np.nanmedian(r[:, 3]):.2f}", "", None)]
    if snaps:
        bars.append(Bar("лента", filmstrip(rec, snaps, hole, fov, start), "", None))
    return bars


def filmstrip(rec, snaps, hole, fov: float, start: int) -> str:
    """Лента мигов: камера · глаз тракта · поле · истина, вырезано вокруг пятна, одной шкалой серого на строку."""
    import vision.eye as _eye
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
        pans = [frame.copy()] + [cv2.cvtColor(signed8(m, s), cv2.COLOR_GRAY2RGB) for m in ims]
        crops = []
        for j, p in enumerate(pans):
            cv2.polylines(p, [poly], True, (255, 60, 60) if j else (255, 255, 0), 2, cv2.LINE_AA)
            c = p[y0:y1, x0:x1]
            crops.append(cv2.resize(c, (c.shape[1] * 2, c.shape[0] * 2), interpolation=cv2.INTER_LINEAR))
        row = np.concatenate(crops, axis=1)
        txt = f"frame {start + k}  t = {rec.t[start + k] - rec.t[start]:.2f} s  spot agreement {ag:.2f}"       # шрифт OpenCV без кириллицы
        cv2.rectangle(row, (0, 0), (12 + 10 * len(txt), 26), (0, 0, 0), -1)
        cv2.putText(row, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        strips.append(row)
    head = np.zeros((30, strips[0].shape[1], 3), np.uint8)
    cw = strips[0].shape[1] // 4
    for j, t in enumerate(("camera", "eye: the spot sees nothing", "field V: what it fills in", "truth: pristine eye")):
        cv2.putText(head, t, (j * cw + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    path = os.path.join(out_dir("blindspot"), f"{rec.name}_{start}.png")
    cv2.imwrite(path, cv2.cvtColor(np.concatenate([head] + strips, axis=0), cv2.COLOR_RGB2BGR))
    return path


def main() -> int:
    if SUB not in SUBS:
        print(__doc__)
        return 2
    t0 = time.time()
    bars = globals()[SUB]()
    return table(f"render {SUB} · {os.environ['RT_SET']} · {time.time() - t0:.0f} с", bars)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
