"""field_render_probe — ЧТО ВИДИТ ПРОЕКТ: стоячее поле `InnerEye.V` нарисовано обратно в картинку.

Поле держит 22 кольца × 25 спиц × 8 ориентаций комплексных мод (Игорь 09-12: «реконструкция того, что видит проект
на основе inner_eye»). Мода клетки есть отклик её габора (`Eye._gather`: `resp = patch @ ker.T`), и обратный ход — тот
же оператор, сопряжённый: `patch ≈ Re Σ_o conj(ker_o) · v_o`, положенный в центр клетки на её же октаве; поправка
несущей на дробный центр берётся с обратным знаком. Никакого второго кода: центры, σ и октавы клеток спрашиваются у
`Eye._grid_t`, ядра — у `_ring_kernels`, как при взгляде.

Четыре панели на кадр, слева направо:
    КАДР      серый кадр острой камеры (что дала запись)
    ГЛАЗ      синтез `Sight.z` прямого взгляда этого шага — что глаз ИЗМЕРИЛ (после делительной нормировки: контраст
              выпал, остался узор; фовея резкая, периферия грубая — это и есть сетчатка: 22 кольца на 75°)
    ЖДАЛО     синтез ПРЕДСКАЗАНИЯ `P = transport(V_prev, rot, delta)` — что поле ждало увидеть ДО этого взгляда
              (само `V` после шага равно взгляду по построению там, где глаз видел: `A = P + mu·E`)
    НЕОБЪЯСН. `mu` шага по клеткам: где перенос не объяснил мир (1 — предсказание бесполезно)
    ⊕ на ЖДАЛО — крест оси головы и кружки меток осмотра (`acts`, торможение возврата).

Файлы: `media/field_render/<set>/f%05d.png` (media вне git). Смотреть глазами; числа ниже — сторожа, не вердикт.

⚠ ПРЕ-РЕГИСТРАЦИЯ (09-12, вторая редакция — первая судила не то, см. ниже):
  ⓐ рисовальщик честен: ГЛАЗ СМОТРИТ НА СВОЙ СИНТЕЗ — `eye.look(synth(z))` отдаёт `z'`, и комплексная корреляция
     `|Σ z'·z̄| / (|z|·|z'|)` по клеткам, которые видели оба, — медиана ≥ 0.5. Синтез есть сопряжённый оператор;
     повторный анализ его и проверяет, а не чужая мера;
  ⓑ поле держит мир: corr(ЖДАЛО, ГЛАЗ) — медиана ≥ 0.3, и на кадрах-событиях (`_world_event`) ниже, чем на прочих.
     Предсказание, не похожее на взгляд, мир не держит.
  ⊗ Первая редакция: ⓐ сравнивала |синтез| с |∇кадра| — 0.11 при явном сходстве глазом (нормировка стирает контраст,
     октавы — фактуру: прибор врал); ⓑ сравнивала поле ПОСЛЕ шага с глазом — 0.988 на всех кадрах и на событиях
     тоже, потому что `V ← P + mu·E` там, где глаз видел, есть сам взгляд. Оба числа были о приборе, не о поле.

usage: RT_SET=carla_live20 [N_FRAMES=600] [FR_EVERY=25] PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_render_probe.py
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

import numpy as np  # noqa: E402

from house.determinism import pin  # noqa: E402

pin()
import cv2  # noqa: E402

from house.device import torch_device  # noqa: E402
from vision.eye import ORIENTS, _SIGMA_MIN, _ring_kernels  # noqa: E402
from vision.optics import PINHOLE, _channels, _octaves, focal  # noqa: E402
from world.record import open_set  # noqa: E402


def sphere_of(shape, fov_deg: float):
    """ХОЛСТ прибора — углы головы ровным шагом 1/f, охват ровной дырочной камеры этого кадра (у глаза сферы нет: клетки читают
    камеру прямо; рисовать клетки удобнее в углах, а в кадр холст ложится `to_camera`)."""
    from types import SimpleNamespace
    h, w = int(shape[0]), int(shape[1])
    f = focal(PINHOLE, fov_deg, w)
    hx, hy = float(np.arctan(0.5 * w / f)), float(np.arctan(0.5 * h / f))
    return SimpleNamespace(x0=-hx, y1=hy, step=1.0 / f, w=int(np.ceil(2.0 * hx * f)) + 1, h=int(np.ceil(2.0 * hy * f)) + 1)


def grid_on(eye, sp, gaze) -> tuple:
    """Клетки класса `eye` на холсте при взгляде `gaze`: центр в узлах холста, σ в узлах, октава (как читает глаз у оси камеры)."""
    from vision.eye import OCTAVES
    ecc, edge = eye._ang
    sig = 0.5 * np.sqrt(np.diff(edge) * 2.0 * ecc * np.sin(np.pi / eye.spokes))
    ax = float(gaze[0]) + ecc[:, None] * np.cos(eye._alpha)[None, :]
    ay = float(gaze[1]) + ecc[:, None] * np.sin(eye._alpha)[None, :]
    sigma = np.clip(sig / sp.step, _SIGMA_MIN, 0.5 * min(sp.h, sp.w))
    return ((ax - sp.x0) / sp.step, (sp.y1 - ay) / sp.step, sigma,
            np.clip(np.floor(np.log2(sigma / _SIGMA_MIN)), 0, OCTAVES - 1).astype(int))


def to_camera(img, sp, shape, fov_deg: float) -> np.ndarray:
    """Картинка на сфере глаз → в кадр ровной дырочной камеры: направление точки кадра (atan x/f, atan y/f) — узел сферы."""
    h, w = int(shape[0]), int(shape[1])
    f = focal(PINHOLE, fov_deg, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    tx, ty = np.arctan((xx - 0.5 * w) / f), np.arctan((0.5 * h - yy) / f)
    mx, my = ((tx - sp.x0) / sp.step).astype(np.float32), ((sp.y1 - ty) / sp.step).astype(np.float32)
    return cv2.remap(np.asarray(img, dtype=np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ── сопряжённый глаз — картинка из мод: путь `Eye._gather` обратно (клетка рисуется на своей октаве своим ядром,
#    октавы складываются повтором, нормировка — покрытием огибающих) — на сфере глаз, затем в кадр камеры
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
            up = _box(up, 2 ** (o - 1))                              # октава ложится гладко, а не квадратами
        out[:min(h, up.shape[0]), :min(w, up.shape[1])] += up[:h, :w]
    return to_camera(out, sp, cam, fov_deg)


def blobs(eye, val, shape, fov_deg: float, gaze) -> np.ndarray:
    """Скаляр на клетку → картинка кадра гауссовыми пятнами ширины σ клетки (для `mu` — доли необъяснённого)."""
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


def _box(a: np.ndarray, k: int) -> np.ndarray:
    """Коробочное размытие k×k через кумулятивные суммы."""
    p = np.pad(a, ((k, k), (k, k)), mode="edge").astype(np.float64)
    cs = np.cumsum(np.cumsum(p, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    h, w = a.shape
    n = 2 * k + 1
    out = (cs[n:n + h, n:n + w] - cs[0:h, n:n + w] - cs[n:n + h, 0:w] + cs[0:h, 0:w]) / float(n * n)
    return out.astype(np.float32)


def _half(a: np.ndarray) -> np.ndarray:
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    q = a[:h, :w]
    return (q[0::2, 0::2] + q[0::2, 1::2] + q[1::2, 0::2] + q[1::2, 1::2]) * 0.25


def _grey8(a: np.ndarray, signed: bool) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if signed:
        s = float(np.std(a)) * 3.0 or 1.0
        return np.clip(128.0 + 127.0 * a / s, 0, 255).astype(np.uint8)
    return np.clip(255.0 * a, 0, 255).astype(np.uint8)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64) - float(a.mean())
    b = b.ravel().astype(np.float64) - float(b.mean())
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-12 else 0.0


def main() -> int:
    from PIL import Image, ImageDraw
    rec = open_set()
    if rec is None:
        print(f"  [SKIP] no recording media/{os.environ['RT_SET']}")
        return 1
    n = min(rec.n, int(os.environ.get("N_FRAMES", 600)))
    every = max(1, int(os.environ.get("FR_EVERY", 25)))
    out_dir = os.path.join(_ROOT, "media", "field_render", rec.name)
    os.makedirs(out_dir, exist_ok=True)
    from house.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    fov = float(rec.law["fov_deg"])
    if float(rec.law["toe"]):
        raise SystemExit("field_render_probe рисует параллельную камеру; запись с разворотом глаз — нет")
    print(f"{rec.name}: {n} of {rec.n} frames · every {every} → {out_dir}", flush=True)
    t0 = time.time()
    rows: list = []
    for i in range(n):
        fk = rec.feed_kwargs(i)
        vs = getattr(rt, "_video_stream", None)
        if vs is not None:
            rec.drive(vs.body, i)
        frame = rec.frame(i)
        ie = rt.vision.field()
        rt.feed_video_frame(frame, frame_right=fk.get("frame_right"), depth_law=fk.get("law"),
                            dt=rec.dt, parvo=True)
        if i % every:
            continue
        # взгляд, которым поле шагнуло, — взгляд этого мига (`Vision.look`), и второй раз не считается
        sight = rt.vision._look[1]
        if sight is None or ie._mu0 is None or ie.n < 2:
            continue
        eye = ie.eye
        g = _channels(frame, colour=False)[0].cpu().numpy()
        shape = g.shape
        gaze = ie._g0
        z = np.asarray(sight.z)
        P = ie._P0.cpu().numpy()                                # что поле ждало на этом шаге — его предсказание
        eye_img = synth(eye, z, shape, fov, gaze)
        exp_img = synth(eye, P, shape, fov, gaze)
        mu_img = blobs(eye, ie._mu0, shape, fov, gaze)
        # ⓐ глаз смотрит на свой синтез: комплексная корреляция мод там, где видели оба
        again = eye.look(eye_img, gaze=gaze, fov_deg=fov)
        both = np.asarray(sight.seen, dtype=bool) & np.asarray(again.seen, dtype=bool)
        z2 = np.asarray(again.z)
        num = abs(complex((z2[both] * np.conj(z[both])).sum()))
        den = float(np.sqrt((np.abs(z[both]) ** 2).sum() * (np.abs(z2[both]) ** 2).sum()))
        c_ren = num / den if den > 1e-12 else 0.0
        c_fld = _corr(_half(exp_img), _half(eye_img))
        w = rt.vision.world or {}
        rows.append((i, c_ren, c_fld, float(w.get("explained", float("nan"))), bool(rt.vision.event)))
        print(f"  f{i:05d}  ren {c_ren:.3f}  ждало~глаз {c_fld:+.3f}  explained {w.get('explained', float('nan')):.3f}"
              f"{'  EVENT' if rt.vision.event else ''}  · {time.time() - t0:.0f} s", flush=True)
        # полоса из четырёх панелей, каждая вдвое меньше кадра; перед уменьшением — сглаживание (λ фовеи 4 px)
        pans = [_grey8(_half(g) / 255.0, signed=False), _grey8(_half(_box(eye_img, 1)), True),
                _grey8(_half(_box(exp_img, 1)), True), _grey8(_half(mu_img), False)]
        strip = Image.fromarray(np.concatenate(pans, axis=1))
        d = ImageDraw.Draw(strip)
        ph, pw = pans[0].shape
        f_px = focal(PINHOLE, fov, shape[1]) * 0.5                    # фокус источника на половинной панели (прибор рисует пиксели)
        ox, oy = 2 * pw + pw * 0.5, ph * 0.5                    # панель ЖДАЛО
        d.line([(ox - 6, oy), (ox + 6, oy)], fill=255)
        d.line([(ox, oy - 6), (ox, oy + 6)], fill=255)
        for a in rt.gaze.marks.acts:                          # метки осмотра — направления головы, рад
            ax = ox + f_px * np.tan(float(a[0]) - float(gaze[0]))
            ay = oy - f_px * np.tan(float(a[1]) - float(gaze[1]))
            rr = 3 + 6 * float(a[2])
            d.ellipse([ax - rr, ay - rr, ax + rr, ay + rr], outline=255)
        for j, name in enumerate(("frame", "eye", "expected", "unexplained")):   # шрифт PIL без кириллицы
            d.text((j * pw + 4, 2), name, fill=255)
        strip.save(os.path.join(out_dir, f"f{i:05d}.png"))
    if not rows:
        print("  [SKIP] nothing rendered")
        return 1
    ren = np.array([r[1] for r in rows])
    fld = np.array([r[2] for r in rows])
    ev = np.array([r[4] for r in rows])
    med_ren, med_fld = float(np.median(ren)), float(np.median(fld))
    ev_fld = float(np.median(fld[ev])) if ev.any() else float("nan")
    rest_fld = float(np.median(fld[~ev])) if (~ev).any() else float("nan")
    print("=" * 96)
    ok_a = med_ren >= 0.5
    ok_b = med_fld >= 0.3 and (not ev.any() or ev_fld < rest_fld)
    print(f"ⓐ рисовальщик честен: медиана corr(z, глаз на синтезе) = {med_ren:.3f}  (бар ≥ 0.5)  {'PASS' if ok_a else 'FAIL'}")
    print(f"ⓑ поле держит мир: медиана corr(ждало, глаз) = {med_fld:.3f}  (бар ≥ 0.3), события {ev_fld:.3f} "
          f"против прочих {rest_fld:.3f}  {'PASS' if ok_b else 'FAIL'}")
    print(f"   кадров нарисовано {len(rows)} · {out_dir}")
    print("=" * 96)
    return 0 if (ok_a and ok_b) else 1


if __name__ == "__main__":
    sys.exit(main())
