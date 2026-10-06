"""Оптика глаза — до клеток: кадр каждой камеры → пирамиды октав светлоты и цвета (`frames`; у потока — записью устройства);
закон источника кладёт направление головы в точку кадра (`_to_px`). Читает `vision.eye`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device

# Глаза тела — пара дырочных камер, развёрнутых наружу на ±toe закона источника (без `toe` — параллельны): середину
#   ±(поле/2 − toe) видят оба, дальний край — каждый свой (височный серп человека — названо биологией).
# Фовея — фокус, периферия — протяжённость: ширина выбирает только протяжённость.
CAM = (3584, 120.0)        # ширина, пиксели ⊕ поле, град (знание хоста; выбрано: фокус 1034.6 ≈ 1024 у 2048 на 90°)

OCTAVES = 6

# ОБЪЕКТИВ (закон источника): радиус в фокусах от угла θ к оси камеры ⊕ производная: дырочный tg θ, равноугольный θ,
#   равновеликий 2·sin θ/2, стереографический 2·tg θ/2, Каннала — Брандт θ + k₁θ³…k₄θ⁹ (Kannala & Brandt 2006).
#   Точек на стерадиан: дырочный f²·sec³θ (к краю гуще), равновеликий f² всюду.
_RADIAL = {
    "pinhole": (lambda t, k, xp: xp.tan(t), lambda t, k, xp: 1.0 / xp.cos(t) ** 2),
    "equidistant": (lambda t, k, xp: t, lambda t, k, xp: 1.0 + 0.0 * t),
    "equisolid": (lambda t, k, xp: 2.0 * xp.sin(0.5 * t), lambda t, k, xp: xp.cos(0.5 * t)),
    "stereographic": (lambda t, k, xp: 2.0 * xp.tan(0.5 * t), lambda t, k, xp: 1.0 / xp.cos(0.5 * t) ** 2),
    "kannala_brandt": (lambda t, k, xp: t * (1.0 + t * t * (k[0] + t * t * (k[1] + t * t * (k[2] + t * t * k[3])))),
                       lambda t, k, xp: 1.0 + t * t * (3 * k[0] + t * t * (5 * k[1] + t * t * (7 * k[2] + 9 * k[3] * t * t)))),
}
PINHOLE = ("pinhole", 0.0, 0.0, 0.0, 0.0)               # закон без «lens»
AXIS = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)    # камера по оси головы


def lens_of(law) -> tuple:
    """Закон источника → объектив: «lens» — имя из `_RADIAL`, «lens_k» — k₁…k₄ Каннала — Брандт; без «lens» — дырочный."""
    if "lens" not in law:
        return PINHOLE
    assert str(law["lens"]) in _RADIAL, law["lens"]
    k = tuple(float(v) for v in law["lens_k"]) if "lens_k" in law else ()
    return (str(law["lens"]),) + (k + (0.0,) * 4)[:4]


def optics_of(law) -> dict:
    """Закон источника → оптика, одно чтение на весь дом: «fov_deg» (охват ширины кадра через объектив), «toe» (разворот
    наружу), «tilt» (вверх +), «roll» (правым краем вниз +), град; объектив; «planes». Не объявлено — того у источника нет:
    `CAM`, ровная дырочная пара, RGB."""
    return {"fov_deg": float(law["fov_deg"]) if "fov_deg" in law else CAM[1],
            "toe_deg": float(law["toe"]) if "toe" in law else 0.0,
            "tilt_deg": float(law["tilt"]) if "tilt" in law else 0.0,
            "roll_deg": float(law["roll"]) if "roll" in law else 0.0,
            "lens": lens_of(law), "planes": str(law["planes"]) if "planes" in law else "RGB"}


def mount(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> tuple:
    """Поворот камеры в голове (рад): связка наклонена на `pitch`, накренена на `roll`, камера в ней развёрнута на `yaw`
    (вправо +) — повороты, не сумма углов → оси камеры строками в осях головы (x вправо, y вверх, z вперёд; 9 чисел): Cᵀ,
    C = R_наклон·R_крен·R_разворот."""
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    cr, sr = float(np.cos(roll)), float(np.sin(roll))
    c = (np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]]) @ np.array([[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]])
         @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]))
    return tuple(float(v) for v in c.T.ravel())


def eye_cams(toe_deg: float = 0.0, tilt_deg: float = 0.0, roll_deg: float = 0.0) -> tuple:
    """Камеры пары (`mount`; град): наружу — левая на −toe, правая на +toe; общие наклон и крен."""
    toe, tilt, roll = (float(np.radians(float(v))) for v in (toe_deg, tilt_deg, roll_deg))
    return mount(-toe, tilt, roll), mount(toe, tilt, roll)


def _to_px(cam, lens, f: float, w: int, h: int, tx, ty) -> tuple:
    """Направление головы (tx, ty; рад, тензоры) → (x, y) кадра камеры `cam` (`mount`; f — точки) ⊕ не изображает ли ⊕ луч
    (x′, y′, z′, tg tx, tg ty). (x, y) = центр + f·(x′, −y′)/d: d = z′ у дырочной (z′ ≤ 0 — не изображает), ρ/r(θ) у прочих
    (на оси — z′). Дальше четверти оборота от оси головы направления нет ни у какой камеры."""
    torch, _dev = torch_device()
    X, Y = torch.tan(tx), torch.tan(ty)
    xc, yc, zc = X * cam[0] + Y * cam[1] + cam[2], X * cam[3] + Y * cam[4] + cam[5], X * cam[6] + Y * cam[7] + cam[8]
    far = (tx.abs() >= 0.5 * np.pi) | (ty.abs() >= 0.5 * np.pi)
    if lens[0] == "pinhole":
        d, far = torch.clamp(zc, min=1e-6), far | (zc <= 0.0)
    else:
        rho = torch.hypot(xc, yc)
        d = torch.where(rho > 0.0, rho / _RADIAL[lens[0]][0](torch.atan2(rho, zc), lens[1:], torch), zc)
    return w * 0.5 + f * xc / d, h * 0.5 - f * yc / d, far, (xc, yc, zc, X, Y)


def _channels(frame, colour: bool = True, planes: str = "RGB") -> tuple:
    """Кадр → (яркость, оппонентность) на устройстве: сырой свет едет одной передачей; цвет с половины разрешения (парво
    несёт тон, не край), у серого — None."""
    torch, dev = torch_device()
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev), None
    f = torch.from_numpy(np.require(a, requirements=["C", "W"])).to(dev).to(torch.float32)
    grey, opp = _light(f, planes)
    if not colour or (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return grey, None
    opp = opp()
    return grey, (opp if bool((opp.abs() > 1e-6).any()) else None)


def _light(f, planes: str = "RGB") -> tuple:
    """Плоскости (`planes` — порядок источника: «RGB» дома, «BGRA» у движка) → (яркость = среднее R, G, B; цвет по
    требованию, с половины: модуль — насыщенность, аргумент — тон — цветовой круг цикличен, фаза ему родная)."""
    torch, _dev = torch_device()
    ri, gi, bi = (planes.index(c) for c in "RGB")
    grey = (f[..., ri] + f[..., gi] + f[..., bi]) / 3.0

    def opp():
        hp = _half(f)
        rh, gh, bh = hp[..., ri], hp[..., gi], hp[..., bi]
        return torch.complex(rh - gh, 0.5 * (rh + gh) - bh)
    return grey, opp


_RECORDED: dict = {}             # раскладка источника → записанное разложение кадра
_SIGHTED: dict = {}              # раскладки, виденные раз: пишется повторившаяся (поток)


def _recorded(eyes, geo, planes: str = "RGB") -> "dict | None":
    """Повторившаяся раскладка источника (поток) — графом устройства: копия uint8 в закреплённую память ⊕ один повтор (числа
    `_channels`/`_octaves` до бита). `eyes` — [(глаз, кадр | None)], левый первым → {глаз: октавы, "opp"/"ropp", "any",
    "flat"}; None — не CUDA, не uint8 трёх плоскостей, кадр мельче октавы или раскладка видена впервые (кадр своей формы
    раскладывается прямо). Записей ≤ 4. Копия кадра безопасна: прошлый уже доехал — его чтения тик забрал назад."""
    torch, dev = torch_device()
    if dev.type != "cuda" or any(x is not None and not (x.ndim == 3 and x.shape[2] >= 3 and x.dtype == np.uint8)
                                 for _k, x in eyes):
        return None
    a = eyes[0][1]
    if (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return None
    key = (planes, geo.key) + tuple(None if x is None else x.shape for _k, x in eyes)
    rec = _RECORDED.get(key)
    fresh = rec is None
    if fresh and _SIGHTED.setdefault(key, 0) < 1:
        _SIGHTED[key] += 1
        if len(_SIGHTED) > 64:
            _SIGHTED.pop(next(iter(_SIGHTED)))
        return None
    if fresh:
        if len(_RECORDED) >= 4:                             # старейшая уходит с буферами
            old = _RECORDED.pop(next(iter(_RECORDED)))
            for k in old["out"]["flat"]:
                del _KEPT[id(old["out"][k])]
        rec = {"pins": {k: torch.empty(x.shape, dtype=torch.uint8, pin_memory=True) for k, x in eyes if x is not None}}
    for k, x in eyes:
        if x is not None:
            np.copyto(rec["pins"][k].numpy(), x)
    if fresh:
        def decompose():
            grey, opp = _light(rec["pins"]["left"].to(dev, non_blocking=True).to(torch.float32), planes)
            opp = opp()
            out = {"left": _octaves(grey), "opp": _octaves(opp), "any": (opp.abs() > 1e-6).any()}
            for k in rec["pins"]:
                if k != "left":
                    g_k, o_k = _light(rec["pins"][k].to(dev, non_blocking=True).to(torch.float32), planes)
                    out[k], out["ropp"] = _octaves(g_k), _octaves(o_k())
            out["flat"] = {k: _flat(out[k]) for k in out if k != "any"}
            return out
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            decompose()                                        # разогрев вне записи
        torch.cuda.current_stream().wait_stream(side)
        rec["graph"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(rec["graph"], capture_error_mode="thread_local"):
            rec["out"] = decompose()
        for k, flat in rec["out"]["flat"].items():
            octs = rec["out"][k]
            _KEPT[id(octs)] = (octs,) + flat               # повтор освежает буферы на месте
        _RECORDED[key] = rec
    rec["graph"].replay()
    return rec["out"]


def _half(a):
    """Среднее 2×2 по первым двум осям; нечётный край отбрасывается."""
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    q = a[:h, :w]
    return ((q[0::2, 0::2] + q[0::2, 1::2]) + (q[1::2, 0::2] + q[1::2, 1::2])) * 0.25


def _octaves(g) -> list:
    """Пирамида средним 2×2 — сглаживание и прореживание одним действием."""
    out = [g]
    for _ in range(OCTAVES - 1):
        a = out[-1]
        if (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
            break
        out.append(_half(a))
    return out


_PYR: dict = {}                  # id(пирамиды) → (пирамида, буфер, смещения, формы)
_KEPT: dict = {}                 # то же у записанных раскладок — не вытесняется
_META: dict = {}                 # id(пирамиды) → (пирамида, адреса октав на устройстве)


def _flat(octs) -> tuple:
    """Октавы → (один буфер на устройстве, комплексные парами Re, Im; смещения октав; формы)."""
    torch, _dev = torch_device()
    flat = torch.cat([a.reshape(-1) for a in octs])
    off = np.cumsum([0] + [int(a.numel()) for a in octs[:-1]]).astype(np.int64)
    return (torch.view_as_real(flat) if flat.is_complex() else flat), off, [tuple(a.shape[:2]) for a in octs]


def kept(octs) -> "tuple | None":
    """Пирамида `octs` в записи раскладки → (пирамида, буфер, смещения, формы); None — разложена прямо."""
    k = _KEPT.get(id(octs))
    return k if k is not None and k[0] is octs else None


def pyramid(octs) -> tuple:
    """Пирамида → (буфер, смещения, формы) на устройстве, раз по тождеству."""
    hit = _KEPT.get(id(octs)) or _PYR.get(id(octs))
    if hit is not None and hit[0] is octs:
        return hit[1:]
    if len(_PYR) >= 8:
        _PYR.pop(next(iter(_PYR)))
    _PYR[id(octs)] = (octs,) + _flat(octs)
    return _PYR[id(octs)][1:]


def octave_meta(octs) -> tuple:
    """Пирамида → (смещения, высоты ⊕ ширины октав) на устройстве, float64; раз по тождеству."""
    torch, dev = torch_device()
    hit = _META.get(id(octs))
    if hit is not None and hit[0] is octs:
        return hit[1]
    _buf, off, shapes = pyramid(octs)
    t = torch.as_tensor(np.concatenate([off.astype(float), np.asarray(shapes, dtype=float).ravel()]), device=dev)
    meta = (t[:len(shapes)], t[len(shapes):].view(len(shapes), 2))
    if len(_META) >= 16:
        _META.pop(next(iter(_META)))
    _META[id(octs)] = (octs, meta)
    return meta


_GEOS: dict = {}                 # (оптика, кадр) → `_camgeo`


def _camgeo(optics, shape) -> SimpleNamespace:
    """Геометрия камер источника для `_to_px`, раз на источник → (f, lens, cams, w, h, key)."""
    key = (float(optics["fov_deg"]), float(optics["toe_deg"]), float(optics["tilt_deg"]), float(optics["roll_deg"]),
           tuple(optics["lens"]), int(shape[0]), int(shape[1]))
    hit = _GEOS.get(key)
    if hit is None:
        lens = tuple(optics["lens"])
        hit = _GEOS[key] = SimpleNamespace(f=focal(lens, optics["fov_deg"], int(shape[1])), lens=lens,
                                           cams=eye_cams(optics["toe_deg"], optics["tilt_deg"], optics["roll_deg"]),
                                           w=int(shape[1]), h=int(shape[0]), key=key)
    return hit


class Frames:
    """Пирамиды обоих глаз (яркость, цвет с половины); `optics` — оптика числами, ключ свидетелей и записанных взглядов;
    `geo` — `_camgeo`; `cam_shape` — кадр камеры (острота источника)."""

    __slots__ = ("grey", "opp", "right", "ropp", "fov", "lens", "optics", "geo", "cam_shape")

    def __init__(self, grey, opp, right, optics, geo, cam_shape, ropp=None):
        self.grey, self.opp, self.right, self.fov = grey, opp, right, float(optics["fov_deg"])
        self.geo, self.cam_shape = geo, cam_shape
        self.ropp = ropp
        self.lens = tuple(optics["lens"])
        self.optics = (self.fov,) + tuple(round(float(optics[k]), 4) for k in ("toe_deg", "tilt_deg", "roll_deg")) + self.lens


def frames(left, right=None, fov_deg: float = CAM[1], toe_deg: float = 0.0, planes: str = "RGB", lens=PINHOLE,
       tilt_deg: float = 0.0, roll_deg: float = 0.0) -> "Frames":
    """Кадры пары → `Frames`, раз на кадр: пирамида от взгляда не зависит, от него — только сетка; у записанной раскладки
    разложение живёт до следующего кадра той же раскладки. Оптика — как у `optics_of`, град; `planes` — порядок плоскостей."""
    eyes = [("left", np.asarray(left)), ("right", None if right is None else np.asarray(right))]
    opt = {"fov_deg": float(fov_deg), "toe_deg": float(toe_deg), "tilt_deg": float(tilt_deg), "roll_deg": float(roll_deg),
           "lens": tuple(lens)}
    cam_shape = tuple(eyes[0][1].shape[:2])
    geo = _camgeo(opt, cam_shape)
    rec = _recorded(eyes, geo, planes)
    if rec is not None:                                   # записана — один повтор на кадр
        return Frames(rec["left"], rec["opp"] if bool(rec["any"]) else None, rec["right"] if "right" in rec else None,
                      opt, geo, cam_shape, ropp=rec["ropp"] if "ropp" in rec and bool(rec["any"]) else None)
    g, opp = _channels(eyes[0][1], planes=planes)
    rg, ro = (None, None) if right is None else _channels(eyes[1][1], planes=planes)
    return Frames(_octaves(g), None if opp is None else _octaves(opp), None if rg is None else _octaves(rg),
                  opt, geo, cam_shape, ropp=None if ro is None or opp is None else _octaves(ro))


def gaze_frac(rad, shape, fov_deg: float = CAM[1], cam=AXIS, lens=PINHOLE):
    """Угол головы (рад) → доля кадра камеры `cam` законом `_to_px`; вне [0, 1] — поле другого глаза."""
    torch, _dev = torch_device()
    h, w = int(shape[0]), int(shape[1])
    tx, ty = (torch.as_tensor(np.asarray(v, dtype=np.float64)) for v in (rad[0], rad[1]))
    x, y, _far, _ray = _to_px(cam, lens, focal(lens, fov_deg, w), w, h, tx, ty)
    u, v = x.numpy() / w, y.numpy() / h
    return (float(u), float(v)) if u.ndim == 0 else (u, v)


def focal(lens, fov_deg: float, width: float) -> float:
    """Фокус, точки: f·r(fov/2) = полуширина кадра `width`; один на обе оси; одно тело закона на дом."""
    return 0.5 * float(width) / max(float(_RADIAL[lens[0]][0](np.radians(float(fov_deg)) * 0.5, lens[1:], np)), 1e-9)
