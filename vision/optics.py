"""Оптика глаза — до клеток: кадр каждой камеры → пирамиды октав светлоты и цвета (`frames`; uint8 трёх плоскостей на
видеокарте — записью устройства с первого кадра); закон источника — пара дырочных камер, развёрнутых наружу, — кладёт
направление головы в точку кадра (`_to_px`). Читает `vision.eye`.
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


def optics_of(law) -> dict:
    """Закон источника → оптика, одно чтение на весь дом: «fov_deg» (охват ширины кадра), «toe» (разворот наружу, град),
    «planes». Не объявлено — того у источника нет: `CAM`, параллельная пара, RGB. Объектив иной формы, наклон или крен пары
    вернутся строкой закона с первым источником, что их объявит."""
    return {"fov_deg": float(law["fov_deg"]) if "fov_deg" in law else CAM[1],
            "toe_deg": float(law["toe"]) if "toe" in law else 0.0,
            "planes": str(law["planes"]) if "planes" in law else "RGB"}


def mount(yaw: float = 0.0) -> tuple:
    """Камера в голове, развёрнутая на `yaw` (рад, вправо +) → оси камеры строками в осях головы (x вправо, y вверх,
    z вперёд; 9 чисел): Cᵀ, C = R_разворот."""
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    return tuple(float(v) for v in np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]).T.ravel())


def eye_cams(toe_deg: float = 0.0) -> tuple:
    """Камеры пары (`mount`; град): наружу — левая на −toe, правая на +toe."""
    toe = float(np.radians(float(toe_deg)))
    return mount(-toe), mount(toe)


def _to_px(cam, f: float, w: int, h: int, tx, ty) -> tuple:
    """Направление головы (tx, ty; рад, тензоры) → (x, y) кадра дырочной камеры `cam` (`mount`; f — точки) ⊕ не изображает
    ли. Луч (x′, y′, z′) — оси камеры на (tg tx, tg ty, 1); (x, y) = центр + f·(x′, −y′)/z′ (r = f·tg θ; z′ ≤ 0 — не
    изображает). Дальше четверти оборота от оси головы направления нет ни у какой камеры."""
    torch, _dev = torch_device()
    X, Y = torch.tan(tx), torch.tan(ty)
    xc, yc, zc = X * cam[0] + Y * cam[1] + cam[2], X * cam[3] + Y * cam[4] + cam[5], X * cam[6] + Y * cam[7] + cam[8]
    far = (tx.abs() >= 0.5 * np.pi) | (ty.abs() >= 0.5 * np.pi) | (zc <= 0.0)
    d = torch.clamp(zc, min=1e-6)
    return w * 0.5 + f * xc / d, h * 0.5 - f * yc / d, far


def _channels(frame, planes: str) -> tuple:
    """Вне записи. Октавы яркости, октавы цвета и наличие цвета у этого глаза."""
    torch, dev = torch_device()
    a = np.asarray(frame)
    grey, opp, some = _decompose(torch.from_numpy(np.require(a, requirements=["C", "W"])).to(dev), planes)
    return grey, opp, min(a.shape[:2]) >= 8 and bool(some)


def _decompose(f, planes: str) -> tuple:
    """РАЗЛОЖЕНИЕ КАДРА — одно тело прямо (`_channels`) и в записи (`_recorded`): плоскости на устройстве (`planes` —
    порядок источника: «RGB» дома, «BGRA» у движка) → (октавы яркости = среднее R, G, B; октавы цвета с половины — парво
    несёт тон, не край: модуль — насыщенность, аргумент — тон — цветовой круг цикличен, фаза ему родная; есть ли цвет —
    тензором: в записи устройства его не спросить)."""
    torch, _dev = torch_device()
    f = f.to(torch.float32)
    ri, gi, bi = (planes.index(c) for c in "RGB")
    grey = (f[..., ri] + f[..., gi] + f[..., bi]) / 3.0
    hp = _half(f)
    rh, gh, bh = hp[..., ri], hp[..., gi], hp[..., bi]
    opp = torch.complex(rh - gh, 0.5 * (rh + gh) - bh)
    return _octaves(grey), _octaves(opp), (opp.abs() > 1e-6).any()


_RECORDED: dict = {}             # раскладка источника → записанное разложение кадра


def _recorded(eyes, geo, planes: str = "RGB") -> "dict | None":
    """Раскладка источника — графом устройства с первого кадра: копия uint8 в закреплённую память ⊕ один повтор (тело
    `_decompose`, числа до бита). `eyes` — [(глаз, кадр | None)], левый первым → {глаз: октавы, "opp"/"ropp", "any",
    "flat"}; None — не CUDA, не uint8 трёх плоскостей или кадр мельче октавы (кадр раскладывается прямо). Записей ≤ 4,
    старейшая уходит. Копия кадра безопасна: прошлый уже доехал — его чтения тик забрал назад."""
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
            out = {}
            out["left"], out["opp"], out["any"] = _decompose(rec["pins"]["left"].to(dev, non_blocking=True), planes)
            if "right" in rec["pins"]:
                out["right"], out["ropp"], color = _decompose(rec["pins"]["right"].to(dev, non_blocking=True), planes)
                out["any"] = out["any"] | color
            out["flat"] = {k: _flat(out[k]) for k in out if k != "any"}
            return out
        from house.device import capture
        io = SimpleNamespace(graph=None, out=None)
        capture(io, lambda _io: decompose())                   # тот же закон записи, что у шага поля
        rec["graph"], rec["out"] = io.graph, io.out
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
    """Геометрия камер источника для `_to_px`, раз на источник → (f, cams, w, h, key = (поле, разворот, h, w))."""
    key = (float(optics["fov_deg"]), float(optics["toe_deg"]), int(shape[0]), int(shape[1]))
    hit = _GEOS.get(key)
    if hit is None:
        hit = _GEOS[key] = SimpleNamespace(f=focal(optics["fov_deg"], int(shape[1])), cams=eye_cams(optics["toe_deg"]),
                                           w=int(shape[1]), h=int(shape[0]), key=key)
    return hit


class Frames:
    """Пирамиды обоих глаз (яркость, цвет с половины); `geo` — `_camgeo`: оптика числами (поле, разворот) ⊕ кадр камеры
    (острота источника) — ключ свидетелей (`vision.eye.source_of`) и записанных взглядов."""

    __slots__ = ("grey", "opp", "right", "ropp", "geo")

    def __init__(self, grey, opp, right, geo, ropp=None):
        self.grey, self.opp, self.right, self.geo = grey, opp, right, geo
        self.ropp = ropp


def stereo_buffers(shape, fov_deg):
    """Allocate both colour pyramids for graph capture before the first photograph."""
    empty = np.zeros(shape, np.uint8)
    geo = _camgeo({"fov_deg": float(fov_deg), "toe_deg": 0.}, shape[:2])
    rec = _recorded([("left", empty), ("right", empty)], geo)
    if rec is not None:
        return Frames(rec["left"], rec["opp"], rec["right"], geo, ropp=rec["ropp"])


def frames(left, right=None, fov_deg: float = CAM[1], toe_deg: float = 0.0, planes: str = "RGB") -> "Frames":
    """Кадры пары → `Frames`, раз на кадр: пирамида от взгляда не зависит, от него — только сетка; у записанной раскладки
    разложение живёт до следующего кадра той же раскладки. Оптика — как у `optics_of`, град; `planes` — порядок плоскостей."""
    eyes = [("left", np.asarray(left)), ("right", None if right is None else np.asarray(right))]
    geo = _camgeo({"fov_deg": float(fov_deg), "toe_deg": float(toe_deg)}, eyes[0][1].shape[:2])
    rec = _recorded(eyes, geo, planes)
    if rec is not None:                                   # записана — один повтор на кадр
        some = bool(rec["any"])
        return Frames(rec["left"], rec["opp"] if some else None, rec["right"] if "right" in rec else None, geo,
                      ropp=rec["ropp"] if "ropp" in rec and some else None)
    g, opp, lc = _channels(eyes[0][1], planes)
    rg, ro, rc = (None, None, False) if right is None else _channels(eyes[1][1], planes)
    return Frames(g, opp if lc or rc else None, rg, geo, ropp=ro if lc or rc else None)


def gaze_frac(rad, shape, fov_deg: float, cam):
    """Угол головы (рад) → доля кадра камеры `cam` законом `_to_px`; вне [0, 1] — поле другого глаза."""
    torch, _dev = torch_device()
    h, w = int(shape[0]), int(shape[1])
    tx, ty = (torch.as_tensor(np.asarray(v, dtype=np.float64)) for v in (rad[0], rad[1]))
    x, y, _far = _to_px(cam, focal(fov_deg, w), w, h, tx, ty)
    u, v = x.numpy() / w, y.numpy() / h
    return (float(u), float(v)) if u.ndim == 0 else (u, v)


def focal(fov_deg: float, width: float) -> float:
    """Фокус дырочной камеры, точки: f·tg(fov/2) = полуширина кадра `width`; один на обе оси; одно тело закона на дом."""
    return 0.5 * float(width) / max(float(np.tan(np.radians(float(fov_deg)) * 0.5)), 1e-9)
