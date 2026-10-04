"""Оптика глаза — всё, что до клеток: ЗАКОН ИСТОЧНИКА кладёт кадр каждой камеры в углы головы (объектив · фокус · поворот камеры
в голове, `optics_of`), кадры пары ложатся на СФЕРУ ГЛАЗ (`_sphere`) — дальше у глаза камер нет, — и свет сферы, светлота и цвет,
раскладывается пирамидами октав раз на кадр (`frames`; у потока источника — записью устройства, `_recorded`). Клетки читают
пирамиды сетчаткой (`vision.eye`).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device

# КАМЕРЫ ТЕЛА — ПАРА (Игорь 10-01: «остаться должно 2 камеры, угол максимально возможный, ближе к человеку… слева вдали не видно,
#   справа вдали тоже»): каждый глаз — дырочная камера `CAM`, развёрнутая наружу на `toe` закона источника (левый на −toe, правый
#   на +toe): вдвоём видят середину ±(поле/2 − toe), дальний край — каждый свой, височный серп человека (бинокулярное поле к
#   полному у человека ≈ 60/100°, у пары 45/75°). Источник без `toe` — параллельные глаза (записи до 10-01, карточки, столы).
# ФОВЕЯ — ФОКУС, ПЕРИФЕРИЯ — ПРОТЯЖЁННОСТЬ: 3584 точки на 120° — фокус 1034.6, тот же, что у прежней острой камеры 2048 на 90°
#   (1024; 09-27, Игорь: «камеру 2048 насовсем» — запись квартала `carla_live2048`, пять сидов: своё на следующих кругах 104
#   из 602 взглядов в названное; те же кадры, сжатые до 1024 — фокус 512, — 1 из 683: клетки фовеи упирались в пол пикселя). Фовея
#   (18.1 точки/° у оси камеры, у 2048 на 90° — 17.9), `FINE_CELL_DEG` и острота остаются; ширина выбирает только
#   протяжённость (кадр 16:9 — ±60° × ±44.3° у каждого глаза).
CAM = (3584, 120.0)        # глаз тела: ширина в пикселях ⊕ поле в градусах (знание хоста о камере, не сетчатки)

OCTAVES = 6

# ── ОБЪЕКТИВ — закон источника: куда направление головы ложится в кадр ─────────────────────────────────────────────
# Камера — объектив ⊕ фокус ⊕ её поворот в голове (Игорь 10-02: «максимум от двух камер, потом в робота»: у робота и в другом
#   симуляторе пара — возможно «рыбьи глаза», возможно на одной поворотной голове): факты камеры живут в ЗАКОНЕ ИСТОЧНИКА, глаз
#   читает любой объявленный (`optics_of`). Объектив — радиус точки кадра от оси при угле θ от оси камеры, в фокусах, ⊕ его
#   производная: дырочный r = tg θ, равноугольный r = θ, равновеликий r = 2·sin θ/2, стереографический r = 2·tg θ/2, Каннала —
#   Брандт r = θ + k₁θ³ + k₂θ⁵ + k₃θ⁷ + k₄θ⁹ (Kannala & Brandt 2006 — «рыбий глаз» OpenCV). Дырочный к краю всё плотнее (точек на
#   стерадиан f²·sec³θ: у 3584 на 120° — 18 → 72 точки/°, сетчатка в полном разрешении читает 2% кадра), равновеликий — одной
#   плотности всюду (f²), и пара «рыбьих глаз» отдаёт поле 160° × 135° при тех же точках.
_RADIAL = {
    "pinhole": (lambda t, k, xp: xp.tan(t), lambda t, k, xp: 1.0 / xp.cos(t) ** 2),
    "equidistant": (lambda t, k, xp: t, lambda t, k, xp: 1.0 + 0.0 * t),
    "equisolid": (lambda t, k, xp: 2.0 * xp.sin(0.5 * t), lambda t, k, xp: xp.cos(0.5 * t)),
    "stereographic": (lambda t, k, xp: 2.0 * xp.tan(0.5 * t), lambda t, k, xp: 1.0 / xp.cos(0.5 * t) ** 2),
    "kannala_brandt": (lambda t, k, xp: t * (1.0 + t * t * (k[0] + t * t * (k[1] + t * t * (k[2] + t * t * k[3])))),
                       lambda t, k, xp: 1.0 + t * t * (3 * k[0] + t * t * (5 * k[1] + t * t * (7 * k[2] + 9 * k[3] * t * t)))),
}
PINHOLE = ("pinhole", 0.0, 0.0, 0.0, 0.0)               # объектив закона без «lens»: все источники и записи до 10-02
AXIS = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)    # камера по оси головы (`mount` без поворота)


def lens_of(law) -> tuple:
    """Объектив из закона источника → (имя, k₁…k₄): «lens» — имя закона (`_RADIAL`), «lens_k» — коэффициенты Каннала — Брандт;
    без «lens» — дырочная камера."""
    if "lens" not in law:
        return PINHOLE
    assert str(law["lens"]) in _RADIAL, law["lens"]
    k = tuple(float(v) for v in law["lens_k"]) if "lens_k" in law else ()
    return (str(law["lens"]),) + (k + (0.0,) * 4)[:4]


def optics_of(law) -> dict:
    """ОПТИКА ИСТОЧНИКА — одно чтение его закона на весь дом (её берут `Eye.frames` и рисовальщик фовеи): поле глаза «fov_deg» —
    сколько охватывает ширина кадра через объектив; разворот глаз наружу «toe», наклон пары «tilt» (вверх — плюс) и её крен «roll»
    (правым краем вниз — плюс), град; объектив (`lens_of`); порядок плоскостей кадра «planes». Чего закон не объявил, того у
    источника нет: глаз тела `CAM`, глаза параллельны и ровны, дырочная камера, плоскости дома (RGB)."""
    return {"fov_deg": float(law["fov_deg"]) if "fov_deg" in law else CAM[1],
            "toe_deg": float(law["toe"]) if "toe" in law else 0.0,
            "tilt_deg": float(law["tilt"]) if "tilt" in law else 0.0,
            "roll_deg": float(law["roll"]) if "roll" in law else 0.0,
            "lens": lens_of(law), "planes": str(law["planes"]) if "planes" in law else "RGB"}


def mount(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> tuple:
    """Поворот камеры в голове (рад) → её оси в осях головы строками (вправо, вверх, вперёд — 9 чисел; у головы x — вправо,
    y — вверх, z — вперёд): связка камер наклонена на `pitch` и накренена на `roll`, камера в ней развёрнута на `yaw` (вправо —
    плюс) — ПОВОРОТЫ, а не сумма углов (сумма углов вращала развёрнутый глаз вокруг его собственной оси, и пара расходилась по
    вертикали — `carla_host`, 10-02): C = R_наклон · R_крен · R_разворот, строки — Cᵀ."""
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    cr, sr = float(np.cos(roll)), float(np.sin(roll))
    c = (np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]]) @ np.array([[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]])
         @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]))
    return tuple(float(v) for v in c.T.ravel())


def eye_cams(toe_deg: float = 0.0, tilt_deg: float = 0.0, roll_deg: float = 0.0) -> tuple:
    """Камеры пары в голове (`mount`; закон источника, град): левая развёрнута наружу на −toe, правая на +toe, обе — одной
    связкой, наклонённой на `tilt_deg` и накренённой на `roll_deg`."""
    toe, tilt, roll = (float(np.radians(float(v))) for v in (toe_deg, tilt_deg, roll_deg))
    return mount(-toe, tilt, roll), mount(toe, tilt, roll)


def _to_px(cam, lens, f: float, w: int, h: int, tx, ty) -> tuple:
    """Направление головы (tx, ty; рад, тензоры) → точка кадра (x, y) камеры `cam` (`mount`) с объективом `lens` и фокусом `f`
    (точки) ⊕ не изображает ли его камера ⊕ луч в её осях (x′, y′, z′, tg tx, tg ty). Направление (tg tx, tg ty, 1) поворачивается
    в камеру; ДЫРОЧНАЯ кладёт его в свою плоскость (f·x′/z′, f·y′/z′ — у камеры без наклона закон прежний до бита) и не изображает
    за ней (z′ ≤ 0), ИНОЙ объектив — на радиус f·r(θ) по азимуту луча (θ — угол от оси камеры): одна запись f·(x′, y′)/d, где d —
    глубина луча у дырочной и ρ/r(θ) у прочих (у самой оси — z′). Дальше четверти оборота от оси головы направления нет ни у
    какой камеры (закон направлений головы, `cell_dirs`)."""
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


def _channels(frame, colour: bool = True, planes: str = "RGB", onto=None) -> tuple:
    """Один проход по кадру → (яркость, оппонентность) — на устройстве (`house.device.torch_device`): туда уходит сырой свет кадра (uint8, одна
    передача, плоскости как их отдал источник — `planes`, `_light`), кадр ложится на сферу глаз (`onto`, `_onto`), а яркость,
    цвет и октавы делаются там же, где их читают клетки. Цвет строится сразу с половины разрешения: парво несёт тон, а не край.
    Серый кадр отдаёт цвет None."""
    torch, dev = torch_device()
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        g = torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)
        return (g if onto is None else onto(g)), None
    f = torch.from_numpy(np.require(a, requirements=["C", "W"])).to(dev).to(torch.float32)   # один перевод
    if onto is not None:
        f = onto(f)
    grey, opp = _light(f, planes)
    if not colour or (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return grey, None
    opp = opp()
    return grey, (opp if bool((opp.abs() > 1e-6).any()) else None)


def _light(f, planes: str = "RGB") -> tuple:
    """Свет плоскостей источника на устройстве (float) → (яркость — среднее красного, зелёного и синего, цвет по требованию):
    модуль — насыщенность, аргумент — тон (цветовой круг цикличен, и фаза ему родная); цвет — с половины разрешения.
    `planes` — порядок плоскостей, как их отдаёт источник («RGB» дома, «BGRA» у движка мира): цвета берутся по нему там же, где
    их читают. """
    torch, _dev = torch_device()
    ri, gi, bi = (planes.index(c) for c in "RGB")
    grey = (f[..., ri] + f[..., gi] + f[..., bi]) / 3.0      # среднее трёх цветов

    def opp():
        hp = _half(f)
        rh, gh, bh = hp[..., ri], hp[..., gi], hp[..., bi]
        return torch.complex(rh - gh, 0.5 * (rh + gh) - bh)
    return grey, opp



_RECORDED: dict = {}             # раскладка источника (формы кадров глаз) → записанное разложение кадра: граф ⊕ свет ⊕ октавы
_SIGHTED: dict = {}              # раскладки, виденные раз: записывается та, что повторилась (поток), а не всякий кадр своей формы


def _recorded(eyes, sph, planes: str = "RGB") -> "dict | None":
    """РАЗЛОЖЕНИЕ КАДРА ЗАПИСАНО: раскладка источника, повторившаяся, записана графом устройства — каждый следующий кадр есть
    копия сырого света глаз (uint8) в закреплённую память хоста и один повтор записи (передача ⊕ яркость ⊕ цвет ⊕ октавы ⊕
    буферы пирамид — те же действия, что в `_channels` и `_octaves`, числа те же до бита, кадры ложатся на сферу глаз `sph`;
    плоскости едут как их отдал источник, `planes`). `eyes` — [(глаз, кадр или None), левый первым] → {глаз: октавы, "opp": октавы цвета, "any": есть ли цвет (на устройстве)} — или None, когда записи не
    место (не видеокарта; свет не uint8 трёх плоскостей; кадр мельче октавы) или раскладка ещё не повторилась: записывается
    раскладка, увиденная второй раз, — поток источника; кадр своей формы (карточка, вырезка пробы) раскладывается прямо, а
    записей держится не больше четырёх. Следующий кадр пишет в закреплённую память, когда прошлое уже доехало: его чтения тик
    забирал назад."""
    torch, dev = torch_device()
    if dev.type != "cuda" or any(x is not None and not (x.ndim == 3 and x.shape[2] >= 3 and x.dtype == np.uint8)
                                 for _k, x in eyes):
        return None
    a = eyes[0][1]
    if (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return None
    key = (planes, sph.key) + tuple(None if x is None else x.shape for _k, x in eyes)
    rec = _RECORDED.get(key)
    fresh = rec is None
    if fresh and _SIGHTED.setdefault(key, 0) < 1:
        _SIGHTED[key] += 1
        if len(_SIGHTED) > 64:
            _SIGHTED.pop(next(iter(_SIGHTED)))
        return None
    if fresh:
        if len(_RECORDED) >= 4:                             # старейшая запись уходит вместе со своими буферами (взгляд,
            old = _RECORDED.pop(next(iter(_RECORDED)))      #   записанный по ним, держит их сам, пока жив, — `Eye._look_record`)
            for k in old["out"]["flat"]:
                del _KEPT[id(old["out"][k])]
        rec = {"pins": {k: torch.empty(x.shape, dtype=torch.uint8, pin_memory=True) for k, x in eyes if x is not None}}
    for k, x in eyes:
        if x is not None:
            np.copyto(rec["pins"][k].numpy(), x)                    # плоскости как есть — одна сплошная копия
    if fresh:
        def decompose():
            grey, opp = _light(_onto(sph, 0, rec["pins"]["left"].to(dev, non_blocking=True).to(torch.float32)), planes)
            opp = opp()
            out = {"left": _octaves(grey), "opp": _octaves(opp), "any": (opp.abs() > 1e-6).any()}
            for k in rec["pins"]:
                if k != "left":
                    g_k, o_k = _light(_onto(sph, 1, rec["pins"][k].to(dev, non_blocking=True).to(torch.float32)), planes)
                    out[k], out["ropp"] = _octaves(g_k), _octaves(o_k())          # каждый глаз — светлота ⊕ цвет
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
            _KEPT[id(octs)] = (octs,) + flat               # буферы пирамид живут с записью: повтор освежает их на месте
        _RECORDED[key] = rec
    rec["graph"].replay()
    return rec["out"]

def _half(a):
    """Среднее по 2×2 по первым двум осям (цвет, если есть, — третьей); нечётный край отбрасывается."""
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    q = a[:h, :w]
    return ((q[0::2, 0::2] + q[0::2, 1::2]) + (q[1::2, 0::2] + q[1::2, 1::2])) * 0.25


def _octaves(g) -> list:
    """Пирамида средним по 2×2 — и сглаживание, и прореживание одним действием."""
    out = [g]
    for _ in range(OCTAVES - 1):
        a = out[-1]
        if (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
            break
        out.append(_half(a))
    return out

_PYR: dict = {}                  # id(пирамиды) → (пирамида, буфер на устройстве, смещения октав, формы) — по тождеству
_KEPT: dict = {}                 # то же у записанных раскладок (`_recorded`): буфер освежает повтор записи, и он не вытесняется
_META: dict = {}                 # id(пирамиды) → (пирамида, где лежат её октавы на устройстве) — `_octaves_t`

def _flat(octs) -> tuple:
    """Октавы одним буфером на устройстве — подряд, комплексные (цвет) парами (Re, Im) → (буфер, смещения октав, формы)."""
    torch, _dev = torch_device()
    flat = torch.cat([a.reshape(-1) for a in octs])
    off = np.cumsum([0] + [int(a.numel()) for a in octs[:-1]]).astype(np.int64)
    return (torch.view_as_real(flat) if flat.is_complex() else flat), off, [tuple(a.shape[:2]) for a in octs]


def kept(octs) -> "tuple | None":
    """Запись раскладки, держащая пирамиду `octs` (её буфер освежает повтор записи), — (пирамида, буфер, смещения, формы); None —
    пирамида разложена прямо."""
    k = _KEPT.get(id(octs))
    return k if k is not None and k[0] is octs else None


def pyramid(octs) -> tuple:
    """Пирамида кадра одним буфером на устройстве (`_flat`); раз на пирамиду, по её тождеству (кадр раскладывается раз,
    взгляды по нему ходят даром) → (буфер, смещения октав, формы октав). Октавы уже там (`_channels`): буфер собирается на
    месте, назад и туда ничего не едет."""
    hit = _KEPT.get(id(octs)) or _PYR.get(id(octs))
    if hit is not None and hit[0] is octs:
        return hit[1:]
    if len(_PYR) >= 8:
        _PYR.pop(next(iter(_PYR)))
    _PYR[id(octs)] = (octs,) + _flat(octs)
    return _PYR[id(octs)][1:]


def octave_meta(octs) -> tuple:
    """Где лежат октавы пирамиды в её буфере — на устройстве (смещения, высоты и ширины октав, float64): план строится там
    (`_plan_t`). Раз на пирамиду, по её тождеству."""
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

_SPHERES: dict = {}              # (оптика источника, кадр камеры) → сфера глаз (`_sphere`) — на устройстве, раз на источник


def _sphere(optics, shape) -> SimpleNamespace:
    """СФЕРА ГЛАЗ — куда закон источника кладёт кадр каждой камеры: плоскость самой сетчатки, углы головы (tx, ty) ровным шагом
    (Игорь 10-02: «глаза синхронно, поле одно на основе двух глаз, без склейки»; камера становится глазом — у человека
    сетчатка есть сфера, её координаты — углы, а не точки). Объектив, фокус и поворот камеры в голове живут только здесь
    (`_to_px`), раз на источник: дальше у глаза камер нет, оба глаза — одинаковые картинки в одних координатах, и клетка читает
    их своим угловым размером — ровным у каждой клетки, куда бы глаз ни смотрел. Шаг — 1/f, плотность камеры у её оси (у
    дырочной к краю точек на угол больше — их свет собирается своей октавой, `_onto`); охват — где видит хоть одна камера. →
    (x0, y1 — угол левого верхнего узла, рад; шаг; h, w — узлов; на глаз: точка кадра у узла `X` · `Y`, видит ли глаз узел
    `mask`, та же маска пирамидой `cover` — покрытие поля клетки, сколько точек кадра ложится на узел — октава `lod` и их
    наибольшая `top`; `key`)."""
    torch, dev = torch_device()
    key = (float(optics["fov_deg"]), float(optics["toe_deg"]), float(optics["tilt_deg"]), float(optics["roll_deg"]),
           tuple(optics["lens"]), int(shape[0]), int(shape[1]))
    hit = _SPHERES.get(key)
    if hit is not None:
        return hit
    h, w = int(shape[0]), int(shape[1])
    lens = tuple(optics["lens"])
    f = focal(lens, optics["fov_deg"], w)
    cams = eye_cams(optics["toe_deg"], optics["tilt_deg"], optics["roll_deg"])
    step = 1.0 / f
    lim = 0.5 * np.pi - step                                   # охват — сканом направлений головы до четверти оборота
    g = torch.linspace(-lim, lim, 721, dtype=torch.float64, device=dev)
    ty, tx = torch.meshgrid(g, g, indexing="ij")
    lo, hi = [], []
    for cam in cams:
        x, y, far, _r = _to_px(cam, lens, f, w, h, tx, ty)
        ok = (~far) & (x >= 0.0) & (x <= w - 1.0) & (y >= 0.0) & (y <= h - 1.0)
        lo.append(torch.stack((tx[ok].min(), ty[ok].min())))
        hi.append(torch.stack((tx[ok].max(), ty[ok].max())))
    lo, hi = torch.stack(lo).min(dim=0).values, torch.stack(hi).max(dim=0).values
    pad = float(g[1] - g[0])                                  # шаг скана — охват не уже настоящего
    x0, y1 = float(lo[0]) - pad, float(hi[1]) + pad
    nx = int(np.ceil((float(hi[0]) + pad - x0) / step)) + 1
    ny = int(np.ceil((y1 - float(lo[1]) + pad) / step)) + 1
    TY, TX = torch.meshgrid(y1 - step * torch.arange(ny, dtype=torch.float64, device=dev),
                            x0 + step * torch.arange(nx, dtype=torch.float64, device=dev), indexing="ij")
    xs, ys, masks, covers, lods, tops = [], [], [], [], [], []
    for cam in cams:
        X, Y, far, _r = _to_px(cam, lens, f, w, h, TX, TY)
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        Y = torch.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
        m = (~far) & (X >= 0.0) & (X <= w - 1.0) & (Y >= 0.0) & (Y <= h - 1.0)
        masks.append(m)
        # сколько точек кадра ложится на узел — √|det| якобиана кадр/узел; где камера плотнее сферы, узел берёт свет своей
        #   октавы кадра (у дырочной у края кадра до 4×: без этого мелкая фактура ложилась на сферу ложным крупным узором)
        (xi, xj), (yi, yj) = torch.gradient(X), torch.gradient(Y)
        lod = torch.log2(torch.clamp(torch.sqrt(torch.abs(xj * yi - xi * yj)), min=1.0))
        top = int(np.ceil(float(lod[m].max()))) if bool(m.any()) else 0
        lods.append(torch.clamp(lod, max=float(top)).float())
        tops.append(top)
        xs.append(X.clamp(0.0, w - 1.0).float())
        ys.append(Y.clamp(0.0, h - 1.0).float())
        cov = _octaves(m.float())                             # покрытие — постоянно, буферы живут со сферой
        _KEPT[id(cov)] = (cov,) + _flat(cov)
        covers.append(cov)
    sp = SimpleNamespace(x0=x0, y1=y1, step=step, h=ny, w=nx, X=xs, Y=ys, lod=lods, top=tops, mask=masks, cover=covers, key=key)
    _SPHERES[key] = sp
    return sp


def _onto(sp, k: int, f):
    """Кадр глаза `k` на устройстве (h, w[, плоскости], float) → на сферу глаз (узлы h, w[, плоскости]): билинейно из октав
    кадра (средние 2×2), каждый узел — своей октавой, плавно между двумя соседними (`lod`: сколько точек кадра ложится на узел;
    рецептор собирает свет своей апертурой, и у края кадра, где камера плотнее, фактура не наслаивается ложным узором); за
    краем кадра — его край (клетка у края кадра читает продолженный край, как читала его в кадре)."""
    torch, _dev = torch_device()
    lev = (f[..., None] if f.dim() == 2 else f).permute(2, 0, 1)[None]
    out = None
    for o in range(sp.top[k] + 1):
        if o:
            lev = torch.nn.functional.avg_pool2d(lev, 2)
        sc = float(2 ** o)
        hh, ww = lev.shape[-2], lev.shape[-1]
        g = torch.stack((((sp.X[k] - 0.5 * (sc - 1.0)) / sc).clamp(0.0, ww - 1.0) / max(ww - 1.0, 1.0) * 2.0 - 1.0,
                         ((sp.Y[k] - 0.5 * (sc - 1.0)) / sc).clamp(0.0, hh - 1.0) / max(hh - 1.0, 1.0) * 2.0 - 1.0), dim=-1)
        s = torch.nn.functional.grid_sample(lev, g[None], mode="bilinear", padding_mode="border", align_corners=True)
        part = s * torch.clamp(1.0 - torch.abs(sp.lod[k] - o), min=0.0)
        out = part if out is None else out + part
    out = out[0].permute(1, 2, 0)
    return out[..., 0] if f.dim() == 2 else out

class Frames:
    """Кадры пары, положенные на сферу глаз (`_sphere`) и разложенные по разу пирамидами октав: яркость и цвет (с половины)
    каждого глаза. `optics` — оптика источника числами (поле · разворот · наклон · крен, град ⊕ объектив) — ключ свидетелей и
    записанных взглядов; `cam_shape` — кадр камеры (острота источника)."""

    __slots__ = ("grey", "opp", "right", "ropp", "fov", "lens", "optics", "sphere", "cam_shape")

    def __init__(self, grey, opp, right, optics, sphere, cam_shape, ropp=None):
        self.grey, self.opp, self.right, self.fov = grey, opp, right, float(optics["fov_deg"])
        self.sphere, self.cam_shape = sphere, cam_shape
        self.ropp = ropp
        self.lens = tuple(optics["lens"])
        self.optics = (self.fov,) + tuple(round(float(optics[k]), 4) for k in ("toe_deg", "tilt_deg", "roll_deg")) + self.lens


def frames(left, right=None, fov_deg: float = CAM[1], toe_deg: float = 0.0, planes: str = "RGB", lens=PINHOLE,
       tilt_deg: float = 0.0, roll_deg: float = 0.0) -> "Frames":
    """Кадры пары раскладываются по разу, взгляды ходят по ним даром: пирамида от взгляда не зависит, от него
    зависит только сетка. Раскладка источника, повторившаяся (поток), записана (`_recorded`): разложение живёт в буферах
    записи до следующего кадра той же раскладки — взгляды по кадру снимаются, пока он текущий. `fov_deg` · `toe_deg` ·
    `tilt_deg` · `roll_deg` · `lens` — оптика источника (`optics_of`: поле глаза через объектив, разворот глаз наружу, наклон
    и крен пары, град; объектив; без закона — ровная дырочная пара): ею кадры ложатся на сферу глаз (`_sphere`); `planes` —
    порядок плоскостей источника (`_light`)."""
    eyes = [("left", np.asarray(left)), ("right", None if right is None else np.asarray(right))]
    opt = {"fov_deg": float(fov_deg), "toe_deg": float(toe_deg), "tilt_deg": float(tilt_deg), "roll_deg": float(roll_deg),
           "lens": tuple(lens)}
    cam_shape = tuple(eyes[0][1].shape[:2])
    sph = _sphere(opt, cam_shape)
    rec = _recorded(eyes, sph, planes)
    if rec is not None:                                   # раскладка источника записана — один повтор на кадр
        return Frames(rec["left"], rec["opp"] if bool(rec["any"]) else None, rec["right"] if "right" in rec else None,
                      opt, sph, cam_shape, ropp=rec["ropp"] if "ropp" in rec and bool(rec["any"]) else None)
    g, opp = _channels(eyes[0][1], planes=planes, onto=lambda a: _onto(sph, 0, a))
    rg, ro = (None, None) if right is None else _channels(eyes[1][1], planes=planes, onto=lambda a: _onto(sph, 1, a))
    return Frames(_octaves(g), None if opp is None else _octaves(opp), None if rg is None else _octaves(rg),
                  opt, sph, cam_shape, ropp=None if ro is None or opp is None else _octaves(ro))


def gaze_frac(rad, shape, fov_deg: float = CAM[1], cam=AXIS, lens=PINHOLE):
    """Угол головы (x, y; рад — числа или массивы) → доля кадра камеры `cam` (`mount`) с объективом `lens` ТЕМ ЖЕ законом, каким
    глаз кладёт направление в пиксель (`_to_px`), — рисовальщику и приборам, что рисуют кадр (взгляду кадр не нужен). Доля может
    выйти за [0, 1] — направление за краем кадра этого глаза покрывает другой."""
    torch, _dev = torch_device()
    h, w = int(shape[0]), int(shape[1])
    tx, ty = (torch.as_tensor(np.asarray(v, dtype=np.float64)) for v in (rad[0], rad[1]))
    x, y, _far, _ray = _to_px(cam, lens, focal(lens, fov_deg, w), w, h, tx, ty)
    u, v = x.numpy() / w, y.numpy() / h
    return (float(u), float(v)) if u.ndim == 0 else (u, v)


def focal(lens, fov_deg: float, width: float) -> float:
    """Фокус в точках у объектива `lens`, чей кадр шириной `width` охватывает `fov_deg` (град): f·r(поле/2) = полуширина; один на
    обе оси. Одно тело этого закона на весь дом."""
    return 0.5 * float(width) / max(float(_RADIAL[lens[0]][0](np.radians(float(fov_deg)) * 0.5, lens[1:], np)), 1e-9)
