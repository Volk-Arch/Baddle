"""Фазовый фронт-энд: банк Габоров, оптика источника и вход сетчатки.

Октавы, база пары и предел однозначности откалиброваны друг под друга — менять их порознь нельзя.
Законы канала — `docs/vision-channel.md`.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom

N_ORIENTATIONS = 8
SPATIAL_FREQS = tuple(float(x) for x in os.environ.get("BADDLE_SPATIAL_FREQS", "0.05,0.10,0.25").split(","))
VISUAL_DIM = N_ORIENTATIONS * len(SPATIAL_FREQS)   # 24 при трёх октавах

RETINA_REF_W = 256                 # ширина, при которой откалиброван весь пиксельный фронт-энд
_PINNED = os.environ.get("BADDLE_RETINA_W")      # проба может ЗАКРЕПИТЬ масштаб для A/B
# ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛИ ЧЕТЫРЕ УМОЛЧАНИЯ-ЛЖИ: `FOV_REF_DEG = 90.0` · `EYE_H_REF_M = 1.5` ·
# `BASELINE_REF_M = 0.12` · `horizon_frac = 0.5`. Ни одно из них не импортировалось НИКЕМ — они
# только засевали `_STATE`, то есть отвечали ровно тому, кто спросил оптику ДО того, как тело себя
# объявило. Живые значения приходят из МИРА (`set_optics(depth_law)` на каждом ездовом старте), а
# константа отвечала за него, пока его нет, — и отвечала неверно: `focal_px()` выдавал 128.0, фокус
# сетчатки шириной 256, которой давно нет, вчетверо у́же настоящего источника.
# ⊙ Это ровно тот класс, которого дом снёс сорок три штуки («врать константами нельзя»), и один из
# них тогда кормил ОРГАН ВЗГЛЯДА выдуманными 4.0° фовеи.
# ⇒ не объявлено — значит НЕ ОТВЕЧАЕМ. Спросивший до объявления обязан упасть громко, а не увезти
# правдоподобное число.
_STATE = {"w": int(_PINNED) if _PINNED else RETINA_REF_W,
          "fov": None, "eye_h": None, "baseline": None, "horizon_frac": None}


def _declared(key: str) -> float:
    v = _STATE.get(key)
    if v is None:
        raise RuntimeError(
            f"оптика тела не объявлена: `{key}`. Её объявляет МИР — `set_optics(**depth_law)`; "
            f"константы, отвечавшей за него, больше нет.")
    return float(v)


def set_retina(width: "int | float") -> float:
    """Объявить ширину ИСТОЧНИКА — зовётся тем, кто получил целый кадр. Идемпотентно и дёшево. Если
    масштаб закреплён через `BADDLE_RETINA_W`, вызов ничего не меняет (воспроизводимость A/B)."""
    if _PINNED:
        return scale()
    w = int(width)
    if w > 0:
        _STATE["w"] = w
    return scale()


def retina_w() -> int:
    return int(_STATE["w"])


def scale() -> float:
    """Во сколько раз нынешняя сетчатка плотнее той, под которую всё откалибровано."""
    return _STATE["w"] / float(RETINA_REF_W)


def _edges_at(edges, n: int, full: float):
    """Границы коробок, приведённые к плотности ЭТОЙ октавы: та же пропорция кадра, целые отсчёты,
    и ни одна коробка не у́же одного отсчёта (иначе она пуста, а пустая отдала бы ноль)."""
    e = np.asarray(edges, float) * (float(n) / max(float(full), 1e-9))
    e = np.clip(np.round(e), 0, n).astype(np.int64)
    e = np.maximum.accumulate(e)
    e[1:] = np.maximum(e[1:], e[:-1] + 1)          # ⊙ коробка не бывает пустой
    return np.clip(e, 0, n)


def _box_pool(t, ey, ex):
    """СРЕДНЕЕ ПО КОРОБКАМ [C, ny, nx] — развёрткой, а не циклом: сумма по коробке есть разность
    накопленной суммы на её границах. Один проход по столбцам ⊕ один по строкам."""
    cx = torch.zeros(t.shape[0], t.shape[1], t.shape[2] + 1, dtype=t.dtype, device=t.device)
    torch.cumsum(t, dim=2, out=cx[:, :, 1:])
    jx = torch.as_tensor(ex, device=t.device)
    sx = cx[:, :, jx[1:]] - cx[:, :, jx[:-1]]
    cy = torch.zeros(sx.shape[0], sx.shape[1] + 1, sx.shape[2], dtype=t.dtype, device=t.device)
    torch.cumsum(sx, dim=1, out=cy[:, 1:, :])
    jy = torch.as_tensor(ey, device=t.device)
    s = cy[:, jy[1:], :] - cy[:, jy[:-1], :]
    area = (torch.as_tensor(ey[1:] - ey[:-1], device=t.device, dtype=t.dtype)[:, None]
            * torch.as_tensor(ex[1:] - ex[:-1], device=t.device, dtype=t.dtype)[None, :])
    return s / area.clamp_min(1)


def px(v: float, odd: bool = False) -> int:
    """Пиксельная константа фронт-энда, пересчитанная под нынешнюю сетчатку. `odd` — для ядер и
    окон, которым нужен центр (свёртка, uniform_filter)."""
    s = scale()
    k = max(1, int(round(float(v) * s)))
    return k + 1 if (odd and k % 2 == 0) else k


def area_px(v: float) -> int:
    """То же для констант, выраженных В ПЛОЩАДИ (порог части объекта) — растёт как КВАДРАТ."""
    s = scale()
    return max(1, int(round(float(v) * s * s)))


def grey(a):
    """RGB → серый. Это `a.mean(2)`, БИТ В БИТ — но не редукцией по оси."""
    a = np.asarray(a)
    if a.ndim != 3:
        return a
    if a.dtype == np.uint8:                          # единственный целый вход, что тут бывает
        a = a.astype(np.uint16)
    elif a.dtype.kind != "f":
        a = a.astype(float)                          # как это делает и сам `mean` внутри
    return (a[..., 0] + a[..., 1] + a[..., 2]) / 3


class Look:
    """ОДИН ВЗГЛЯД — кадр и его каналы, каждый посчитан ПО РАЗУ и удержан."""

    __slots__ = ("_src", "_field", "_grey", "_grey_src")

    def __init__(self, src):
        self._src = src
        self._field = self._grey = self._grey_src = None

    @property
    def shape(self):
        """ФОРМА источника — МИМО двери: знать размер ≠ читать пиксели, и спрашивают её те, кому
        нужен лишь перевод единиц. Иначе список объявленных читателей раздувался бы теми, кто
        источника и не касался, а список, полный невиновных, перестаёт что-либо охранять."""
        return np.shape(self._src)

    @property
    def ndim(self):
        """Число осей источника — тоже метаданные, тоже мимо двери."""
        return np.ndim(self._src)

    @property
    def src(self):
        """ДВЕРЬ К ИСТОЧНИКУ — полная плотность. Кто сюда вошёл, тот и объявил себя."""
        if _SRC_WATCH is not None:
            _SRC_WATCH("src")
        return self._src

    @property
    def field(self):
        if self._field is None:
            self._field = _sample_field(self._src)     # ⊙ мимо двери: выборка ЕСТЬ разрешённый читатель
        return self._field

    @property
    def grey(self):
        if self._grey is None:
            self._grey = grey(self.field)
        return self._grey

    @property
    def grey_src(self):
        """Яркость ИСТОЧНИКА — вторая и последняя дверь на полную плотность."""
        if _SRC_WATCH is not None:
            _SRC_WATCH("grey_src")
        if self._grey_src is None:
            self._grey_src = grey(self._src)
        return self._grey_src


#: Наблюдатель за дверями к источнику. `None` в продакшене — тогда обращение стоит одну проверку.
_SRC_WATCH = None


def watch_source(fn):
    """Поставить (или снять, передав None) наблюдателя за `.src` / `.grey_src`. Возвращает прежнего."""
    global _SRC_WATCH
    prev, _SRC_WATCH = _SRC_WATCH, fn
    return prev


_LOOKS: list = []                                  # последние взгляды: [(кадр, Look), …], до четырёх


def look(frame) -> "Look | None":
    """Взгляд на этот кадр — тот же объект при том же кадре."""
    if frame is None:
        return None
    for f, lk in _LOOKS:
        if f is frame:
            return lk
    lk = Look(frame)
    _LOOKS.append((frame, lk))
    del _LOOKS[:-4]
    return lk


def field(frame):
    """ПОЛЕ этого кадра — тонкая обёртка над `look`. Имя оставлено: им зовут из десятка мест."""
    lk = look(frame)
    return None if lk is None else lk.field


def _sample_field(frame):
    """ВЫБОРКА в ОПОРНУЮ сетку — сама физика. ОДНА на кадр, на всех угловых потребителей."""
    if frame is None:
        return None
    a = np.asarray(frame)
    s = int(round(scale()))
    out = a
    if (s > 1 and a.ndim >= 2 and a.shape[1] >= 0.75 * retina_w()
            and min(a.shape[0], a.shape[1]) > 4 * s):
        h, w = a.shape[0] // s * s, a.shape[1] // s * s
        b = np.ascontiguousarray(a[:h, :w])
        try:
            t = torch.as_tensor(b, device=_resolve_device())
            t = t.permute(2, 0, 1)[None].float() if b.ndim == 3 else t[None, None].float()
            p = F.avg_pool2d(t, s)
            out = (p[0].permute(1, 2, 0) if b.ndim == 3 else p[0, 0]).cpu().numpy()
        except Exception:                            # без GPU — та же величина двумя редукциями
            bb = b if b.dtype.kind == "f" else b.astype(np.float64)
            shp = (h // s, s, w // s, s) + bb.shape[2:]
            out = bb.reshape(shp).sum(1).sum(2) / float(s * s)
    return out


def set_optics(fov_deg: "float | None" = None, eye_h: "float | None" = None,
               baseline: "float | None" = None, horizon_frac: "float | None" = None) -> None:
    """Объявить УГЛОВУЮ геометрию источника — зовётся тем, кто камеру ставил (живой хост при
    спавне, запись при открытии). Из кадра это не выводится, поэтому объявляется, а не угадывается."""
    if fov_deg is not None:
        _STATE["fov"] = float(fov_deg)
    if eye_h is not None:
        _STATE["eye_h"] = float(eye_h)
    if baseline is not None:
        _STATE["baseline"] = float(baseline)
    if horizon_frac is not None:
        _STATE["horizon_frac"] = float(horizon_frac)


def horizon_frac() -> float:
    """Доля высоты кадра, на которой лежит горизонт. ⊙ Доля, а не строка: величина переживает
    передискретизацию, как и угол."""
    return _declared("horizon_frac")


def baseline() -> float:
    """Разнос глаз, м — третья величина геометрии источника. Предел стерео это `f·b`, а диспаритет
    ПЛОСКОСТИ ПОЛА — `b·(y−y₀)/h`, где фокус сокращается вовсе."""
    return _declared("baseline")


def fov_deg() -> float:
    return _declared("fov")


def eye_h() -> float:
    """Высота глаза над плоскостью опоры, м — вторая величина в `Z = h·f/(y − y₀)`."""
    return _declared("eye_h")


def focal_px() -> float:
    """Фокус в ПИКСЕЛЯХ нынешней сетчатки: `f = W/(2·tan(FOV/2))`. Отсюда и предел стерео (`f·b`),
    и дальность из строки. ⊙ Растёт с шириной и падает с углом — потому размах поля покупается
    ценой остроты, и мерить их надо ПАРОЙ."""
    return retina_w() / (2.0 * math.tan(math.radians(fov_deg()) / 2.0))


def _gabor(theta: float, freq: float, sigma: float = 3.0, size: int = 21) -> np.ndarray:
    """Complex Gabor kernel — a carrier (cos + i·sin) under a Gaussian envelope. The V1 simple-cell
    receptive field; the visual analog of the cochlea's gammatone impulse."""
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    x_t = x * np.cos(theta) + y * np.sin(theta)
    y_t = -x * np.sin(theta) + y * np.cos(theta)
    env = np.exp(-(x_t ** 2 + y_t ** 2) / (2 * sigma ** 2))
    return env * np.exp(1j * 2 * np.pi * freq * x_t)


def _resolve_device() -> str:
    """cpu | cuda. BADDLE_VISION_DEVICE overrides; else auto (cuda if a GPU torch is present). A
    cuda request with no GPU torch silently falls back to cpu — the code is device-agnostic, so
    installing a CUDA torch build later moves the bank to the 3060ti with no code change."""
    want = os.environ.get("BADDLE_VISION_DEVICE", "").strip().lower()
    if want == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def box_filter(x, size):
    """Скользящее среднее по квадратному окну — то же, что `scipy.ndimage.uniform_filter`, но одним
    батчем на устройстве банка (ориентации идут осью тензора, а не восемью проходами по CPU)."""
    import torch
    lo, hi = size // 2, size - 1 - size // 2

    def _axis(t):
        parts = ([t[..., :lo].flip(-1)] if lo else []) + [t] + ([t[..., -hi:].flip(-1)] if hi else [])
        c = torch.cat(parts, -1).cumsum(-1)
        c = torch.cat((torch.zeros_like(c[..., :1]), c), -1)
        n = t.shape[-1]
        return (c[..., size:size + n] - c[..., :n]) / size

    return _axis(_axis(x).transpose(-1, -2)).transpose(-1, -2)


class RetinalPhaseAdapter:
    """Gabor edge bank → per-(orientation × frequency) phase. The visual cochlea."""

    def __init__(
        self,
        n_orientations: int = N_ORIENTATIONS,
        freqs: tuple[float, ...] = SPATIAL_FREQS,
        kernel_size: int = 21,
        device: "str | None" = None,
    ):
        self.n_orientations = int(n_orientations)
        self.freqs = tuple(freqs)
        sigma = float(os.environ.get("BADDLE_GABOR_SIGMA", 2.0))
        self.n_channels = self.n_orientations * len(self.freqs)
        self._half = kernel_size // 2
        self.device = device or _resolve_device()
        self._ref_f = max(self.freqs)
        self._oct_k = tuple(self._ref_f / f for f in self.freqs)     # во сколько грубее вход
        self._kernels = [
            _gabor(np.pi * i / self.n_orientations, self._ref_f, sigma=sigma, size=kernel_size)
            for i in range(self.n_orientations)
        ]
        # batched conv weight: [2·n_or, 1, k, k] — real block ⊕ imag block, flipped (::-1,::-1) so
        ker = np.stack([k.real for k in self._kernels] + [k.imag for k in self._kernels])
        ker = np.ascontiguousarray(ker[:, ::-1, ::-1])
        self._kt = torch.from_numpy(ker).unsqueeze(1).float().to(self.device)

    # ------------------------------------------------------------------ helpers
    def _prep(self, image: Optional[np.ndarray]) -> "np.ndarray | None":
        """КАСКАД: один кадр — одна подготовка. Тонкая обёртка над `_prep_raw` (вся физика там)."""
        m = self.__dict__.get("_memo_prep")
        if m is not None and m[0] is image:
            return m[1]
        out = self._prep_raw(image)
        self._memo_prep = (image, out)
        return out

    def _prep_raw(self, image: Optional[np.ndarray]) -> "np.ndarray | None":
        """Luminance + z-norm (like the cochlear path). None for flat / empty (a silent channel)."""
        if image is None:
            return None
        img = np.asarray(image, dtype=np.float64)
        if img.ndim == 3:                       # colour → luminance (V1 edges are achromatic)
            img = (img[..., 0] + img[..., 1] + img[..., 2]) / 3
        if img.ndim != 2 or img.size == 0:
            return None
        s = scale()
        if s > 1.0 and img.shape[1] >= 0.75 * retina_w() and min(img.shape) > 2 * s                 and os.environ.get("BADDLE_BANK_FULL", "0") == "0":
            img = zoom(img, 1.0 / s, order=1)
        std = float(img.std())
        if std < 1e-9:                          # flat field — nothing to see
            return None
        return (img - img.mean()) / std

    def _one_octave(self, img: np.ndarray, k: float) -> "torch.Tensor | None":
        """The orientation bank on an input coarsened ×k — that coarsening IS the octave.
        None when the coarsened input no longer holds the kernel: a coarse octave genuinely has
        nothing to say about a patch smaller than its own wavelength, and saying so is honest.
        (Before, the same kernel ran on the full patch at a frequency its envelope could not
        resolve, and returned a number anyway.)"""
        im = zoom(img, 1.0 / k, order=1) if k > 1.001 else img
        if min(im.shape) < 2.0 / self._ref_f:
            return None
        imgp = np.pad(im, self._half, mode="symmetric")
        it = torch.from_numpy(np.ascontiguousarray(imgp))[None, None].float().to(self.device)
        return F.conv2d(it, self._kt)[0].double()      # [2·n_or, h, w]

    def _oct_mean(self, r) -> np.ndarray:
        """One octave's global complex mean → (n_or,). A silent octave (too small to hold the
        kernel) answers zeros, which every similarity metric here already discounts."""
        if r is None:
            return np.zeros(self.n_orientations, dtype=np.complex128)
        m = r.reshape(2 * self.n_orientations, -1).mean(1).cpu().numpy()
        return m[:self.n_orientations] + 1j * m[self.n_orientations:]

    def _oct_grid(self, r, grid: int) -> np.ndarray:
        """One octave pooled to the retinotopic grid → (n_or, grid, grid). The grid is the SAME for
        every octave, so a coarse octave contributes fewer samples per cell — which is what being
        coarse means, not a defect to correct."""
        if r is None:
            return np.zeros((self.n_orientations, grid, grid), dtype=np.complex128)
        p = F.adaptive_avg_pool2d(r.unsqueeze(0), (grid, grid))[0]
        return (p[:self.n_orientations] + 1j * p[self.n_orientations:]).cpu().numpy()

    def edge_energy(self, image: Optional[np.ndarray]) -> "np.ndarray | None":
        """Плотная энергия краёв НА МАСШТАБЕ ШТРИХА — только опорная (тонкая) октава, при полном
        разрешении входа. Это то, чем ведёт перо: рука рисует ДЕТАЛЬ, а не гешталт.
        ⚠ Прежде рука брала `_bank` и суммировала энергию по ВСЕМ каналам. Пока все три октавы
        имели одну огибающую (σ=3), это сходило: все были пространственно резкими и отличались лишь
        несущей. С постоянной добротностью грубые октавы стали честно размытыми — и их энергия,
        которая на гладком ВЫШЕ, забила штрихи: рисование по памяти упало 88% → 19%, письмо
        осталось 3/3. То есть сумма октав никогда и не была тем, что руке нужно; прежний банк лишь
        скрывал это тем, что грубого в нём по-настоящему не было.
        ⊙ Это то же магно ⊕ парво: грубое — «что и где вообще», тонкое — «по чему вести перо»."""
        img = self._prep(image)
        if img is None:
            return None
        n_or = self.n_orientations
        E = None
        for r in self._bank_octaves_memo(img):
            if r is None:
                continue
            e = torch.sqrt(r[:n_or] ** 2 + r[n_or:] ** 2).sum(0)
            e = e / (e.mean() + 1e-9)                      # свой масштаб — прочь
            if e.shape != img.shape:
                e = F.interpolate(e[None, None], size=img.shape, mode="bilinear",
                                  align_corners=False)[0, 0]
            E = e if E is None else E + e
        return None if E is None else E.cpu().numpy()

    def _bank_octaves_memo(self, img: np.ndarray) -> list:
        """Тот же каскад этажом ниже: за одной подготовкой — одна свёртка. `_prep` отдаёт ТОТ ЖЕ
        объект на тот же кадр, поэтому мемо здесь срабатывает следом за ним.
        ⚠ Выход отдаётся ПО ССЫЛКЕ и потребители его не меняют (читают `.cpu()`, `reshape`, срезы) —
        так было и раньше, когда список строился заново на каждый вызов."""
        m = self.__dict__.get("_memo_bank")
        if m is not None and m[0] is img:
            return m[1]
        out = self._bank_octaves(img)
        self._memo_bank = (img, out)
        return out

    def _bank_octaves(self, img: np.ndarray) -> list:
        """Per-octave responses AT THEIR OWN SAMPLING — the cheap path for anything that pools
        (global mean, retinotopic grid). No upsampling back, because a mean does not need it."""
        return [self._one_octave(img, k) for k in self._oct_k]

    def _bank(self, img: np.ndarray) -> "torch.Tensor":
        """The whole bank as ONE dense field [2C, H, W] at the input's own resolution — the form
        the drawing hand reads (`video._draw_from_energy`) and `reconstruct_silhouette` projects
        through. Coarse octaves are computed small and lifted back, so the cost stays down while
        the contract stays what callers already expect. Channel order unchanged: freq-major, then
        orientation. symmetric pad == ndimage 'reflect', so the fine octave is bit-identical."""
        n_or, h, w = self.n_orientations, img.shape[0], img.shape[1]
        # ⊙ float32, потому что ОКТАВЫ float32 (свёртка банка переведена 07-30, 63 → 12 мс):
        out = torch.zeros((2 * self.n_channels, h, w), dtype=torch.float32, device=self.device)
        for oi, r in enumerate(self._bank_octaves_memo(img)):
            if r is None:
                continue
            if r.shape[-2:] != (h, w):
                r = F.interpolate(r.unsqueeze(0), size=(h, w), mode="bilinear",
                                  align_corners=False)[0]
            out[oi * n_or:(oi + 1) * n_or] = r[:n_or]                       # real block
            out[self.n_channels + oi * n_or:self.n_channels + (oi + 1) * n_or] = r[n_or:]
        return out

    # ------------------------------------------------------------------ encode
    def encode_complex(self, image: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) complex — the mean Gabor response per channel (env·e^{i·φ} ≡ resp, so the
        envelope-weighted circular mean is just the complex mean). Magnitude = how strongly that
        orientation/scale fired; phase = the line's position in cycle terms. Quiet channels ≈ 0 so
        similarity metrics discount them — exactly like the cochlear path."""
        img = self._prep(image)
        if img is None:
            return np.zeros(self.n_channels, dtype=np.complex128)
        return np.concatenate([self._oct_mean(r) for r in self._bank_octaves_memo(img)])

    def encode(self, image: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) phases ∈ [0, 2π) — the cortical-input form (CochlearPhaseAdapter parity).
        Per-channel circular-mean phase, validated to separate orientations in
        vision_resonance_probe. Flat / empty → zeros (a silent channel)."""
        c = self.encode_complex(image)
        if not np.any(np.abs(c) > 1e-9):
            return np.zeros(self.n_channels)
        return np.angle(c) % (2 * np.pi)

    def encode_local(self, image: Optional[np.ndarray], grid: int = 6) -> np.ndarray:
        """(n_channels·grid·grid,) complex — mean Gabor response per PATCH per channel. RETINOTOPIC:
        keeps WHERE each oriented line sits, where encode() pools the whole field into ONE phase per
        channel (losing position). A silhouette's LOCAL phase configuration changes SMOOTHLY under a
        slow turn, so an object's riding attractor follows it frame-to-frame (object tracking).
        Flat / empty → zeros."""
        n = self.n_channels * grid * grid
        img = self._prep(image)
        if img is None:
            return np.zeros(n, dtype=np.complex128)
        comp = np.concatenate([self._oct_grid(r, grid) for r in self._bank_octaves_memo(img)])
        return comp.reshape(-1)                             # [C, grid, grid] → c·grid² + i·grid + j order

    def encode_cells(self, image: Optional[np.ndarray], edges_y, edges_x) -> np.ndarray:
        """(n_channels, ny, nx) complex — то же, что `encode_local`, но пулинг идёт в ЗАДАННЫЕ
        КОРОБКИ, а не в равномерную решётку кадра."""
        ey, ex = np.asarray(edges_y, float), np.asarray(edges_x, float)
        ny, nx = len(ey) - 1, len(ex) - 1
        n_or = self.n_orientations
        img = self._prep(image)
        if img is None or ny < 1 or nx < 1:
            return np.zeros((self.n_channels, max(ny, 1), max(nx, 1)), dtype=np.complex128)
        out = []
        for r in self._bank_octaves_memo(img):
            if r is None:
                out.append(np.zeros((n_or, ny, nx), dtype=np.complex128))
                continue
            h, w = int(r.shape[-2]), int(r.shape[-1])
            p = _box_pool(r, _edges_at(ey, h, ey[-1]), _edges_at(ex, w, ex[-1]))
            out.append((p[:n_or] + 1j * p[n_or:]).cpu().numpy())
        return np.concatenate(out).reshape(self.n_channels, ny, nx)

    def encode_both(self, image: Optional[np.ndarray], grid: int = 6) -> tuple:
        """(`encode_complex`, `encode_local`) from ONE bank pass — the conv IS the eye's dominant cost,
        and the two poolings answer different questions about the same response: the global mean says
        WHAT is there (position-invariant, the ventral read), the retinotopic tiling says WHERE each
        line sits (the spatial envelope a PLACE is made of). Running the bank twice to get both was
        the obvious waste once a scene-view read joined the object read on the same frame."""
        img = self._prep(image)
        if img is None:
            z = np.zeros(self.n_channels, dtype=np.complex128)
            return z, np.zeros(self.n_channels * grid * grid, dtype=np.complex128)
        oct_r = self._bank_octaves_memo(img)                      # the expensive part, once
        glob = np.concatenate([self._oct_mean(r) for r in oct_r])
        loc = np.concatenate([self._oct_grid(r, grid) for r in oct_r]).reshape(-1)
        return glob, loc

    def reconstruct_silhouette(self, feature, out_hw: tuple[int, int] = (64, 64)) -> Optional[np.ndarray]:
        """Inverse of `encode_local` — the substrate's HELD wave image, made viewable («что субстрат
        смутно помнит»). Upsample each channel's patch field (the [Re, Im] vector a belief_core node
        holds) to full res, re-project through the same Gabor bank (one grouped conv2d), sum the real
        parts: a blurry SILHOUETTE, not a stored photo — memory is phase, recall is reconstruction (#5,
        probe-validated). The bluriness is HONEST — exactly the spatial detail the held feature carries.
        `feature` = the [real, imag] concat of encode_local; grid inferred from its length. → uint8
        grayscale (H, W), contrast-stretched; None if the vector doesn't match this bank."""
        feat = np.asarray(feature, dtype=float)
        if feat.size < 2 * self.n_channels:
            return None
        half_f = feat.size // 2
        c = feat[:half_f] + 1j * feat[half_f:]
        grid = int(round((c.size / self.n_channels) ** 0.5))
        if grid < 1 or self.n_channels * grid * grid != c.size:
            return None
        c = c.reshape(self.n_channels, grid, grid)
        h, w = out_hw
        n_or, H = self.n_orientations, self._half
        wr, wi = self._kt[:n_or], self._kt[n_or:]          # per-orientation kernels (flipped)
        acc = None
        for oi, k in enumerate(self._oct_k):
            hh, ww = max(3, int(round(h / k))), max(3, int(round(w / k)))
            blk = c[oi * n_or:(oi + 1) * n_or]
            up_r = np.stack([zoom(blk[j].real, (hh / grid, ww / grid), order=1) for j in range(n_or)])
            up_i = np.stack([zoom(blk[j].imag, (hh / grid, ww / grid), order=1) for j in range(n_or)])
            ur = torch.from_numpy(np.pad(up_r, ((0, 0), (H, H), (H, H)), mode="symmetric"))[None].float().to(self.device)
            ui = torch.from_numpy(np.pad(up_i, ((0, 0), (H, H), (H, H)), mode="symmetric"))[None].float().to(self.device)
            o = (F.conv2d(ur, wr, groups=n_or)[0] - F.conv2d(ui, wi, groups=n_or)[0]).sum(0)
            if o.shape != (h, w):
                o = F.interpolate(o[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            acc = o if acc is None else acc + o
        out = acc.cpu().numpy()                            # sum octaves → silhouette
        lo, hi = np.percentile(out, 2), np.percentile(out, 98)
        out = np.clip((out - lo) / (hi - lo + 1e-9), 0, 1)
        return (255 * out).astype(np.uint8)


_DEFAULT: "RetinalPhaseAdapter | None" = None


def default_adapter() -> "RetinalPhaseAdapter":
    """ГЛАЗ ОДИН НА ПРОЦЕСС. Он у нас заводился ЧЕТЫРЕЖДЫ — `runtime` (кортикальный зрительный),
    `learned_semantic`, и дважды в `video` (глубина и объектные грани), — и все четыре без
    аргументов, то есть с ТОЖДЕСТВЕННОЙ настройкой (8 ориентаций, freqs 0.05/0.10/0.25, ядро 21×21,
    та же карта; сверено на живом тике).

    ⊙⊙ Это ровно «фрагментированный store» из наших же принципов: дубликат зовётся дубликатом,
    пока не назван — а названный, он становится ОДНИМ хранилищем, и потребители делаются видами
    поверх него. Пока экземпляры были разные, кадр не мог быть узнан как тот же самый, и фронт-энд
    честно считался заново на каждого.
    ⚠ Делить безопасно, и это проверено, а не предположено: адаптер НЕИЗМЕНЯЕМ после конструирования —
    все присваивания `self.*` лежат в `__init__`, дальше только чтение. Единственное состояние,
    которое появилось, — мемо по ТОЖДЕСТВУ кадра, и оно не может отдать чужой ответ даже из двух
    потоков (`FreeRun` крутит тонкий сэмплер и парво-воркер): промах по кешу, но не подмена.
    ⊗ У кого настройка СВОЯ (проба со снятой октавой, другой размер ядра) — конструирует сам;
    singleton только для умолчания."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = RetinalPhaseAdapter()
    return _DEFAULT
