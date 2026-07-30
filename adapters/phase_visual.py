"""RetinalPhaseAdapter — Gabor edge bank → per-orientation phase. The visual cochlea.

Where the cochlea (`phase_cochlear`) tiles SOUND with gammatone filters on the ERB scale,
the retina+V1 tiles an IMAGE with Gabor filters across ORIENTATIONS × spatial frequencies —
the literal V1 receptive field. Each channel = «is there a line at this angle and scale,
and at what phase». The output is a phase vector that feeds the cortical resonator on its
own slot, exactly like the phonemic / semantic / audio paths: one substrate, more channels.

Two scales double as fovea ⊕ periphery: low spatial frequency = periphery (coarse, wide),
high = fovea (fine). One pass, two resolutions — no separate streams (Igor's intuition #1).
A SINGLE frame is near-meaningless; the substrate reads the DIFFERENCE between frames
(motion) as prediction-error surprise through the existing appraisal apparatus (#3/#4).
Faces and other strong patterns are LEARNED attractors (belief_core), not a hard-coded
template menu — the visual phase resonates with «огонь» the way text/audio do.

The whole Gabor bank runs as ONE batched `torch.conv2d` (16 orientation×freq kernels, real ⊕
imag, applied together), symmetric-padded to match `scipy.ndimage.convolve(mode='reflect')`
EXACTLY (probe-verified phase-identical, Δφ=0, cos-sim=1.0). Device-aware: CPU by default,
CUDA when a GPU torch is installed + BADDLE_VISION_DEVICE=cuda (or auto). The eye's cost lived
here (encode runs ~9×/frame across saccades), so the bank is the hot path.

Validated probe-first before wiring: `scripts/vision_resonance_probe.py` (Gabor→phase
separates orientations + motion→surprise) + `vision_binding_probe.py` (visual→meaning via
cortical STDP). Design: memory project_vision_design_20260628.

API parity with `CochlearPhaseAdapter`:
  encode(image)         → (n_channels,) real phases ∈ [0, 2π)   — the cortical-input form
  encode_complex(image) → (n_channels,) complex (envelope·e^iφ) — for weighted similarity
  flat / empty input → zeros (a silent channel — no top-down signal, no suppression).
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom

# Orientation × spatial-frequency bank, spaced in OCTAVES (0.05 → 0.10 → 0.25). Low freq =
# periphery (coarse/wide), high = fovea (fine) — one pass, three resolutions. The coarse 0.05 is
# what MAGNO actually wants (the magnocellular path is LOW spatial / high temporal), and probe
# 07-07 measured it: the V2 texture signature jumps 76% → 83% (belief, 8 real textures) when the
# coarse scale is there; 0.03 is already too coarse (76%), and 0.05 needs 0.25 beside it (80% alone).
# Cost is ~+9% on the Gabor pass (batched conv), and the cortex re-inits its W_in on a width change.
# VISUAL_DIM is the cortical channel width (single source of truth for cortical_input_width +
# runtime slot layout), like PHONEMIC_DIM.
N_ORIENTATIONS = 8
# ⊙ Лестница октав = магно ⊕ парво ОДНИМ проходом (§2bis, §2): низкая частота — периферия (грубо,
# широко), высокая — фовеа (детально). `BADDLE_SPATIAL_FREQS` даёт снять ступеньку и спросить, ЧТО
# на ней держится: какой конец лестницы несёт место, а какой — грани. Без этого «добавить октаву»
# было бы догадкой, а не выводом.
SPATIAL_FREQS = tuple(float(x) for x in os.environ.get("BADDLE_SPATIAL_FREQS", "0.05,0.10,0.25").split(","))
VISUAL_DIM = N_ORIENTATIONS * len(SPATIAL_FREQS)   # 24 при трёх октавах

# ⊙⊙⊙⊙ ШИРИНА СЕТЧАТКИ — НЕ СВОБОДНЫЙ ПАРАМЕТР, А ЕДИНИЦА (Igor 07-29: «поднимай разрешение»).
# Фронт-энд зрения носит ЦЕЛОЕ СЕМЕЙСТВО констант, заданных В ПИКСЕЛЯХ и откалиброванных под кадр
# шириной 256: ядро Gabor 21 px и его sigma=3 с частотой в циклах на ПИКСЕЛЬ · поиск диспаритета
# `max_disp=24` и окно `win=9` · окно карты приоритета · итерации морфологии · порог части `min_px`.
# Отрендерь крупнее, не тронув их, — и каждая из них станет означать ВДВОЕ МЕНЬШИЙ УГОЛ: банк
# посмотрит на вдвое более мелкую структуру (ядро 21 px это 7.4° кадра при 256 и 3.7° при 512),
# ближний диапазон стерео сократится вдвое (то же физическое смещение = вдвое больше пикселей),
# замыкание контуров ослабнет. Три органа сломались бы молча, а числа выглядели бы осмысленно.
# ⇒ Объявление ОДНО, всё пиксельное выводится из него. Доли кадра (`min_frac`, `fovea_frac`,
# радиус фовеи) инвариантны по построению и в пересчёте НЕ нуждаются — их не трогать.
# ⊙⊙⊙⊙ КАСКАД: ОДИН источник высокого разрешения → каждому органу СВОЯ плотность выборки.
# Сигнал приходит настолько крупным, насколько его даёт мир (CARLA рендерит даром), и дальше
# расходится по органам, а не режется на входе под одну гребёнку:
#
#   ГЛУБИНА и её сегментация      — ПОЛНОЕ разрешение (там оно покупает и границы, и ДИАПАЗОН
#                                   стерео: предел `f·b` растёт линейно с шириной кадра)
#   ГРАНИ предмета (силуэт·цвет·   — ПОЛНОЕ (больше отсчётов на предмет = ортогональность чужого)
#   структура·фактура)
#   БАНК Gabor                    — ОПОРНЫЙ ШАГ ПИКСЕЛЯ (вход уменьшается): октавы адрес не несут,
#                                   растягивать ядра значит платить ~16× за ноль
#   ПИКСЕЛЬНЫЕ КОНСТАНТЫ          — через `px()` / `area_px()`: диспаритет, окно приоритета,
#                                   итерации морфологии, порог части
#   ДОЛИ КАДРА                    — не трогаются вовсе (инвариантны по построению)
#
# ⚠⚠ И масштаб не ОБЪЯВЛЯЕТСЯ руками, а ВЫВОДИТСЯ из пришедшего кадра (`set_retina`). Руками — это
# ровно тот молчаливый стык, на котором проект уже горел дважды: объявление разъезжается с данными,
# код не падает, числа выглядят осмысленно. Тот, кто получил ЦЕЛЫЙ кадр, говорит его ширину; всё
# остальное спрашивает. ⊙ Пересчёт даровой именно потому, что банк держит опорный шаг: ядра при
# смене масштаба НЕ ПЕРЕСТРАИВАЮТСЯ, меняется только коэффициент даунсэмпла.
# ⚠ КРОПЫ ширину НЕ объявляют (фовеальный патч, буква): у них тот же шаг пикселя, что у кадра.
RETINA_REF_W = 256                 # ширина, при которой откалиброван весь пиксельный фронт-энд
_PINNED = os.environ.get("BADDLE_RETINA_W")      # проба может ЗАКРЕПИТЬ масштаб для A/B
# ⊙⊙⊙ И ВТОРАЯ ПОЛОВИНА ГЕОМЕТРИИ ИСТОЧНИКА — та, которую из кадра ВЫВЕСТИ НЕЛЬЗЯ.
# Ширину видно в самом массиве, а УГОЛ и ВЫСОТУ ГЛАЗА — нет: один и тот же кадр 256 px может быть
# снят на 90° и на 120°, и никакая статистика пикселей их не различит. Значит их ОБЪЯВЛЯЕТ тот, кто
# камеру ставил, — ровно как ширину объявляет тот, кто получил целый кадр.
# ⚠⚠ Зачем вообще: обе входят в дальность из плоскости пола `Z = h·f/(y − y₀)`, где
# `f = W/(2·tan(FOV/2))`. Пока они молчаливы, каждый потребитель вписывает своё число, и они
# РАСХОДЯТСЯ — что и случилось: `carla_host` держит камеру на z=1.6, захват на z=1.5, а «fov 90°»
# лежит комментарием в трёх местах (`carla_host` ×2, `stereo_earned_probe`). Расхождение 1.5/1.6 —
# это 6.7% систематической ошибки дальности, то есть ровно тот сорт вранья, который потом читается
# как «метод не работает». ⊙ Значения по умолчанию — не выдумка, а то, чем снята ВСЯ media/:
# `carla_drive_route_capture` ставит `Location(x=1.4, z=1.5)` и `fov 90`.
FOV_REF_DEG = 90.0                 # угол, которым снята вся существующая media/
EYE_H_REF_M = 1.5                  # высота глаза там же (capture: Location(x=1.4, z=1.5))
_STATE = {"w": int(_PINNED) if _PINNED else RETINA_REF_W,
          "fov": FOV_REF_DEG, "eye_h": EYE_H_REF_M}


def set_retina(width: "int | float") -> float:
    """Объявить ширину ИСТОЧНИКА — зовётся тем, кто получил целый кадр. Идемпотентно и дёшево.
    Если масштаб закреплён через `BADDLE_RETINA_W`, вызов ничего не меняет (воспроизводимость A/B)."""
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


def set_optics(fov_deg: "float | None" = None, eye_h: "float | None" = None) -> None:
    """Объявить УГЛОВУЮ геометрию источника — зовётся тем, кто камеру ставил (живой хост при
    спавне, запись при открытии). Из кадра это не выводится, поэтому объявляется, а не угадывается."""
    if fov_deg and float(fov_deg) > 0:
        _STATE["fov"] = float(fov_deg)
    if eye_h and float(eye_h) > 0:
        _STATE["eye_h"] = float(eye_h)


def fov_deg() -> float:
    return float(_STATE["fov"])


def eye_h() -> float:
    """Высота глаза над плоскостью опоры, м — вторая величина в `Z = h·f/(y − y₀)`."""
    return float(_STATE["eye_h"])


def focal_px() -> float:
    """Фокус в ПИКСЕЛЯХ нынешней сетчатки: `f = W/(2·tan(FOV/2))`. Отсюда и предел стерео (`f·b`),
    и дальность из строки. ⊙ Растёт с шириной и падает с углом — потому размах поля покупается
    ценой остроты, и мерить их надо ПАРОЙ."""
    return retina_w() / (2.0 * math.tan(math.radians(fov_deg()) / 2.0))


def _gabor(theta: float, freq: float, sigma: float = 3.0, size: int = 21) -> np.ndarray:
    """Complex Gabor kernel — a carrier (cos + i·sin) under a Gaussian envelope. The V1
    simple-cell receptive field; the visual analog of the cochlea's gammatone impulse."""
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    x_t = x * np.cos(theta) + y * np.sin(theta)
    y_t = -x * np.sin(theta) + y * np.cos(theta)
    env = np.exp(-(x_t ** 2 + y_t ** 2) / (2 * sigma ** 2))
    return env * np.exp(1j * 2 * np.pi * freq * x_t)


def _resolve_device() -> str:
    """cpu | cuda. BADDLE_VISION_DEVICE overrides; else auto (cuda if a GPU torch is present).
    A cuda request with no GPU torch silently falls back to cpu — the code is device-agnostic,
    so installing a CUDA torch build later moves the bank to the 3060ti with no code change."""
    want = os.environ.get("BADDLE_VISION_DEVICE", "").strip().lower()
    if want == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class RetinalPhaseAdapter:
    """Gabor edge bank → per-(orientation × frequency) phase. The visual cochlea.

    Kernels are static, built once as a batched conv weight [2·n_channels, 1, k, k] (real block
    then imag block, flipped so conv2d's cross-correlation equals a true convolution). encode()
    is then ONE conv2d over the whole bank. Output convention mirrors the cochlear adapter:
    (n_channels,) envelope-weighted circular-mean phase per channel — which, since
    env·e^{i·arg z} ≡ z, is simply the mean complex Gabor response per channel.
    """

    def __init__(
        self,
        n_orientations: int = N_ORIENTATIONS,
        freqs: tuple[float, ...] = SPATIAL_FREQS,
        kernel_size: int = 21,
        device: "str | None" = None,
    ):
        self.n_orientations = int(n_orientations)
        # ⊙⊙⊙ БАНК ВИДИТ МИР В ОПОРНОМ ШАГЕ ПИКСЕЛЯ, А НЕ РАСТЯГИВАЕТ ЯДРО. Частота задана в циклах
        # на ПИКСЕЛЬ, поэтому на вдвое более широкой сетчатке те же числа смотрели бы на вдвое более
        # мелкую структуру. Растянуть ядро (21 → 43, sigma 3 → 6, частоты пополам) — верно в углах, но
        # стоит ВЧЕТВЕРО по площади ядра поверх вчетверо большего кадра: ~16× за проход. Уменьшить
        # ВХОД на ту же величину — математически то же самое и почти даром. `_prep` это и делает.
        # ⊙⊙ И выброшенная при этом деталь бесполезна ПО ЗАМЕРУ, а не по догадке: снятие тонкой
        # октавы не двигает объектный адрес вовсе (1.054 против 1.048 у полного банка), потому что
        # адрес — сплав силуэта ⊕ цвета ⊕ структуры ⊕ фактуры, и банк участвует ТОЛЬКО в фактуре,
        # да и та входит уточняющей (beta_t = 0.6). Разрешение объектному этажу покупает глубина и
        # число отсчётов на грань, а НЕ лестница октав.
        # ⇒ Это и есть магно ⊕ парво, сделанное правдой: банк (магно — грубо, широко) живёт на своей
        # плотности выборки, а глубина и грани (парво — тонко, деталь) на полной.
        self.freqs = tuple(freqs)
        sigma = 3.0
        self.n_channels = self.n_orientations * len(self.freqs)
        self._half = kernel_size // 2
        self.device = device or _resolve_device()
        # freq-major, then orientation — periphery (low f) and fovea (high f) in contiguous blocks.
        self._kernels = [
            _gabor(np.pi * i / self.n_orientations, f, sigma=sigma, size=kernel_size)
            for f in self.freqs
            for i in range(self.n_orientations)
        ]
        # batched conv weight: [2C, 1, k, k] — real block ⊕ imag block, flipped (::-1,::-1) so
        # F.conv2d (cross-correlation) equals ndimage.convolve (true convolution).
        ker = np.stack([k.real for k in self._kernels] + [k.imag for k in self._kernels])
        ker = np.ascontiguousarray(ker[:, ::-1, ::-1])
        self._kt = torch.from_numpy(ker).unsqueeze(1).double().to(self.device)

    # ------------------------------------------------------------------ helpers
    def _prep(self, image: Optional[np.ndarray]) -> "np.ndarray | None":
        """Luminance + z-norm (like the cochlear path). None for flat / empty (a silent channel)."""
        if image is None:
            return None
        img = np.asarray(image, dtype=np.float64)
        if img.ndim == 3:                       # colour → luminance (V1 edges are achromatic)
            img = img.mean(axis=2)
        if img.ndim != 2 or img.size == 0:
            return None
        # ⊙ К ОПОРНОМУ ШАГУ ПИКСЕЛЯ — не «к ширине 256»: вход бывает и целым кадром, и фовеальным
        # кропом, и патчем буквы, а окно у всех одно и то же — сетчатка. Уменьшение ровно на
        # ⊙⊙⊙⊙ ДВЕ ПЛОТНОСТИ ВЫБОРКИ — И ЭТО НАСТОЯЩАЯ ФОВЕЯ, а не доля кадра.
        # У сетчатки рецепторы в фовее плотные, на периферии редкие. Значит один и тот же банк должен
        # читать ПОЛЕ разрежённо (периферия: угловой масштаб держится, лишние пиксели не нужны — октавы
        # адрес не несут), а ФОВЕАЛЬНЫЙ ПАТЧ — на ПОЛНОЙ плотности источника, и тогда он видит вдвое
        # более тонкую угловую структуру, чем поле. Это и есть та «тонкая октава», которая ГЛОБАЛЬНО
        # не покупала ничего (замер 07-29: 1.048 против 1.054 — потому что адрес считается по маскам
        # ВСЕГО ПОЛЯ, то есть периферийно): у сетчатки она существует ТОЛЬКО В ФОВЕЕ, где и живут
        # буквы, глифы, трекинг и рисование.
        # ⊙ Правило ВЫВЕДЕНО, а не помечено флагом: чем МЕНЬШЕ окно, тем плотнее выборка — маленькое
        # окно у точки взгляда и есть фовея, весь кадр есть поле. Флаг на вызовах однажды забыли бы, и
        # это снова был бы молчаливый стык; форма входа же лжёт не может.
        s = scale()
        if s > 1.0 and img.shape[1] >= 0.75 * retina_w() and min(img.shape) > 2 * s:
            img = zoom(img, 1.0 / s, order=1)
        std = float(img.std())
        if std < 1e-9:                          # flat field — nothing to see
            return None
        return (img - img.mean()) / std

    def _bank(self, img: np.ndarray) -> "torch.Tensor":
        """One batched conv2d of the whole Gabor bank → [2C, H, W] real responses (real block ⊕
        imag block). symmetric pad == ndimage 'reflect' (edge-repeating), so identical to the
        spatial path. Stays on `self.device` — the caller reduces then pulls to numpy once."""
        imgp = np.pad(img, self._half, mode="symmetric")
        it = torch.from_numpy(np.ascontiguousarray(imgp))[None, None].to(self.device)
        return F.conv2d(it, self._kt)[0]        # [2C, H, W]

    # ------------------------------------------------------------------ encode
    def encode_complex(self, image: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) complex — the mean Gabor response per channel (env·e^{i·φ} ≡ resp, so the
        envelope-weighted circular mean is just the complex mean). Magnitude = how strongly that
        orientation/scale fired; phase = the line's position in cycle terms. Quiet channels ≈ 0 so
        similarity metrics discount them — exactly like the cochlear path."""
        img = self._prep(image)
        if img is None:
            return np.zeros(self.n_channels, dtype=np.complex128)
        r = self._bank(img)                                 # [2C, H, W]
        m = r.reshape(2 * self.n_channels, -1).mean(1).cpu().numpy()
        return m[:self.n_channels] + 1j * m[self.n_channels:]

    def encode(self, image: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) phases ∈ [0, 2π) — the cortical-input form (CochlearPhaseAdapter parity).
        Per-channel circular-mean phase, validated to separate orientations in vision_resonance_probe.
        Flat / empty → zeros (a silent channel)."""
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
        r = self._bank(img)                                 # [2C, H, W]
        # per-patch mean over a grid×grid tiling — one adaptive-pool instead of a grid² python loop of means
        # (removes ~4k tiny torch means/frame). Patch bounds match ceil-vs-floor at the edge, so it's ≈ the
        # old linspace tiling; probe-checked to keep recognition identical.
        pooled = F.adaptive_avg_pool2d(r.unsqueeze(0), (grid, grid))[0]   # [2C, grid, grid]
        rr, ri = pooled[:self.n_channels], pooled[self.n_channels:]
        comp = (rr + 1j * ri).cpu().numpy()                 # [C, grid, grid] → c·grid² + i·grid + j order
        return comp.reshape(-1)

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
        r = self._bank(img)                                  # [2C, H, W] — the expensive part, once
        m = r.reshape(2 * self.n_channels, -1).mean(1).cpu().numpy()
        glob = m[:self.n_channels] + 1j * m[self.n_channels:]
        pooled = F.adaptive_avg_pool2d(r.unsqueeze(0), (grid, grid))[0]
        rr, ri = pooled[:self.n_channels], pooled[self.n_channels:]
        return glob, (rr + 1j * ri).cpu().numpy().reshape(-1)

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
        up_r = np.stack([zoom(c[ch].real, (h / grid, w / grid), order=1) for ch in range(self.n_channels)])
        up_i = np.stack([zoom(c[ch].imag, (h / grid, w / grid), order=1) for ch in range(self.n_channels)])
        H = self._half
        ur = torch.from_numpy(np.pad(up_r, ((0, 0), (H, H), (H, H)), mode="symmetric"))[None].to(self.device)
        ui = torch.from_numpy(np.pad(up_i, ((0, 0), (H, H), (H, H)), mode="symmetric"))[None].to(self.device)
        wr, wi = self._kt[:self.n_channels], self._kt[self.n_channels:]   # per-channel kernels (flipped)
        cr = F.conv2d(ur, wr, groups=self.n_channels)[0]   # [C, h, w] — each channel with its own kernel
        ci = F.conv2d(ui, wi, groups=self.n_channels)[0]
        out = (cr - ci).sum(0).cpu().numpy()               # sum channels → silhouette
        lo, hi = np.percentile(out, 2), np.percentile(out, 98)
        out = np.clip((out - lo) / (hi - lo + 1e-9), 0, 1)
        return (255 * out).astype(np.uint8)
