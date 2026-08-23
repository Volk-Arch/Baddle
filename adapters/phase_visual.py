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
# ⚠⚠⚠ И ЭТО УМОЛЧАНИЕ ЗАПИСИ, А НЕ КОНСТАНТА ПРОЕКТА. Три числа ниже — геометрия `media/`, и живой
# источник ОБЯЗАН объявить свою: у MetaDrive разнос глаз 64 мм и он приезжает контрактом
# (`depth_law` → `set_optics` в `process/video`), у физической пары он ВЫВЕДЕН из |T| (63.9 мм,
# `stereo_camera`), у записи CARLA — 0.12 (`CAP_BASELINE`). Пока умолчание молчаливо переживало
# живой путь, орган строил вергенцию по 0.12, а мир снимал пару своим числом: мерено
# `stereo_baseline_probe` — ошибка диспаритета 4.16 px при истине 5.19 против 0.75 при согласии.
FOV_REF_DEG = 90.0                 # угол, которым снята вся существующая media/
EYE_H_REF_M = 1.5                  # высота глаза там же (capture: Location(x=1.4, z=1.5))
BASELINE_REF_M = 0.12              # разнос глаз там же (`CAP_BASELINE`)
_STATE = {"w": int(_PINNED) if _PINNED else RETINA_REF_W,
          "fov": FOV_REF_DEG, "eye_h": EYE_H_REF_M, "baseline": BASELINE_REF_M}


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
    """RGB → серый. Это `a.mean(2)`, БИТ В БИТ — но не редукцией по оси.

    ⊙ Место — ЗДЕСЬ, а не в видеопотоке: яркость есть КАНАЛ СЕТЧАТКИ, наравне с полем и
    цветооппонентностью, и жить она должна там же, где объявлен опорный шаг.
    ⊙⊙⊙⊙ Величина, которой живёт этот перевод, — не «сколько байт», а СКОЛЬКО РЕДУКЦИЙ. `mean(2)`
    сводит ось ИЗ ТРЁХ элементов, то есть при 1024×576 это не один проход по 1.7 млн отсчётов, а
    590 тысяч микро-редукций по три: 6.0 мс против 2.3 у той же суммы, написанной проходами, —
    а dtype не меняет тут НИЧЕГО (float32 5.9 против float64 6.3).
    ⊙ Совпадение ТОЧНОЕ, а не «в пределах эпсилон»: у mean по трём элементам редукция
    последовательна, поэтому (a+b+c)/3 воспроизводит её дословно. Проверено на uint8 · int8 ·
    int32 · float32 · float64 — на всех пяти `np.array_equal` истинно.
    ⚠ Целые нельзя складывать в своём типе: три канала uint8 его переполнят.
    ⚠ 2D возвращается КАК ЕСТЬ — у вызывающих свои else-ветки, и они не всегда одинаковы."""
    a = np.asarray(a)
    if a.ndim != 3:
        return a
    if a.dtype == np.uint8:                          # единственный целый вход, что тут бывает
        a = a.astype(np.uint16)
    elif a.dtype.kind != "f":
        a = a.astype(float)                          # как это делает и сам `mean` внутри
    return (a[..., 0] + a[..., 1] + a[..., 2]) / 3


class Look:
    """ОДИН ВЗГЛЯД — кадр и его каналы, каждый посчитан ПО РАЗУ и удержан.

    ⊙⊙⊙⊙ ЗАЧЕМ ИМЕННО ТАК (Игорь 08-01): «с двух глаз идёт КАРТИНКА, не десять захватов каждый
    раз». Сетчатка не отдаёт сырое изображение каждой зрительной области: она один раз считает
    небольшой набор параллельных каналов, и всё, что выше, читает ИХ. Никакая V4 не фотографирует
    мир заново. У нас же потребители ходили за сырым кадром каждый свой раз, и повтор гасили ДВА
    самодельных мемо в разных файлах — то есть два отдельных места, где можно протухнуть или
    разъехаться между тонким потоком и парво-воркером.
    ⚠ Мерено (`retina_census_probe`), чтобы не выдать желаемое: РАЗНЫХ преобразований в органе 17,
    и каждое исполняется раз за тик — состав скупой. Лишних исполнений 15%, и все в «сером», у
    которого памяти не было. ⇒ держатель это НЕ приём экономии (на 15% его бы и не строили),
    а возврат к устройству: один вход → набор каналов → все читают их.

    Каналы:
      `src`      — источник как пришёл (полная плотность): фовея, чтение, грани предмета;
      `field`    — выборка в ОПОРНУЮ сетку: всё, чья величина угловая;
      `grey`     — яркость ПОЛЯ (магно: движение, надвигание, эгодвижение, внимание);
      `grey_src` — яркость ИСТОЧНИКА (фовеальный кроп и чтение — там нужна деталь).
    ⊙ Ленивы намеренно: тонкий тик не платит за то, чего не спросил.

    ⊙⊙⊙⊙ ВТОРОЙ СЛОЙ: ДВЕРЬ К ИСТОЧНИКУ ОДНА И ИМЕНОВАННАЯ. Гейт `vision_scaling_probe` ловит
    нарушителя по ОТНОШЕНИЮ ВРЕМЁН — а это вывод, не факт: он шумит на границе и молчит про орган,
    который читает источник ДЁШЕВО. Здесь же читатель объявляет себя САМИМ ДОСТУПОМ: `.src` и
    `.grey_src` — единственные двери на полную плотность, и обе умеют сказать, кто вошёл
    (`watch_source`). Цена, когда никто не смотрит, — одна проверка `is None` на обращение.
    ⇒ «кто читает источник» перестаёт быть догадкой по профилю и становится СПИСКОМ ИМЁН."""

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
#: Ставится ПРОБОЙ (`watch_source`), чтобы «кто читает источник» был списком имён, а не догадкой.
_SRC_WATCH = None


def watch_source(fn):
    """Поставить (или снять, передав None) наблюдателя за `.src` / `.grey_src`. Возвращает прежнего."""
    global _SRC_WATCH
    prev, _SRC_WATCH = _SRC_WATCH, fn
    return prev


_LOOKS: list = []                                  # последние взгляды: [(кадр, Look), …], до четырёх


def look(frame) -> "Look | None":
    """Взгляд на этот кадр — тот же объект при том же кадре.

    ⊙ Память по ТОЖДЕСТВУ кадра (не по адресу и не по хешу содержимого) и на ЧЕТЫРЕ — потому что
    спрашивают парами: надвигание про прошлый и текущий, стерео про левый и правый.
    ⚠ БЕЗОПАСНО ПРИ ДВУХ ПОТОКАХ: ключ по тождеству не может совпасть у разных кадров, а запись —
    одно присваивание в список. Гонка стоит промаха по кешу, а не неверного ответа."""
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
    """ВЫБОРКА в ОПОРНУЮ сетку — сама физика. ОДНА на кадр, на всех угловых потребителей.

    ⊙⊙⊙⊙ ЗАЧЕМ. Закон опорного шага был объявлен (`RETINA_REF_W`), но конвейер его не принял:
    до него каждый орган сам ходил за ПОЛНЫМ кадром. Мерено (`scripts/vision_scaling_probe.py`)
    при росте стороны вчетверо: толстый тик 147 → 682 мс, и 81% прироста — в местах с отношением
    ≥8, то есть читающих плотность ИСТОЧНИКА вместо своей. Показательна пара: `_object_parts`,
    который читает ФОВЕЮ, вырос в 2.1 раза, а всё, что читает КАДР, — в 12-30.
    ⇒ Плотность выбирается ОДИН раз, здесь. Дальше угловое живёт в этой сетке, а на полную
    плотность возвращается только фовеальный кроп — то самое правило, что уже сформулировано в
    `_prep_raw`: «чем МЕНЬШЕ окно, тем плотнее выборка».

    ⊙ Способ — AREA-MEAN, и он не выбран, а взят у того, кто уже его объявил: `carla_host._to_retina`
    («the camera's optics; the retina STAYS 256×144»). Живой хост так и отдаёт кадр; в процессе
    этого не делалось. Билинейное здесь врало бы по контрасту (аргумент снятого `_area_mean`).
    ⚠ Прежняя форма (`reshape.mean((1,3))`) — редукция по ДВУМ несмежным осям, 10.9 мс при 1024.
    Та же величина на GPU из uint8 — 0.68 мс, и ТОЧНО ТА ЖЕ: среднее шестнадцати целых ≤ 4080
    представимо во float32 без потери (мерено max|Δ| = 0 против float64-эталона).

    ⚠ Порог входа тот же, что у `_prep_raw`: понижается только ЦЕЛЫЙ КАДР. Фовеальный кроп, патч
    буквы, маленькое окно проходят как есть — форма входа лжёт не может, а флаг однажды забыли бы.
    ⊙ Память по ТОЖДЕСТВУ кадра (не по адресу и не по хешу) и на ЧЕТЫРЕ — потому что спрашивают
    парами: `_looming` про прошлый и текущий, стерео про левый и правый."""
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
    # ⊗⊗⊗⊗ «НЕ ПРИСЛАЛ» И «ПРИСЛАЛ НЕГОДНОЕ» РАЗВЕДЕНЫ 08-24. Здесь стояло `if x and x > 0`, и оно
    # смешивало два разных случая в один тихий исход: `None` (источник об этой величине не говорит —
    # законно, у кольца CARLA в законе только угол и темп) и `0`/отрицательное (источник сказал
    # ЧУШЬ). Второе молча оставляло СТАРОЕ значение, то есть зеркало продолжало жить прошлым
    # объявлением и выглядело здоровым. Умолчание не молчит — оно возвращает число, и держать
    # его в СЕТТЕРЕ ничем не лучше, чем в геттере.
    # ⊙ Мерено 08-24: зеркало и закон не расходятся НИ РАЗУ (0 из 16 кадров по всем четырём
    #   величинам, и на тонких тиках тоже) ⇒ путь исправен, и правка закрывает его латентную ветвь.
    if fov_deg is not None:
        _STATE["fov"] = float(fov_deg)
    if eye_h is not None:
        _STATE["eye_h"] = float(eye_h)
    if baseline is not None:
        _STATE["baseline"] = float(baseline)
    # ⊗⊗⊗⊗ ГОРИЗОНТ — ЧЕТВЁРТАЯ ВЕЛИЧИНА ТОЙ ЖЕ ГЕОМЕТРИИ, и её отсутствие здесь стоило тракту
    # глубины кривой плоскости пола: `d = b·(y − y₀)/h` строилась с `y₀` посередине кадра, то есть
    # с допущением «камера смотрит горизонтально». Верно для CARLA, ложно для MetaDrive (взгляд вниз
    # на 5°, горизонт на 0.392 ⇒ промах 62 строки из 576). Из кадра это не выводится — объявляет тот,
    # кто ставил камеру, ровно как угол, высоту и разнос.
    if horizon_frac is not None:
        _STATE["horizon_frac"] = float(horizon_frac)


def horizon_frac() -> float:
    """Доля высоты кадра, на которой лежит горизонт. ⊙ Доля, а не строка: величина переживает
    передискретизацию, как и угол.

    ⊗⊗⊗⊗ УМОЛЧАНИЕ 0.5 СНЯТО 08-24, И ЕГО ОПРАВДАНИЕ БЫЛО ЛОЖЬЮ. Здесь стояло «оно честно ровно
    для того источника, который своего горизонта не объявил» — но источник, не объявивший горизонта,
    не смотрит горизонтально, он смотрит НЕИЗВЕСТНО КУДА. Умолчание не молчит, оно ВОЗВРАЩАЕТ ЧИСЛО,
    и это число едет в приор пола, от которого фаза меряет остаток. Соседка `baseline()` была строгой
    с самого начала — расходиться двум величинам одной геометрии было нечем, кроме привычки."""
    return float(_STATE["horizon_frac"])


def baseline() -> float:
    """Разнос глаз, м — третья величина геометрии источника. Предел стерео это `f·b`, а диспаритет
    ПЛОСКОСТИ ПОЛА — `b·(y−y₀)/h`, где фокус сокращается вовсе."""
    return float(_STATE["baseline"])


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


def box_filter(x, size):
    """Скользящее среднее по квадратному окну — то же, что `scipy.ndimage.uniform_filter`, но одним
    батчем на устройстве банка (ориентации идут осью тензора, а не восемью проходами по CPU).

    Две детали scipy воспроизведены дословно, иначе карта разойдётся ровно на границе — там, где и
    живёт когерентность, ради которой окно берётся:
      · при ЧЁТНОМ размере окно несимметрично, `[i−size//2 … i−size//2+size−1]`;
      · край отражается ВМЕСТЕ с крайним отсчётом (`mode='reflect'`, а не «зеркало» без него).
    Считается префиксной суммой — тем же приёмом, каким scipy считает внутри, так что расходиться
    остаётся только порядку сложения.

    ⊙ Одинарной точности окно НЕ БОИТСЯ, хотя на вид должно бы: префиксная сумма вычитает два почти
    равных числа, и катастрофическое сокращение здесь ожидалось. Померено — 9.2e-08 против scipy,
    ровно эпсилон float32, и свёртка без всякого вычитания даёт те же 7.3e-08. Сокращения нет,
    потому что окно короткое относительно разброса входа."""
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
        # ⊙⊙⊙ ДОБРОТНОСТЬ — 2 ЦИКЛА ПОД ОГИБАЮЩЕЙ, и это НАЗВАНО БИОЛОГИЕЙ ДО ЗАМЕРА: полоса
        # простой клетки V1 ~1.4 октавы, что и есть 1.5-2 цикла. Развёртка подтвердила независимо:
        #   σ (Q)   буква чужой кегль   адрес   «где я»   горизонты   рисование
        #   1.0            76%          1.024    0.3 м      до 80        75%
        #   2.0            89%          1.004    0.2 м      до 160       75%
        #   3.0            76%          0.982    0.2 м      до 160       25%
        # ⚠ Три цикла — МОЁ унаследованное число: столько случайно оказалось у старой тонкой
        # октавы, и, убирая артефакт, я зафиксировал его же как норму. Банк вышел слишком
        # узкополосным, локализация пропала, рисование упало до 25%. И связное объяснение («анализ
        # масштабов и карта краёв несовместимы по соотношению неопределённости, руке нужен свой
        # набор») ЛЕЧИЛО СИМПТОМ и давало 75% — то есть работало, будучи неверным.
        sigma = float(os.environ.get("BADDLE_GABOR_SIGMA", 2.0))
        self.n_channels = self.n_orientations * len(self.freqs)
        self._half = kernel_size // 2
        self.device = device or _resolve_device()
        # ⊙⊙⊙ ПОСТОЯННАЯ ДОБРОТНОСТЬ — октава это ПЛОТНОСТЬ ВХОДА, а не другое ядро.
        # Прежде `sigma = 3.0` стояла одна на все октавы, то есть под огибающей умещалось РАЗНОЕ
        # число циклов: 3.0 на тонкой (f=0.25, длина волны 4 px) и 0.6 на грубой (f=0.05, волна
        # 20 px при огибающей 4σ = 12 px). Полциклa под огибающей — это не полосовой фильтр, а
        # пятно: ФАЗЫ у него нет, и грубая октава её не несла вовсе.
        # ⊙⊙ Что делает это не правкой под задачу, а исправлением НЕСОГЛАСОВАННОСТИ: слуховой банк
        # того же субстрата (`phase_cochlear`) УЖЕ постоянной добротности — гаммaтоны по ERB, где
        # ширина растёт вместе с частотой. Две «кохлеи» были построены по разным законам, и
        # зрительная по неверному. Теперь у обеих один: относительная полоса постоянна.
        # ⇒ Одна форма ядра на ориентацию, вход уменьшается в `_ref_f/f` раз. Тогда σ·f = const по
        # построению, ядер становится 8 вместо 24, а грубые октавы считаются на в 6.25 и 25 раз
        # меньшем числе пикселей — суммарно ДЕШЕВЛЕ прежнего, а не дороже.
        # ⚠ Растягивать ядра под ту же цель мерено и отвергнуто: ~16× за проход (вчетверо пикселей
        # × вчетверо площадь ядра). Уменьшать вход — математически то же самое и почти даром.
        # ⊙ Тонкая октава (опорная) остаётся БИТ В БИТ прежней — на ней k=1, вход не трогается.
        self._ref_f = max(self.freqs)
        self._oct_k = tuple(self._ref_f / f for f in self.freqs)     # во сколько грубее вход
        self._kernels = [
            _gabor(np.pi * i / self.n_orientations, self._ref_f, sigma=sigma, size=kernel_size)
            for i in range(self.n_orientations)
        ]
        # batched conv weight: [2·n_or, 1, k, k] — real block ⊕ imag block, flipped (::-1,::-1) so
        # F.conv2d (cross-correlation) equals ndimage.convolve (true convolution).
        ker = np.stack([k.real for k in self._kernels] + [k.imag for k in self._kernels])
        ker = np.ascontiguousarray(ker[:, ::-1, ::-1])
        # ⊙⊙⊙ СВЁРТКА В float32 — измерено, а не выбрано. Банк — доминирующая цена глаза, и он
        # платил её за точность, которой не пользуется: на потребительской карте FP64 идёт в 32
        # раза медленнее, и та же свёртка стоит 63.2 мс против 0.9 мс. Причём в FP64 путь упирается
        # не в число каналов (48 против 16 — 63.6 и 63.2 мс, то есть всё равно), поэтому никакая
        # экономия каналов там не видна вовсе.
        # ⚠ Согласие проверено, а не предположено: cos с прежним float64 = 1.0000000000 на шуме,
        # решётке и патче буквы; максимум |Δφ| = 3.6e-3 рад, и тот на МОЛЧАЩЕМ канале. Косинус —
        # ровно та величина, которой меряют все потребители. Наружу отдаётся double, чтобы ничего
        # ниже по течению не заметило разницы в типе.
        self._kt = torch.from_numpy(ker).unsqueeze(1).float().to(self.device)

    # ------------------------------------------------------------------ helpers
    def _prep(self, image: Optional[np.ndarray]) -> "np.ndarray | None":
        """КАСКАД: один кадр — одна подготовка. Тонкая обёртка над `_prep_raw` (вся физика там).

        ⊙⊙ Зачем. Полный кадр входил во фронт-энд ТРИЖДЫ за толстый тик — `learned_semantic` дважды
        (снято отдельно) и `runtime_sensors` — и все три несли ИДЕНТИЧНУЮ яркость (max|Δ| 0.000e+00
        попарно) через экземпляры адаптера с полностью совпадающей настройкой. Потребители не
        читают общий выход, а заходят с сырого кадра каждый свой раз.
        ⊙ Ключ — ТОЖДЕСТВО объекта. Не адрес буфера (переиспользуется после сборки мусора) и не хеш
        содержимого (эвристика, которая однажды молча отдаст чужое). Ссылка на кадр держится здесь,
        поэтому подменить его под тем же тождеством нельзя.
        ⚠ И это БЕЗОПАСНО ПРИ ДВУХ ПОТОКАХ (`FreeRun` крутит тонкий сэмплер и парво-воркер): ключ
        по тождеству не может совпасть у разных кадров, а запись — одно присваивание кортежа. Гонка
        стоит промаха по кешу, а не неверного ответа."""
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
            # ⊙ То же, что `video._grey`, и БИТ В БИТ: `mean(axis=2)` сводит ось ИЗ ТРЁХ, то есть
            # при 1024 это 590 тыс. микро-редукций, 6 мс против 2.3. Выражение стоит здесь, а не
            # вызовом: `_grey` живёт в `process`, и импорт его в адаптер был бы инверсией слоёв.
            img = (img[..., 0] + img[..., 1] + img[..., 2]) / 3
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
        # ⊙окно ЗАМЕРА (`BADDLE_BANK_FULL=1`) — отдать банку ПОЛНУЮ плотность источника. Здесь она
        # правит УЗНАВАНИЕ (грани, фактура, место), но НЕ ГЛУБИНУ: стерео через `_prep_raw` не
        # ходит вовсе — у `_phase_field` своё уменьшение блочным средним, и его ручка
        # `BADDLE_STEREO_K`.
        # ⚠⚠ 08-19 Я СПРОСИЛ ЕЮ ПРО ГЛУБИНУ И ПРОЧЁЛ «НЕ СДВИНУЛОСЬ» КАК ОТВЕТ. Числа совпали до
        # сотых, потому что участок не исполнялся, а не потому, что эффекта нет: зелёный гейт над
        # неработающим кодом. Совпадение до последней цифры есть признак НЕ ИЗМЕРЕНО, а не «нет
        # разницы» — правило дома, на котором я же и оступился.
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
        # ⚠ ПОРОГ ВЫВЕДЕН ИЗ ЯДРА, не выбран: две длины волны (`2/_ref_f`) должны уместиться во
        # входе, иначе отклик — артефакт краевого заполнения, а не сигнал. Мерено на патче буквы
        # 16×16: без порога грубая октава давала САМЫЙ ГРОМКИЙ отклик (0.846 против 0.127 у
        # тонкой) на поле 3×3, целиком составленном из отражённых краёв.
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
        """One octave pooled to the retinotopic grid → (n_or, grid, grid). The grid is the SAME
        for every octave, so a coarse octave contributes fewer samples per cell — which is what
        being coarse means, not a defect to correct."""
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
        # ⊙⊙⊙ ДИВИЗИВНАЯ НОРМИРОВКА ПО ОКТАВАМ — а не второй банк.
        # При постоянной добротности грубая октава интегрирует БОЛЬШЕ пикселей, поэтому её энергия
        # выше ПО ПОСТРОЕНИЮ. Кто складывает октавы сырыми, тот отдаёт грубой перевес и топит
        # деталь. Прежде все три имели одну огибающую, и сумма была сбалансирована СЛУЧАЙНО —
        # то есть баланс держался на том, что банк не был лестницей масштабов.
        # ⇒ Каждая октава делится на собственную энергию, и складываются РАВНЫЕ голоса. То же
        # лекарство, что у фактуры и у букв (`vision-channel` §2septies), и та же болезнь.
        n_or = self.n_orientations
        E = None
        for r in self._bank_octaves_memo(img):
            if r is None:
                continue
            # ⊗⊗⊗ «ПРОПУСТИТЬ РУКУ ЧЕРЕЗ КОНТУРНЫЙ ЭТАЖ» — ПОСТРОЕНО И ОТВЕРГНУТО ЗАМЕРОМ (08-02),
            # хотя этого прямо просил план в `vision-channel` §13. Три варианта, все ХУЖЕ эталона
            # 75%: интеграция ⊕ утоньшение — 6%, интеграция с максимумом по ориентациям — 50%,
            # интеграция с прежним сложением — 56%.
            # ⊙ Механизм виден в промахах (Б→С, П→Г, К→Б): интеграция вдоль ориентации сглаживает
            # поле ВДОЛЬ штриха и тем размывает СТЫКИ, а буквы различаются именно стыками.
            # Непрерывность и стык — противоположные требования, и рука живёт вторым.
            # ⇒ Просадка рисования 88 → 75% контурным этажом НЕ лечится; лекарство другое.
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
        # аккумулятор во float64 был чистым апкастом — заявлял точность, которой во входе нет.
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
        # per-patch mean over a grid×grid tiling — one adaptive-pool instead of a grid² python loop of means
        # (removes ~4k tiny torch means/frame). Patch bounds match ceil-vs-floor at the edge, so it's ≈ the
        # old linspace tiling; probe-checked to keep recognition identical. Pooled PER OCTAVE now, each at
        # its own sampling, then stacked freq-major — the vector's shape and order are unchanged.
        comp = np.concatenate([self._oct_grid(r, grid) for r in self._bank_octaves_memo(img)])
        return comp.reshape(-1)                             # [C, grid, grid] → c·grid² + i·grid + j order

    def encode_cells(self, image: Optional[np.ndarray], edges_y, edges_x) -> np.ndarray:
        """(n_channels, ny, nx) complex — то же, что `encode_local`, но пулинг идёт в ЗАДАННЫЕ
        КОРОБКИ, а не в равномерную решётку кадра.

        ⭐⭐ ТРЕТЬЕЙ СЕТКИ НЕ НУЖНО. Энергия V1 жила на равномерной G×G по кадру, и всякий, кто её
        читал с угловой маской, вынужден был переводить свои клетки в её (`_g_cells`). Между тем
        коробки сетчатки уже объявлены — это и есть её клетки, — и банк умеет пулить в любые: у
        `adaptive_avg_pool2d` бокс тоже переменный, просто равномерный. Здесь он берётся у углов.
        ⊙ И ЭТО НЕ ЭКОНОМИЯ, А ФИЗИКА: у V1 рецептивное поле растёт с эксцентриситетом, а наш шаг
        углов уже растёт по `(1+e)` ⇒ пулинг в клетку И ЕСТЬ интеграция по рецептивному полю. У
        коры окно сбора V2 тогда постоянно В КЛЕТКАХ (Freeman & Simoncelli 2011) — и постоянное
        число клеток само даёт растущее окно в градусах.
        ⊙ Коробки приходят ГРАНИЦАМИ В ПИКСЕЛЯХ (ny+1 и nx+1 чисел), потому что углы объявляет не
        этот файл: банк лишь усредняет то, что ему очертили. Ни одна коробка не бывает уже пикселя
        — в фовее шаг углов равен пикселю по построению, и пустая коробка отдала бы ноль там, где
        измерение есть.
        ⊗ Октавы считаются на СВОЕЙ плотности (грубая — мельче), поэтому границы масштабируются к
        каждой: пропорция та же, а перевод один и тот же на все каналы."""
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
        # ⊙ ПРОЕКЦИЯ ПО ОКТАВАМ, каждая в СВОЁМ масштабе — теперь ядро одно на ориентацию, а октава
        # это плотность. Проецировать все каналы одним ядром на полном разрешении значило бы
        # озвучить грубую октаву как тонкую: силуэт вышел бы резче, чем субстрат на самом деле помнит.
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
