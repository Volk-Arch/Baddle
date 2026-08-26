"""object_carrier — ЧЕГО СТОИТ КЛЯКСА: замкнут ли контур, из чего маска и что она делает с ГРАНЯМИ.

⊙⊙ Зачем ещё одна проба поверх `object_truth`. Та мерит НОСИТЕЛЬ (IoU маски с вещью) и уже сказала
своё: маска в 12.63 раза больше вещи. Но объект у нас — НЕ маска: это адрес из четырёх граней
(форма ⊕ цвет ⊕ структура ⊕ фактура), сравниваемых порознь своими точностями, и `vision-channel` §13
прямо запрещает судить этаж совпадением масок. Оба утверждения верны и не спорят — они про разное:
маска не есть объект, но ВСЕ ЧЕТЫРЕ грани измеряются ПО НЕЙ (`_shape_signature(m)`, `_mask_chroma`,
`_object_structure`, `_object_texture`). Раздутая маска даёт честный адрес КЛЯКСЫ.
⇒ Здесь спрашивается то, чего не спрашивал никто: сколько объектный этаж ПЛАТИТ за носитель, в тех
единицах, которыми он живёт сам (различимость адреса), а не в единицах наблюдателя (IoU).

И вместе с этим — два вопроса, без которых лечение выбирается вслепую:

## ПРЕ-РЕГИСТРАЦИЯ (как читать, решено ДО прогона)

  ① ПОКРЫТИЕ ГРАНИЦЫ — доля пикселей ИСТИННОГО контура вещи, где субстратная `_feature_edge` даёт
     край (допуск 1 px: край тонкий, утоньшение сдвигает его на пиксель).
     ⚠ Само по себе число не значит НИЧЕГО без прибора о приборе, поэтому рядом считаются два
     контроля: плотность края по кадру (сколько покрыл бы ЛЮБОЙ контур) и покрытие той же вещи,
     СДВИНУТОЙ в сторону (та же форма, чужое место).
     · покрытие ≥ 0.8 и заметно выше сдвинутого ⇒ контур ЕСТЬ, болезнь в утечке заливки;
     · покрытие ≤ 0.5 ⇒ края нет там, где вещь кончается — никакой резонанс границы этого не
       вернёт, вопрос к источникам и порогу;
     · покрытие ≈ сдвинутому ⇒ край покрывает всё подряд, и «замыкание» бессмысленно.
     Плюс дыры: непокрытые пиксели границы группируются в связные куски — их число и длина говорят,
     чинится ли это локально (много коротких) или граница отсутствует целыми сторонами (мало длинных).

  ② СОСТАВ МАСКИ — во что превращены 12.6× : сколько РАЗНЫХ эталонных вещей накрыто одной маской,
     какая доля её площади это сама вещь, и на что уходит остаток (топ-классы семантики + доля выше
     линии горизонта органа). Таблицы имён классов НЕ ЗАВОДИТСЯ (у каждой версии CARLA своя, разъедется
     молча) — классы печатаются номерами, разделение идёт функционально.
     · в маске >1 эталонной вещи ⇒ слипание ВЕЩЕЙ, лечится границей;
     · в маске одна вещь и остаток ⇒ это не слипание, а провал вето пола / фона.

  ③ ЦЕНА ДЛЯ ГРАНЕЙ — главный вопрос. Четыре грани считаются на РАЗНЫХ НОСИТЕЛЯХ одним и тем же
     продакшенным кодом: попиксельная маска субстрата · её ПРЯМОУГОЛЬНИК · истинная маска вещи ·
     её ПРЯМОУГОЛЬНИК. Дальше — та же величина, которой живёт `object_vitals`:
     адрес той же вещи в соседнем кадре против адреса чужой. Разность ветвей и есть цена.
     ⊙⊙ Зачем прямоугольник. У человека попиксельной сегментации НЕТ — есть фигура-фон и внимание
     к области; а грани и так наполовину живут на кропе (`_mask_chroma`, `_object_texture` берут
     bbox). Если прямоугольник истинной вещи держится близко к её точной маске, то попиксельная
     точность объектному этажу не нужна ВОВСЕ — нужна правильная ОБЛАСТЬ, и чинить надо не контур.
     Если же он проваливается к уровню кляксы, то носитель обязан быть попиксельным, и вопрос
     возвращается к границе.
     · различимость на истине заметно ВЫШЕ ⇒ соответствие вещи покупает узнавание, и развилка
       «удерживать или соответствовать» решается замером, а не вкусом;
     · равна или ниже ⇒ носитель объектному этажу не мешает, и чинить надо не его.
     ⚠ «Та же вещь» берётся у ЭТАЛОНА (та же связная область класса в следующем кадре, по максимуму
     перекрытия) — это геометрия разметки, не признак субстрата. Круга нет, и главное: обе ветви
     судятся ОДНИМ инструментом, поэтому смещение прибора сокращается в их РАЗНОСТИ.
     ⚠ Адрес есть остаток против бегущего среднего (0.98/0.02, как в `see_object`) — у каждой ветви
     свой поток, иначе сравнивались бы вещи с разной историей.

⚠⚠ ГЛУБИНА — ЧЬЯ (`DEPTH_OP=organ`, та же ручка, что у `object_persistence` / `facet_resolution`).
Умолчание — ДАРОВАЯ глубина рендера, и на ней вывод о том, какой источник несёт границу, читать
НЕЛЬЗЯ: у настоящей камеры её не бывает. Заработанная берётся у ОРГАНА (`_earned_disparity`: фаза
габоров ⊕ плоскость пола, сложенные точностями) из той же стереопары, что писал захват.
⚠ Сегментация зовётся продакшеном (`_segment_objects` С КАДРОМ — иначе граница не инвариантна к
признаку).
⊘ Эталонная вещь = связная область одного КЛАССА (экземплярная камера роняет CARLA 0.10), поэтому
две соседние машины одного класса тут ОДНА вещь. Ограничение названо, а не спрятано.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth .venv/Scripts/python.exe scripts/object_carrier_probe.py
     CR_N=…  кадров (умолчание 60) · CR_TOP=…  вещей на кадр для ③ (умолчание 3)
     DEPTH_OP=organ  глубина ОТ СТЕРЕОПАРЫ (нужен `frames_right.npy` в записи)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from scipy.ndimage import label, binary_dilation, binary_erosion  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

# ⊙ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН: с 08-13 «что тут пол» спрашивает `figure`, а ожидаемый ход есть
# ГЕОМЕТРИЯ КАМЕРЫ. Без него у органа нет вопроса и он молчит — на этом сутки стоял мёртвым
# объектный этаж. Записи `media/` сняты CARLA: 90°, камера ровная.
from process.carla_host import EYE_H_M as _EYE_H_M, v_design_h as _vdh  # noqa: E402
_LAW = {"fov_deg": 90.0, "v_design": _vdh(_EYE_H_M), "eye_h": float(_EYE_H_M),
        "horizon_frac": 0.5, "heading_frac": 0.5}

from adapters.phase_visual import set_retina, default_adapter  # noqa: E402
from process.figure_ground import floor_of  # noqa: E402
from process.carla_host import nearness  # noqa: E402
from process.video import (_segment_objects, _feature_edge, _shape_signature,  # noqa: E402
                           _mask_chroma, _object_texture,
                           _fuse_recognition, _facet_spans)

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("CR_N", 60))
TOP = int(os.environ.get("CR_TOP", 3))
MIN_FRAC = 0.006          # тот же пол, что у сегментатора — не своя величина
MAX_FRAC = 0.25           # выше — дорога и небо, они не вещи


def _gt_regions(sem):
    """Эталонные вещи кадра — связные области одного класса в рабочем диапазоне размеров."""
    out = []
    lo, hi = MIN_FRAC * sem.size, MAX_FRAC * sem.size
    for cl in np.unique(sem):
        lb, k = label(sem == cl)
        if k == 0:
            continue
        sz = np.bincount(lb.ravel())
        for j in range(1, k + 1):
            if lo <= sz[j] <= hi:
                out.append((int(cl), lb == j, int(sz[j])))
    return out


def _facets(fr, mask, retina):
    """Четыре грани ПРОДАКШЕНОМ на данной маске → сплав, или None если грани не собрались."""
    try:
        sh = _shape_signature(mask)
        if sh is None:
            return None
        col = _mask_chroma(fr, mask)
        tx = _object_texture(fr, mask, retina)
        return _fuse_recognition(sh, col, tx)
    except Exception as e:                      # ⊙ имя того, что проглочено — в счётчик, не в тишину
        _facets.last_err = repr(e)
        return None


def _addr(fused, weather_key, weather):
    """Адрес = остаток против бегущего среднего СВОЕЙ ветви (та же формула, что в `see_object`)."""
    w = weather.get(weather_key)
    if w is None or w.shape != fused.shape:
        weather[weather_key] = fused.copy()
        return fused
    weather[weather_key] = 0.98 * w + 0.02 * fused
    a = fused - weather[weather_key]
    return fused if float(np.linalg.norm(a)) < 1e-9 else a


def _cos(u, v):
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    return float(u @ v / (nu * nv)) if nu > 1e-9 and nv > 1e-9 else None


def _bbox(m):
    """Прямоугольник вокруг маски — ОБЛАСТЬ вместо пикселей (фигура-фон ⊕ внимание, без вырезания)."""
    ys, xs = np.where(m)
    if not len(ys):
        return None
    out = np.zeros(m.shape, bool)
    out[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return out


def _square(m):
    """Квадрат вокруг центра со стороной √площади — ОКРЕСТНОСТЬ ВЗГЛЯДА в масштабе вещи.
    ⊙ Самый слабый носитель, какой бывает: он не знает НИ границ, ни формы — только куда смотреть
    и насколько крупное. Ровно то, что даёт фовея с законом зерна, без всякой сегментации."""
    ys, xs = np.where(m)
    if not len(ys):
        return None
    cy, cx = int(ys.mean()), int(xs.mean())
    h = max(4, int(round(np.sqrt(len(ys)) / 2)))
    out = np.zeros(m.shape, bool)
    out[max(0, cy - h):cy + h + 1, max(0, cx - h):cx + h + 1] = True
    return out


def _off(m):
    """⚠⚠⚠ КОНТРОЛЬ ПРИБОРА, СВОЙ У КАЖДОГО НОСИТЕЛЯ: ТА ЖЕ форма и площадь, ЧУЖОЕ место.

    Мерено 08-03 и это перевернуло чтение: квадрат МИМО вещи различал +0.859 против +0.983 у
    квадрата НА вещи. Причина — круг в самой постановке: «та же вещь» опознаётся здесь перекрытием
    областей СОСЕДНИХ кадров, то есть близостью места, а «разные» стоят в разных местах кадра.
    Поэтому ЛЮБАЯ область в правильном месте различает почти идеально, и абсолютное число носителя
    не значит ничего. Значит величина — не различимость, а ЗАПАС над своим сдвинутым двойником:
    сколько добавляет то, что область накрывает ИМЕННО ВЕЩЬ."""
    ys, xs = np.where(m)
    if not len(ys):
        return None
    H, W = m.shape
    # ⚠ Сдвиг ограничен четвертью кадра: у крупной маски (клякса в четверть кадра) «мимо» просто
    # некуда, и тогда контроля у неё нет — честнее выпасть, чем сдвинуть на пиксель и назвать это
    # чужим местом.
    d = max(8, min(int(round(1.5 * np.sqrt(len(ys)))), H // 4, W // 4))
    need = int(m.sum())
    for sy, sx in ((0, d), (0, -d), (d, 0), (-d, 0)):
        if abs(sy) >= H or abs(sx) >= W:
            continue
        out = np.zeros(m.shape, bool)
        y0, y1 = max(0, sy), min(H, H + sy)
        x0, x1 = max(0, sx), min(W, W + sx)
        out[y0:y1, x0:x1] = m[y0 - sy:y1 - sy, x0 - sx:x1 - sx]
        if int(out.sum()) == need:            # ⚠ площадь обязана совпасть, иначе это другой носитель
            return out
    return None


# ⊙ КВАДРАТ СНЯТ ИЗ СОСТАВА: он и был тем, на чём контроль поймал круг (запас над мимо всего +0.124),
# и держать его дальше значило бы платить двумя вызовами граней за уже полученный ответ.
BASE = ("истина.пиксели", "истина.bbox", "субстрат.пиксели", "субстрат.bbox")
CARRIERS = BASE + tuple(b + ".МИМО" for b in BASE)


def main() -> int:
    fp = os.path.join(DATA, "frames.npy")
    sp = os.path.join(DATA, "semantic.npy")
    dp = os.path.join(DATA, "depths.npy")
    if not all(os.path.exists(x) for x in (fp, sp, dp)):
        print(f"  [SKIP] нужен захват с семантикой в {DATA} "
              f"(CAP_SEMANTIC=1 у `carla_drive_route_capture`)")
        return 1
    frames = np.load(fp, mmap_mode="r")
    sems = np.load(sp, mmap_mode="r")
    deps = np.load(dp, mmap_mode="r")
    n = min(N, len(frames))
    retina = default_adapter()
    # ⊙ ЧЬЯ ГЛУБИНА — то же переключение и тем же именем, что в `object_persistence_probe`: своя
    # ручка на ту же величину развела бы две правды об одном.
    _op = os.environ.get("DEPTH_OP", "").strip().lower()
    _rp = os.path.join(DATA, "frames_right.npy")
    _rgt = np.load(_rp, mmap_mode="r") if (_op and os.path.exists(_rp)) else None
    if _op and _rgt is None:
        print(f"  [SKIP] для DEPTH_OP={_op} нужен frames_right.npy в {DATA}")
        return 1

    def _dep(i, left):
        if _rgt is None:
            return nearness(np.asarray(deps[i], dtype=float))
        from process.video import _earned_disparity
        from adapters.phase_visual import set_optics
        r = np.asarray(_rgt[i], dtype=float)
        set_optics(fov_deg=90.0, eye_h=1.5, baseline=0.12)
        return _earned_disparity(left, r)   # ⊗ блок-матчинг снесён 08-03

    cov, cov_shift, edge_dens = [], [], []       # ①
    hole_n, hole_len = [], []
    comp_self, comp_things, comp_rest, comp_sky = [], [], [], []   # ②
    rest_cls = {}
    same = {nm: [] for nm in CARRIERS}                             # ③
    diff = {nm: [] for nm in CARRIERS}
    # ③bis — та же величина ПО ГРАНЯМ порознь: чей голос носитель ломает, а чей нет
    spans = _facet_spans()
    same_f = {nm: {f[0]: [] for f in spans} for nm in CARRIERS}
    diff_f = {nm: {f[0]: [] for f in spans} for nm in CARRIERS}
    weather = {}
    no_mask = facets_fail = no_room = 0
    prev = None                                   # (кадр, {ключ вещи: (класс, reg, addr_t, addr_s)})

    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        set_retina(fr.shape[1])
        d = _dep(i, fr)
        sem = np.asarray(sems[i])
        ms = [np.asarray(m, dtype=bool) for m in (_segment_objects(d, out_hw=np.shape(d)[:2]) or [])]
        # ⊙ `_feature_edge` отдаёт ГРОМКОСТЬ, а не маску: бар с 08-30 принадлежит потребителю, и
        #   здесь потребитель — эта проба. Бар назван вслух и тот же, что у связности в Ψ.
        _e = _feature_edge(fr)
        edge = None
        if _e is not None:
            _e = np.nan_to_num(np.asarray(_e, float), nan=0.0)
            _md = float(np.median(_e))
            _ma = float(np.median(np.abs(_e - _md))) or 1e-9
            edge = _e > (_md + np.sqrt(2.0 * np.log(max(_e.size, 3))) * 1.4826 * _ma)
        _y0g, _flm = floor_of(d, _LAW)
        gts = _gt_regions(sem)
        gts.sort(key=lambda g: -g[2])

        # ① ПОКРЫТИЕ ГРАНИЦЫ — и два контроля рядом с ним
        if edge is not None:
            ed = binary_dilation(np.asarray(edge, bool), iterations=1)
            edge_dens.append(float(ed.mean()))
            H, W = ed.shape
            for _cl, reg, _sz in gts:
                if reg.shape != ed.shape:
                    continue
                b = reg & ~binary_erosion(reg)
                nb = int(b.sum())
                if nb < 16:
                    continue
                cov.append(float(ed[b].mean()))
                # контроль: та же форма, чужое место — сдвиг на половину своего bbox по диагонали
                ys, xs = np.where(reg)
                dy = max(4, (ys.max() - ys.min()) // 2)
                dx = max(4, (xs.max() - xs.min()) // 2)
                bs = np.zeros_like(b)
                sy0, sx0 = min(dy, H - 1), min(dx, W - 1)
                bs[sy0:, sx0:] = b[:H - sy0, :W - sx0]
                if int(bs.sum()) >= 16:
                    cov_shift.append(float(ed[bs].mean()))
                # дыры — связные куски НЕПОКРЫТОЙ границы
                gap = b & ~ed
                if gap.any():
                    gl, gk = label(gap, structure=np.ones((3, 3)))
                    if gk:
                        gs = np.bincount(gl.ravel())[1:]
                        hole_n.append(int(gk))
                        hole_len.append(float(np.median(gs)))
                else:
                    hole_n.append(0)
                    hole_len.append(0.0)

        # ②③ — по крупнейшим вещам кадра
        cur = {}
        for gi, (cl, reg, sz) in enumerate(gts[:TOP]):
            best, bi = 0.0, None
            for m in ms:
                if m.shape != reg.shape:
                    continue
                v = int((m & reg).sum()) / max(int((m | reg).sum()), 1)
                if v > best:
                    best, bi = v, m
            if bi is None or not bi.any():
                no_mask += 1
                continue
            # ② состав лучшей маски
            area = int(bi.sum())
            comp_self.append(int((bi & reg).sum()) / area)
            others = sum(1 for cl2, reg2, sz2 in gts
                         if reg2 is not reg and int((bi & reg2).sum()) > 0.25 * sz2)
            comp_things.append(others)
            rest = bi & ~reg
            comp_rest.append(int(rest.sum()) / area)
            if rest.any():
                vals = np.bincount(sem[rest].ravel())
                top = int(vals.argmax())
                rest_cls[top] = rest_cls.get(top, 0.0) + float(vals.max()) / area
            ys_m = np.where(bi)[0]
            comp_sky.append(float((ys_m < y0).mean()))
            # ③ грани на ЧЕТЫРЁХ носителях — пиксели и область, у истины и у субстрата
            carriers = {"истина.пиксели": reg, "истина.bbox": _bbox(reg),
                        "субстрат.пиксели": bi, "субстрат.bbox": _bbox(bi)}
            for b in BASE:                      # у каждого — свой сдвинутый двойник
                carriers[b + ".МИМО"] = _off(carriers[b]) if carriers[b] is not None else None
            if any(carriers[nm] is None for nm in CARRIERS):
                no_room += 1                    # крупной маске сдвигать «мимо» некуда — контроля нет
                continue
            addrs = {}
            for nm in CARRIERS:
                f = _facets(fr, carriers[nm], retina)
                if f is None:
                    break
                addrs[nm] = _addr(f, nm, weather)
            if len(addrs) != len(CARRIERS):
                facets_fail += 1
                continue
            cur[gi] = (cl, reg, addrs)

        # ③ пары «та же вещь» — сопоставление у ЭТАЛОНА, по классу и максимуму перекрытия
        if prev is not None:
            for _gi, (cl, reg, addrs) in cur.items():
                bestj, bestv = None, 0.0
                for _pj, (pcl, preg, paddrs) in prev.items():
                    if pcl != cl or preg.shape != reg.shape:
                        continue
                    v = int((preg & reg).sum()) / max(int(reg.sum()), 1)
                    if v > bestv:
                        bestj, bestv = paddrs, v
                if bestj is not None and bestv > 0.3:
                    for nm in CARRIERS:
                        c = _cos(addrs[nm], bestj[nm])
                        if c is not None:
                            same[nm].append(c)
                        for fn, i0, i1 in spans:
                            cf = _cos(addrs[nm][i0:i1], bestj[nm][i0:i1])
                            if cf is not None:
                                same_f[nm][fn].append(cf)
        # ③ пары «разные вещи» — внутри кадра
        ks = list(cur)
        for a in range(len(ks)):
            for b2 in range(a + 1, len(ks)):
                for nm in CARRIERS:
                    ua, ub = cur[ks[a]][2][nm], cur[ks[b2]][2][nm]
                    c = _cos(ua, ub)
                    if c is not None:
                        diff[nm].append(c)
                    for fn, i0, i1 in spans:
                        cf = _cos(ua[i0:i1], ub[i0:i1])
                        if cf is not None:
                            diff_f[nm][fn].append(cf)
        prev = cur

    def _m(x):
        return float(np.mean(x)) if len(x) else float("nan")

    print()
    print(f"{os.path.basename(DATA)} · кадров {n} · {frames.shape[2]}×{frames.shape[1]} · "
          f"вещей на кадр для ③ до {TOP} · "
          f"глубина {'ЗАРАБОТАННАЯ ' + _op if _rgt is not None else 'ДАРОВАЯ (рендер)'}")
    print()
    print("① ПОКРЫТИЕ ИСТИННОЙ ГРАНИЦЫ КОНТУРОМ (допуск 1 px)")
    if cov:
        print(f"   покрыто:  медиана {np.median(cov):.3f} · среднее {_m(cov):.3f}  (границ {len(cov)})")
        print(f"   КОНТРОЛЬ: та же форма, чужое место {_m(cov_shift):.3f} · "
              f"плотность края по кадру {_m(edge_dens):.3f}")
        print(f"   ⇒ запас против сдвинутой {_m(cov) - _m(cov_shift):+.3f}")
        print(f"   ДЫРЫ: кусков на вещь медиана {np.median(hole_n):.0f} · "
              f"длина куска медиана {np.median(hole_len):.1f} px")
    else:
        print("   [нет данных] — граница не построена ни разу")
    print()
    print("② СОСТАВ ЛУЧШЕЙ МАСКИ")
    if comp_self:
        print(f"   сама вещь занимает: медиана {np.median(comp_self):.3f} площади маски")
        ct = np.asarray(comp_things)
        print(f"   ДРУГИХ эталонных вещей в той же маске: медиана {np.median(ct):.0f} · "
              f"максимум {int(ct.max())} · доля масок с ≥1 чужой {float((ct >= 1).mean()):.0%}")
        print(f"   остаток (не вещь): медиана {np.median(comp_rest):.3f} · "
              f"выше линии горизонта органа {_m(comp_sky):.1%} площади")
        tops = sorted(rest_cls.items(), key=lambda kv: -kv[1])[:3]
        print(f"   классы остатка (номера CARLA, вес в долях площади): "
              f"{', '.join(f'{k}:{v:.1f}' for k, v in tops)}")
    else:
        print("   [нет данных]")
    print()
    print("③ ЦЕНА ДЛЯ ГРАНЕЙ — различимость адреса по НОСИТЕЛЯМ (пиксели против области)")
    if same[CARRIERS[0]]:
        print(f"   {'носитель':<18} {'та же':>7} {'разные':>8} {'РАЗЛИЧАЕТ':>11}   пар")
        rel = {}
        for nm in CARRIERS:
            r = _m(same[nm]) - _m(diff[nm])
            rel[nm] = r
            print(f"   {nm:<18} {_m(same[nm]):>+7.3f} {_m(diff[nm]):>+8.3f} {r:>+11.3f}   "
                  f"{len(same[nm])}/{len(diff[nm])}")
        print()
        print("   ⚠⚠ ЧИТАТЬ ТОЛЬКО ЗАПАС: абсолютная различимость есть в основном МЕСТО "
              "(«та же вещь» опознана близостью области), поэтому у каждого носителя свой "
              "сдвинутый двойник той же формы.")
        print(f"   {'носитель':<18} {'на вещи':>9} {'МИМО':>9} {'ЗАПАС':>9}")
        for b in BASE:
            print(f"   {b:<18} {rel[b]:>+9.3f} {rel[b + '.МИМО']:>+9.3f} "
                  f"{rel[b] - rel[b + '.МИМО']:>+9.3f}")
        _zt = rel["истина.пиксели"] - rel["истина.пиксели.МИМО"]
        _zs = rel["субстрат.пиксели"] - rel["субстрат.пиксели.МИМО"]
        print(f"   ⇒ ЦЕНА НОСИТЕЛЯ ПО ЗАПАСУ (субстрат − истина): {_zs - _zt:+.3f}")
        print(f"   ⇒ ОБЛАСТЬ ВМЕСТО ПИКСЕЛЕЙ, тоже по запасу: у истины "
              f"{(rel['истина.bbox'] - rel['истина.bbox.МИМО']) - _zt:+.3f} · у субстрата "
              f"{(rel['субстрат.bbox'] - rel['субстрат.bbox.МИМО']) - _zs:+.3f}")
        print()
        print("③bis ПО ГРАНЯМ — чей голос ломает носитель (различимость каждой порознь)")
        print(f"   {'носитель':<18} " + " ".join(f"{f[0]:>10}" for f in spans))
        for nm in CARRIERS:
            cells = []
            for fn, _i0, _i1 in spans:
                r = _m(same_f[nm][fn]) - _m(diff_f[nm][fn])
                cells.append(f"{r:>+10.3f}" if len(same_f[nm][fn]) else f"{'—':>10}")
            print(f"   {nm:<18} " + " ".join(cells))
    else:
        print("   [нет данных] — пар не набралось")
    print(f"   ⚠ отброшено: вещей без единой маски {no_mask} · грани не собрались {facets_fail}"
          f" · КРУПНЫМ негде взять контроль {no_room}"
          + (f" (последняя причина: {getattr(_facets, 'last_err', '')})" if facets_fail else ""))
    print()
    print("⊙ ① и ③ читать ВМЕСТЕ: контур можно чинить только там, где он ЕСТЬ, а стоит его чинить "
          "только если ③ показывает цену.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
