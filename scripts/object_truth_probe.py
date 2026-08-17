"""object_truth — ДРОБИТ ЛИ СУБСТРАТ ВЕЩИ И СЛИПАЕТ ЛИ РАЗНЫЕ, судимо ЭТАЛОНОМ ПО ПИКСЕЛЯМ.

⊙⊙ Зачем понадобился. Два вопроса объектного этажа — «перестали дробить или потеряли» и «слиплись ли
разные вещи» — не имели СВОЕЙ мерки: доживаемость и различимость адреса на них не отвечают, а
синтетические сцены для этого органа негодны по устройству (порог границы СУБСТРАТ-ОТНОСИТЕЛЕН, он
калибруется статистикой входа, а у синтетики она произвольна — `occlusion_probe` ошибся пять раз).
Эталон даёт живая CARLA: камера сегментации стоит НА ТОМ ЖЕ ГЛАЗУ, что RGB и глубина, значит разметка
сопоставима попиксельно.

⚠ Глубина подаётся КАНАЛОМ СУБСТРАТА (`carla_host.nearness`), а не метрами: `depths.npy` лежат в
МЕТРАХ с небом 1000, и шесть проб уже подавали орган вывернутым.
⚠ Сегментация зовётся ПРОДАКШЕНОМ (`_segment_objects` с КАДРОМ — граница инвариантна к признаку
только когда кадр передан). Своей копии тракта здесь нет.

## ПРЕ-РЕГИСТРАЦИЯ

  ① НАЙДЕНО — доля эталонных вещей, накрытых хоть одной маской. Отвечает на «потеряли ли».
  ② ДРОБЛЕНИЕ — сколько РАЗНЫХ масок заметно накрывают одну эталонную вещь. 1 = цело.
  ③ IoU С ВЕЩЬЮ — пересечение маски с эталонной вещью, делённое на объединение.
     ⚠⚠ ПОЧЕМУ НЕ «ЧИСТОТА». Чистота по классу ПООЩРЯЕТ ДРОБЛЕНИЕ по построению: половина машины —
     это 100% «машина», и осколок чище целой вещи. Мерено на своей шкуре: замыкание контура подняло
     чистоту 0.696 → 0.826 ровно тем, что резало вещи на куски, и я едва не принял это за успех.
     IoU наказывает ОБЕ стороны — и осколок (мало пересечения), и раздутую маску (много объединения),
     то есть «собрали» и «раздробили» становятся противоположными направлениями одной величины.
     ⊘ Эталонная вещь = связная область одного КЛАССА: экземплярная камера роняет CARLA 0.10, поэтому
     две соседние машины одного класса тут неразличимы. Ограничение названо, а не спрятано.
  ⊙ Эталонной вещью считается связная область одного класса РАЗМЕРОМ ОТ `min_frac` кадра ДО четверти
    кадра: снизу отсекается пыль, сверху — дорога и небо, которые вещами не являются. Таблицы имён
    классов не заводится: она у каждой версии CARLA своя и разъедется молча.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth .venv/Scripts/python.exe scripts/object_truth_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from scipy.ndimage import label  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

from adapters.phase_visual import set_retina  # noqa: E402
from process.figure_ground import figure as _figure_fg  # noqa: E402
from process.video import _floor_nearness  # noqa: E402
from process.carla_host import nearness  # noqa: E402
from process.video import _segment_objects  # noqa: E402
from process.carla_host import EYE_H_M, v_design_h  # noqa: E402

#: ⊙ 90° — угол, которым снята `media` (`carla_host._CAM_FOV` объявлен внутри захвата, не модулем).
_LAW = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H_M),
        "eye_h": float(EYE_H_M), "horizon_frac": 0.5, "heading_frac": 0.5}
#: ⊙ ВЗГЛЯД ОБЯЗАТЕЛЕН, иначе судится не тот орган: закон эксцентриситета (и порог обнаружения, и
#: шаг выборки границ) считается ОТ ТОЧКИ ВЗГЛЯДА, и без неё он не действует ВОВСЕ. Запись снята
#: прямо по курсу, поэтому взгляд объявляется центром кадра — тем, что и держал бы глаз вождения.
_GAZE = (0.5, 0.5)

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("TR_N", 60))
MIN_FRAC = 0.006          # тот же пол, что у сегментатора — не своя величина
MAX_FRAC = 0.25           # выше — дорога и небо, они не вещи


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

    # ⭐⭐⭐⭐⭐ СУДЬЯ ИДЁТ ЖИВЫМ ТРАКТОМ, А НЕ ТОНКОЙ ОБЁРТКОЙ. Мерено 08-17: у объектного этажа
    # ДВА живых пути, и они кормятся РАЗНЫМ.
    #   ездовой (`video`)      сцена получает `conf` · `noise` · `img` · проезд, и очертания ей
    #                          перезаписывает поле — С ДОСТРОЕННЫМ НИЗОМ (`extend_by_look`);
    #   восприятия (обёртка)   строит СВОЮ `Scene` всего из `near` ⊕ `floor`.
    # На втором `conf` вырождается в ЕДИНИЦУ по построению, значит `figure × conf ≡ figure` — ровно
    # то состояние, которое роадмап числит причиной сварки соседних вещей, — и достройки низа там
    # нет вовсе. Судить предмет по нему значит судить путь, которым вождение не идёт.
    # ⊙ Поэтому кадры прогоняются через `feed_video_frame`, а маски берутся у того, кто их и
    # предъявляет вождению (`_last_masks`).
    # ⚠⚠ ЕДИНИЦА СВИДЕТЕЛЬСТВА НАЗЫВАЕТСЯ ВСЛУХ: у записи нет второго глаза, глубина даровая, и
    # уверенность канала печатается ниже. Если она вышла единицей — `figure × conf` на этих данных
    # НЕ СУДИТСЯ вовсе, и это надо видеть, а не выводить из молчания.
    import inspect as _insp
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    _acc = set(_insp.signature(rt.feed_video_frame).parameters)
    _conf_seen: list = []

    found = gt_total = 0
    by: list = []            # (найдено, размер px, близость)
    frag: list = []
    pure_hit = pure_tot = 0
    per_mask: list = []
    ious: list = []
    ratio: list = []      # площадь лучшей маски ÷ площадь вещи
    masks_per = []
    miss_floor = miss_n = 0
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        set_retina(fr.shape[1])
        d = nearness(np.asarray(deps[i], dtype=float))
        sem = np.asarray(sems[i])
        # ⚠⚠ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН: с 08-13 `figure` спрашивает ХОД пола, а ожидаемый ход есть
        # ГЕОМЕТРИЯ КАМЕРЫ. Без закона у органа нет вопроса и он честно отдаёт `[]` — а проба читала
        # это как «этаж ничего не находит» (масок 0, найдено 0/1023). Судили мёртвый орган.
        # ⊙ Запись снята CARLA своей оптикой, её и объявляем — камера там ровная, горизонт посередине.
        _kw = dict(depth=d, depth_law=_LAW, skip_recall=True, dt=0.06, thin=False)
        rt.feed_video_frame(np.asarray(frames[i]),
                            **{k: v for k, v in _kw.items() if k in _acc})
        _vs = getattr(rt, "_video_stream", None)
        ms = [np.asarray(m, dtype=bool) for m in (getattr(_vs, "_last_masks", None) or [])]
        _scn = getattr(_vs, "_scene", None)
        if _scn is not None and getattr(_scn, "conf", None) is not None:
            _conf_seen.append(float(np.nanmean(_scn.conf)))
        # ⊙ ПОЛ, КАКИМ ЕГО ВИДИТ ОРГАН — тем же вызовом, что и сегментатор внутри себя. Нужен, чтобы
        # спросить: не вычёркивает ли ЧИСТО ГЛУБИННАЯ проверка «фигура или пол» то, что граница,
        # инвариантная к признаку, нашла. Машина впереди стоит на дальности дороги под собой.
        # ⊗ `ground_domain` снесён 08-14: «что тут пол» отвечает `figure` — тем же органом, что
        # внутри сегментатора, и тем же вопросом (ход, а не значение).
        _fg = _figure_fg(d, _floor_nearness(d.shape[0], d.shape[1], _LAW),
                         float(np.median(np.abs(np.diff(d, axis=0)))) or 1e-3)
        _floor = np.isfinite(_fg) & (_fg <= 0.5)
        masks_per.append(len(ms))
        lo, hi = MIN_FRAC * sem.size, MAX_FRAC * sem.size
        for cl in np.unique(sem):
            lb, k = label(sem == cl)
            if k == 0:
                continue
            sz = np.bincount(lb.ravel())
            for j in range(1, k + 1):
                if not (lo <= sz[j] <= hi):
                    continue
                reg = lb == j
                gt_total += 1
                touch = [m for m in ms if int((m & reg).sum()) > 0.25 * sz[j]]
                if touch:
                    found += 1
                # ⊙ IoU берётся у ЛУЧШЕЙ маски: вопрос «есть ли у этой вещи своя маска», а не
                # «насколько хороши все». Не найдено ⇒ 0, и это честный ноль, а не пропуск.
                _best, _bi = 0.0, None
                for m in ms:
                    _v = int((m & reg).sum()) / max(int((m | reg).sum()), 1)
                    if _v > _best:
                        _best, _bi = _v, m
                ious.append(_best)
                # ⊙ И ЧЕМ ИМЕННО промахивается лучшая маска: она БОЛЬШЕ вещи или МЕНЬШЕ? Без этого
                # «IoU 0.03» одинаково читается как «накрыли полсцены» и как «нашли осколок», а это
                # противоположные болезни с противоположным лечением.
                if _bi is not None:
                    ratio.append(int(_bi.sum()) / max(int(sz[j]), 1))
                frag.append(len(touch))
                by.append((1 if touch else 0, int(sz[j]), float(np.median(d[reg]))))
                if not touch:
                    miss_n += 1
                    if float(_floor[reg].mean()) > 0.5:
                        miss_floor += 1
        for m in ms:
            if not m.any():
                continue
            v = sem[m].ravel()
            pure_hit += int(np.bincount(v).max())
            pure_tot += int(v.size)
            per_mask.append(float(np.bincount(v).max()) / float(v.size))

    print()
    _cm = float(np.mean(_conf_seen)) if _conf_seen else float("nan")
    print(f"{os.path.basename(DATA)} · кадров {n} · {frames.shape[2]}×{frames.shape[1]} · "
          f"масок на кадр медиана {int(np.median(masks_per))}")
    # ⚠ ЕДИНИЦА СВИДЕТЕЛЬСТВА — ЧАСТЬ РЕЗУЛЬТАТА. Уверенность канала печатается всегда: если она
    # вышла единицей, `figure × conf` вырождается в `figure`, и правку про их произведение на этих
    # данных судить НЕЛЬЗЯ — молчание об этом читалось бы как «правка не помогла».
    print(f"путь ЖИВОЙ (`feed_video_frame` → `_last_masks`) · уверенность канала {_cm:.3f}"
          + ("   ⚠ ЕДИНИЦА ⇒ `figure × conf` здесь НЕ СУДИТСЯ" if _cm > 0.999 else ""))
    print()
    print(f"① НАЙДЕНО: {found}/{gt_total} эталонных вещей = {found/max(gt_total,1):.1%}")
    if frag:
        f = np.asarray(frag)
        print(f"② ДРОБЛЕНИЕ: не найдено {int((f == 0).sum())} · одной маской {int((f == 1).sum())} · "
              f"двумя+ {int((f >= 2).sum())}  (из {len(f)})")
        seen_f = f[f >= 1]
        if seen_f.size:
            print(f"   из НАЙДЕННЫХ цело {int((seen_f == 1).sum())}/{seen_f.size} = "
                  f"{(seen_f == 1).mean():.1%}")
    if by:
        b = np.asarray(by, dtype=float)
        # ⊙ Корзины по КВАРТИЛЯМ самой выборки, а не по назначенным числам: у размера и близости
        # тут своя шкала, и порог с потолка сделал бы вывод свойством порога.
        for col, nm, unit in ((1, "РАЗМЕР", "px"), (2, "БЛИЗОСТЬ", "")):
            q1, q2, q3 = (float(np.percentile(b[:, col], p_)) for p_ in (25, 50, 75))
            print()
            print(f"   найдено по корзинам {nm}:")
            edges = [(-np.inf, q1), (q1, q2), (q2, q3), (q3, np.inf)]
            names = [f"< {q1:.0f}{unit}", f"{q1:.0f}–{q2:.0f}", f"{q2:.0f}–{q3:.0f}", f"> {q3:.0f}"]
            for (lo_, hi_), nmb in zip(edges, names):
                sel = (b[:, col] > lo_) & (b[:, col] <= hi_)
                if sel.sum():
                    print(f"      {nmb:>14}  {b[sel, 0].mean():5.1%}   (n={int(sel.sum())})")
    if miss_n:
        print()
        print(f"   ⊙ из НЕ найденных {miss_n}: лежат под ПОЛОМ (вычеркнуты глубинной проверкой) "
              f"{miss_floor} = {miss_floor/miss_n:.0%}")
    print()
    print(f"③ ЧИСТОТА МАСКИ (пулом по пикселям): {pure_hit}/{pure_tot} = "
          f"{pure_hit/max(pure_tot,1):.3f}   ⇐ 1.000 = маски не слипают классы")
    if per_mask:
        pm = np.asarray(per_mask)
        # ⚠ ПУЛОВАЯ ЧИСТОТА СМЕШИВАЕТ ДВА СОБЫТИЯ: «масок стало больше» и «маски стали грязнее».
        # По маскам они расходятся: медиана говорит о качестве ОДНОЙ маски, доля чистых — сколько
        # их вообще годится в вещь.
        print(f"   по МАСКАМ: медиана {np.median(pm):.3f} · чистых (>0.8) {float((pm>0.8).mean()):.0%}"
              f" · масок всего {len(pm)}")
    if ious:
        iv = np.asarray(ious)
        print()
        print(f"③ IoU С ВЕЩЬЮ: медиана {np.median(iv):.3f} · среднее {iv.mean():.3f} · "
              f"вещей с IoU>0.5 {float((iv > 0.5).mean()):.1%}")
        if ratio:
            rt_ = np.asarray(ratio)
            print(f"   лучшая маска ÷ вещь: медиана {np.median(rt_):.2f} · "
                  f"мельче вещи {float((rt_ < 0.7).mean()):.0%} · крупнее втрое {float((rt_ > 3).mean()):.0%}")
        print("   ⊙ Осколок и раздутая маска штрафуются ОДИНАКОВО — в этом и смысл против чистоты.")
    print()
    print("⊙ ① и ③ читать ВМЕСТЕ: найти всё можно одной маской во весь кадр, и чистота это поймает.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
