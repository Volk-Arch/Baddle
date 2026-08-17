"""object_arc — ДУГА ПРИБЛИЖЕНИЯ: держится ли вещь ОДНОЙ личностью, пока растёт и надвигается.

⊙⊙ Рамка Игоря (08-03): «объект появляется вдалеке, отслеживается и увеличивается пока ты
приближаешь, потом исчезает — и так непрерывно. Это же должно работать и при ходьбе, просто езда
у нас универсальнее по смене кадров».

⊙ Почему прежние гейты на это НЕ отвечают. `object_vitals` мерит МЕЖКАДРОВУЮ долю («дожило до
следующего кадра» 0.647) — величина, которая может быть высокой, когда каждая вещь живёт по три
кадра и умирает. `object_persistence` мерит переживание снапшота. Ни один не спрашивает про ДУГУ:
одна ли личность у вещи от появления до ухода, и КАКОЙ РОСТ она переживает. А симптом уже виден
косвенно — `object_vitals` печатает «рождение 0.42 · смерть 0.37 ⇒ НЕ приближаются», то есть
личности уходят к горизонту, а приближающееся теряется.

## ПРЕ-РЕГИСТРАЦИЯ

  ① ДУГИ ЭТАЛОНА — вещь прослеживается ПО СЕМАНТИКЕ (связная область класса, сопоставление между
     кадрами по перекрытию). Это геометрия разметки, не признак субстрата: круга нет.
     Печатается длина дуги в кадрах и РОСТ (площадь последнего кадра ÷ первого).
  ② ЛИЧНОСТЕЙ НА ДУГУ — сколько разных id субстрат назначил одной вещи за её жизнь.
     · 1 — идеал: появилась, держалась, ушла;
     · много — вещь рассыпается на цепочку незнакомцев.
  ③ ПЕРЕЖИТЫЙ РОСТ — во сколько раз выросла вещь, ПОКА держался один id. Это и есть величина из
     рамки: удержание через приближение, а не через кадр.
  ④ ГДЕ РВЁТСЯ — при каком размере и при каком мгновенном росте происходит смена id. Отвечает,
     мешает ли РОСТ сам по себе или дело в размере (мелкое не находится).

⚠ Сопоставление личности с вещью идёт по ОПУБЛИКОВАННОМУ bbox (`_object_pos`), маски наружу не
выходят. Берётся личность, чей bbox накрывает наибольшую долю пикселей вещи; ниже 0.3 — «не найдена».
⚠ Кадры идут через `feed_visual_field` — там глаз РЕАЛЬНО двигается (прямой `see_object` его не
двигает, а порог обнаружения локален ко взгляду).

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth_stereo .venv/Scripts/python.exe scripts/object_arc_probe.py
     ARC_N=…  кадров (умолчание 120)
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

# ⊙ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН: с 08-13 «что тут пол» спрашивает `figure`, а ожидаемый ход есть
# ГЕОМЕТРИЯ КАМЕРЫ. Без него у органа нет вопроса и он молчит — на этом сутки стоял мёртвым
# объектный этаж. Записи `media/` сняты CARLA: 90°, камера ровная.
from process.carla_host import EYE_H_M as _EYE_H_M, v_design_h as _vdh  # noqa: E402
_LAW = {"fov_deg": 90.0, "v_design": _vdh(_EYE_H_M), "eye_h": float(_EYE_H_M),
        "horizon_frac": 0.5, "heading_frac": 0.5}

from api.runtime import Runtime  # noqa: E402
from process.figure_ground import floor_of  # noqa: E402
from process.carla_host import nearness  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth_stereo"))
N = int(os.environ.get("ARC_N", 120))
MIN_FRAC, MAX_FRAC = 0.006, 0.25
COVER = 0.3               # ниже этой доли вещи, накрытой bbox личности, считаем «не найдена»


def _gt_regions(sem):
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


def main() -> int:
    fp, sp, dp = (os.path.join(DATA, x) for x in ("frames.npy", "semantic.npy", "depths.npy"))
    if not all(os.path.exists(x) for x in (fp, sp, dp)):
        print(f"  [SKIP] нужен захват с семантикой в {DATA}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    sems = np.load(sp, mmap_mode="r")
    deps = np.load(dp, mmap_mode="r")
    # ⊙ ВТОРОЙ ГЛАЗ, ЕСЛИ ОН У ЗАПИСИ ЕСТЬ: тогда орган зарабатывает глубину сам, а даровая
    # остаётся эталоном. Пару имеют не все записи — у кого её нет, тому и взять неоткуда, и это
    # вопрос к ДАННЫМ, а не к пробе.
    # ⊙⊙ ЧЕМ КОРМИТЬ СУБСТРАТ — РЕШАЕТ ЗАПИСЬ (`Recording.feed_kwargs`): есть второй глаз ⇒ пара и
    # `depth=None`, нет ⇒ даровая, объявленная вслух. У пробы этого выбора быть не должно — он и
    # был тем местом, где даровая просачивалась «потому что лежит рядом».
    from utils.recording import open_set as _open_set
    _REC = _open_set()
    n = min(N, len(frames))
    rt = Runtime(auto_load=False)

    unseen_floor = unseen_tot = 0
    tracks: dict = {}          # tid → {"frames": [...], "areas": [...], "ids": [...]}
    prev: list = []            # [(tid, класс, reg)]
    nxt_tid = 0
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        d = nearness(np.asarray(deps[i], dtype=float))
        sem = np.asarray(sems[i])
        try:
            # ⭐ ОРГАНУ — ПАРА, ПРОБЕ — ЭТАЛОН. Запись со вторым глазом, и подавать сюда даровую
            # значило бы судить орган вдвое успешнее, чем он есть (мерено 08-17: уверенность 0.983
            # против 0.757, найдено 51.0% против 21.8%). `d` ниже остаётся эталоном пола.
            if _REC is not None:
                _kw = _REC.feed_kwargs(i)
                rt.feed_visual_field(fr, **{k: v for k, v in _kw.items()
                                            if k in ("frame_right", "depth", "law")})
            else:
                rt.feed_visual_field(fr, depth=d)
        except Exception as e:
            print(f"  [СТОП] кадр {i}: {e!r}")
            return 1
        _y0g, _flm = floor_of(d, _LAW)
        _floor = _flm
        pos = dict(getattr(rt, "_object_pos", {}) or {})
        held = {s["id"] for s in (getattr(rt, "_object_last_seen", None) or [])}
        cur = []
        for cl, reg, sz in _gt_regions(sem):
            # ① продолжение эталонной дуги — по перекрытию с прошлым кадром
            tid, best = None, 0.0
            for ptid, pcl, preg in prev:
                if pcl != cl:
                    continue
                v = int((preg & reg).sum()) / max(sz, 1)
                if v > best:
                    tid, best = ptid, v
            if tid is None or best < 0.3:
                tid = nxt_tid
                nxt_tid += 1
                tracks[tid] = {"frames": [], "areas": [], "ids": []}
            cur.append((tid, cl, reg))
            # ② какая ЛИЧНОСТЬ накрывает эту вещь — по опубликованному bbox
            oid, cov = None, 0.0
            ys, xs = np.where(reg)
            for k, pv in pos.items():
                if k not in held:
                    continue
                bb = pv.get("bbox")
                if not bb:
                    continue
                x0, y0, x1, y1 = bb
                c = float(((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)).mean())
                if c > cov:
                    oid, cov = k, c
            tracks[tid]["frames"].append(i)
            tracks[tid]["areas"].append(sz)
            tracks[tid]["ids"].append(oid if cov >= COVER else None)
            if cov < COVER:                       # ⊙ ГДЕ ОНА, КОГДА НЕ ВИДНА: под полом органа?
                unseen_tot += 1
                if float(_floor[reg].mean()) > 0.5:
                    unseen_floor += 1
        prev = cur

    arcs = [t for t in tracks.values() if len(t["frames"]) >= 3]
    if not arcs:
        print("  [нет данных] — эталонных дуг не набралось")
        return 1
    lens = np.array([len(t["frames"]) for t in arcs])
    grow = np.array([t["areas"][-1] / max(t["areas"][0], 1) for t in arcs])
    seen_ids = [[x for x in t["ids"] if x is not None] for t in arcs]
    n_ids = np.array([len(set(s)) for s in seen_ids])
    covered = np.array([len(s) / len(t["ids"]) for s, t in zip(seen_ids, arcs)])

    # ③ пережитый рост: самый длинный отрезок дуги с ОДНИМ id, и рост площади на нём
    survived, switch_at, switch_grow = [], [], []
    for t in arcs:
        best_run, run, cur_id, start = (0, 0), 0, None, 0
        for k, oid in enumerate(t["ids"]):
            if oid is not None and oid == cur_id:
                run += 1
            else:
                if run > best_run[0]:
                    best_run = (run, start)
                cur_id, run, start = oid, 1 if oid is not None else 0, k
                if oid is not None and k > 0 and t["ids"][k - 1] is not None:
                    switch_at.append(t["areas"][k])
                    switch_grow.append(t["areas"][k] / max(t["areas"][k - 1], 1))
        if run > best_run[0]:
            best_run = (run, start)
        ln, st = best_run
        if ln >= 2:
            survived.append(t["areas"][min(st + ln - 1, len(t["areas"]) - 1)] / max(t["areas"][st], 1))

    print()
    print(f"{os.path.basename(DATA)} · кадров {n} · эталонных дуг {len(arcs)}")
    print()
    print("① ДУГИ ЭТАЛОНА")
    print(f"   длина дуги, кадров: медиана {np.median(lens):.0f} · 90-й {np.percentile(lens,90):.0f} "
          f"· макс {lens.max()}")
    print(f"   РОСТ за дугу (площадь конец÷начало): медиана {np.median(grow):.2f}× · "
          f"90-й {np.percentile(grow,90):.2f}× · доля растущих {(grow>1.2).mean():.0%}")
    print()
    print("② ЛИЧНОСТЕЙ НА ДУГУ")
    print(f"   вещь ВИДНА субстрату в {np.median(covered):.0%} кадров своей дуги (медиана)")
    print(f"   личностей на дугу: медиана {np.median(n_ids):.0f} · макс {n_ids.max()} · "
          f"дуг с ОДНОЙ личностью {(n_ids==1).mean():.0%} · вовсе не найдено {(n_ids==0).mean():.0%}")
    print()
    print("③ ПЕРЕЖИТЫЙ РОСТ — во сколько раз выросла вещь, пока держался ОДИН id")
    if survived:
        sv = np.asarray(survived)
        print(f"   медиана {np.median(sv):.2f}× · 90-й {np.percentile(sv,90):.2f}× · макс {sv.max():.2f}× "
              f"(дуг с удержанием ≥2 кадров {len(sv)}/{len(arcs)})")
    else:
        print("   [нет] — ни одна личность не продержалась двух кадров подряд")
    print()
    print("④bis ГДЕ ВЕЩЬ, КОГДА ЕЁ НЕ ВИДНО")
    print(f"   предъявлений без личности: {unseen_tot} · из них ПОД ПОЛОМ органа: "
          f"{unseen_floor} = {unseen_floor/max(unseen_tot,1):.0%}")
    print()
    print("④ ГДЕ РВЁТСЯ")
    if switch_at:
        sa, sg = np.asarray(switch_at), np.asarray(switch_grow)
        print(f"   смен личности: {len(sa)} · размер вещи в момент смены: медиана {np.median(sa):.0f} px "
              f"· мгновенный рост при смене: медиана {np.median(sg):.3f}×")
        print(f"   ⊙ для сравнения — мгновенный рост БЕЗ смены: медиана "
              f"{np.median([t['areas'][k]/max(t['areas'][k-1],1) for t in arcs for k in range(1,len(t['areas'])) if t['ids'][k] is not None and t['ids'][k]==t['ids'][k-1]] or [float('nan')]):.3f}×")
    else:
        print("   смен не зафиксировано")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
