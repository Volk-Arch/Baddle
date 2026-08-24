"""octave_speed_probe — ТАЕТ ЛИ ПРЕИМУЩЕСТВО БАНКА ОКТАВ С РОСТОМ СКОРОСТИ.

⊗⊗⊗⊗ ВОПРОС, РАДИ КОТОРОГО ПОСТРОЕНА. 08-25 названа рамка: **у канала глубины минимумов МНОГО и они
ПЕРИОДИЧЕСКИЕ** («фаза однозначна лишь внутри полуволны ОТ ПРИОРА»), и весь остаток канала есть один
вопрос — как выбирается ПЕРИОД. Банк октав ⊕ `vouch` ⊕ отбор суть ЦЕНА этой множественности.
⊙ И есть гипотеза, к которой сошлись два независимых хода: **ось диспаратности не обязана быть
СЕТКОЙ — она может быть ВРЕМЕНЕМ.** При движении ближняя и дальняя моды уезжают по сетчатке с РАЗНОЙ
скоростью (`v(δ₁) ≠ v(δ₂)`), и то, что в снимке было смесью, в потоке расходится. Тогда отбор октавы
есть ЗАМЕСТИТЕЛЬ движения, которого органу не хватает, а не механизм по существу.

⚠⚠ **ПРЕ-РЕГИСТРАЦИЯ, ЗАПИСАННАЯ ДО ПРОГОНА.** Если период разворачивается ДВИЖЕНИЕМ, то
преимущество банка над ЛУЧШЕЙ ОДИНОЧНОЙ октавой обязано **ТАЯТЬ С РОСТОМ СКОРОСТИ** и оставаться
только на медленном. Если преимущество от скорости НЕ ЗАВИСИТ — движение период не разворачивает, и
гипотеза неверна ровно так же, как неверна была популяция.
⊙ Знак читается по НАКЛОНУ «преимущество против скорости», а не по одной полосе.

⊗⊗⊗⊗ ПОЧЕМУ ЗАПИСЬ, А НЕ ЖИВОЙ МИР. `channel_truth_probe` идёт от холодного старта с ФИКСИРОВАННЫМ
газом ⇒ скорость там монотонна по кадру, и «быстро» неотличимо от «дальше по маршруту» — ровно то
«длина прогона есть СМЕНА СЦЕНЫ, а не время». Запись `carla_drive_route` снята ЧЕТЫРЬМЯ кругами
ОДНОГО маршрута с разной крейсерской (4.1 · 4.5 · 5.0 · 5.6 м/с) плюс торможения в повороты ⇒ одно
место встречается на РАЗНЫХ скоростях, и связь скорости со сценой рвётся.
⊙ Попутно закрывается записанный долг: у CARLA не было НИ ОДНОГО судьи дальности — `scene_truth`,
`object_truth` и `channel_truth` все ходят в живой MetaDrive, а записи судил только `object_vitals`
(личность, не дальность). То есть физика канала мерена на ОДНОМ мире, а `media` снята на ДРУГОМ.

⊙⊙ ПОЛ ОТРЕЗАЕТСЯ ГЕОМЕТРИЕЙ, А НЕ КЛАССОМ. На клетках пола ответ принадлежит ПЛОСКОСТИ (расхождение
2.7% ещё до всяких правок), поэтому дорожный прибор награждает МОЛЧАНИЕ стерео. Маска здесь
ОБРАТНАЯ — всё, что НЕ пол, — и «пол» берётся из ИСТИНЫ МИРА и углов сетчатки (`z·tanθ ≈ высота
глаза`), а не из семантики: класс — чужое объявление, геометрия — своё.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/octave_speed_probe.py
    OCT=0.10 ...                       одна октава вместо банка
    RT_SET=... PER_LAP=...             набор и сколько кадров брать с круга
"""
from __future__ import annotations

import inspect as _insp
import os
import sys

sys.path.insert(0, r"C:\git\Baddle")

# ⚠ БАНК ОБЪЯВЛЯЕТСЯ ДО ИМПОРТА `phase_visual`: `SPATIAL_FREQS` читается на импорте модуля, и
# выставить ручку после него — значит НЕ ВЫСТАВИТЬ ничего (молчаливый стык, а не ошибка).
_OCT = os.environ.get("OCT", "").strip()
if _OCT:
    os.environ["BADDLE_SPATIAL_FREQS"] = _OCT

import numpy as np  # noqa: E402

SET = os.environ.get("RT_SET", "carla_drive_route")
#: ⊗ КАДРОВ С КАЖДОГО КРУГА, А НЕ ПЕРВЫЕ N. Первая редакция брала `Recording(n=240)` — то есть
#: ТОЛЬКО КРУГ 0, — и вся конструкция записи («четыре круга одного маршрута с разной крейсерской»)
#: не сэмплировалась вовсе: 98% клеток падали в одну полосу скорости. Прибор мерил бы разброс
#: внутри одного круга и звал это зависимостью от скорости.
#: ⚠ Отрезок НЕПРЕРЫВЕН: субстрат есть процесс во времени (приор, держимая картина), и прореживание
#: кадров увеличило бы межкадровое движение — это была бы правка ВХОДА, а не выборки.
PER_LAP = int(os.environ.get("PER_LAP", 90))
WARM = 10
# ⊙ Полосы скорости выбраны ДО прогона по гистограмме записи, не по результату.
SPEED_BANDS = [(0.0, 2.5), (2.5, 4.5), (4.5, 6.5), (6.5, 99.0)]
Z_LO, Z_HI = 3.0, 40.0


def run() -> dict:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording, POSE_COLS
    import process.video as _V

    pin()
    rec = Recording(SET)
    rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    sp_col = POSE_COLS.index("speed")
    lap_col = POSE_COLS.index("lap")
    out: dict = {b: {"qt": [], "qc": [], "cells": 0, "grid": 0, "fr": 0, "drop": 0}
                 for b in SPEED_BANDS}

    laps = rec.poses[:rec.n, lap_col].astype(int)
    order = []
    for lp in sorted(set(laps.tolist())):
        idx = np.flatnonzero(laps == lp)
        order.extend(idx[:PER_LAP + WARM].tolist())
    print(f"  кругов {len(set(laps.tolist()))} · кадров подано {len(order)}", flush=True)

    for _k, i in enumerate(order):
        first_of_lap = (_k % (PER_LAP + WARM)) < WARM
        thick = (i % 3 == 0)
        fk = rec.feed_kwargs(i)
        kw = dict(depth_law=fk.get("law"), skip_recall=True, dt=0.06, thin=not thick)
        if thick and fk.get("frame_right") is not None:
            kw["frame_right"] = fk["frame_right"]
        rt.feed_video_frame(rec.frame(i), **{k: v for k, v in kw.items() if k in acc})
        sc = getattr(getattr(rt, "_video_stream", None), "_scene", None)
        if sc is None or sc.z is None or first_of_lap:
            continue
        law = fk.get("law") or {}
        eye_h = float(law.get("eye_h", 1.5))
        zt = _V._sample_angles(np.asarray(rec.metres(i), float), law, sc.th_y, sc.th_x)
        # ⊙ ГЕОМЕТРИЧЕСКИЙ ПОЛ: клетка, чья ИСТИННАЯ дальность отвечает высоте глаза при её угле
        # понижения. `th_y` — угол вниз от горизонта, значит у пола `z·tan(th_y) ≈ eye_h`.
        th_y = np.asarray(sc.th_y, float)
        if th_y.ndim == 1:
            th_y = th_y[:, None] * np.ones((1, np.asarray(sc.z).shape[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            z_floor = eye_h / np.maximum(np.tan(np.maximum(th_y, 1e-6)), 1e-6)
        near_floor = np.isfinite(zt) & np.isfinite(z_floor) & (np.abs(zt - z_floor) < 0.15 * z_floor)
        grid = np.isfinite(zt) & (zt > Z_LO) & (zt < Z_HI) & ~near_floor
        zh = np.asarray(sc.z, float)
        m = grid & np.isfinite(zh) & (zh > 0)
        v = float(rec.poses[i, sp_col])
        # ⊗⊗ КАДРЫ СЧИТАЮТСЯ ДО ОТСЕВА, И ОТСЕЯННЫЕ ТОЖЕ. Первая редакция роняла кадр молча
        # (`if m.sum() < 200: continue`) — и руки расходились втрое по числу клеток при охвате
        # 100% у обеих, потому что охват считался ТОЛЬКО по дошедшим. Это та же «медиана без
        # охвата», спрятанная на этаж глубже: доля отвеченного честна, а доля КАДРОВ молчит.
        for b in SPEED_BANDS:
            if b[0] <= v < b[1]:
                if m.sum() < 200:
                    out[b]["drop"] += 1
                    break
                out[b]["fr"] += 1
                out[b]["qt"].append(1.0 / zt[m])
                out[b]["qc"].append(1.0 / (zh[m] * eye_h))
                out[b]["cells"] += int(m.sum())
                out[b]["grid"] += int(grid.sum())
                break
    return out


res = run()
name = os.environ.get("BADDLE_SPATIAL_FREQS", "0.05,0.10,0.25")
print(f"\n  ОКТАВЫ {name:20s} набор {SET} · по {PER_LAP} кадров с круга (+{WARM} прогрев)")
print(f"  {'скорость, м/с':>16}{'кадров':>8}{'молч':>6}{'клеток':>10}{'кл/кадр':>9}{'A':>8}{'|отн.ошибка|':>13}")
for lo, hi in SPEED_BANDS:
    d = res[(lo, hi)]
    if not d["qt"] or sum(len(x) for x in d["qt"]) < 500:
        print(f"  {lo:6.1f}-{hi:<5.1f}   — мало клеток")
        continue
    qt = np.concatenate(d["qt"]); qc = np.concatenate(d["qc"])
    A = np.linalg.lstsq(np.stack([qt, np.ones(qt.size)], axis=1), qc, rcond=None)[0][0]
    err = float(np.median(np.abs(qc - qt) / np.maximum(qt, 1e-9)))
    print(f"  {lo:6.1f}-{hi:<5.1f}{d['fr']:>8}{d['drop']:>6}{qt.size:>10}"
          f"{qt.size/max(d['fr'],1):>9.0f}{A:>8.4f}{err:>12.1%}")
print("\n  ⚠ ЧИТАТЬ ВМЕСТЕ С ОХВАТОМ: правка, меняющая долю отвеченного, двигает медиану ОТБОРОМ.")
