"""field_truth — СУДЬЯ ПОЛЯ ДОСТУПНОСТИ, а не езды. Что поле считает проезжим против того, что проезжимо.

⚠⚠⚠⚠ ПОВОД (08-26). У Ψ и объектного этажа судей пять (`scene_truth` · `object_truth` ·
`object_vitals` · `honesty` · `channel_truth`), а у поля — ОДНА ЕЗДА: сорок минут, и шум в ней
больше эффекта (два прогона одного кода дали corr +0.175 и −0.524). Оттого архитектурные резы в
поле шли вслепую и вязли неделями. `field_occupancy_probe`, чьё имя обещало этот вопрос, спрашивал
СОВСЕМ ДРУГОЕ (оседание в `belief_core`) и снесён вместе со своим закрытым вопросом.

## ИСТИНА — ГЕОМЕТРИЧЕСКАЯ, А НЕ СЕМАНТИЧЕСКАЯ

Поле не знает классов и знать не должно («дороги как сущности нет, она есть ГРАДИЕНТ»). Значит и
судить его классом нельзя: тротуар лежит В ПЛОСКОСТИ и по геометрии проезж, а по классу нет.
Истина здесь одна: **торчит ли что-то из плоскости земли в этом направлении**.

    z_земли(θ) = 1/tan θ            высот глаза, точная для плоскости на высоте камеры
    ЗАНЯТО     z_истина < 0.85·z_земли        ← что-то стои́т ближе, чем была бы земля
    СВОБОДНО   |z_истина − z_земли| < 0.15·z_земли
    ⊘ выше горизонта не судится вовсе: там земли нет, и «проезжести» тоже.

⚠ Высота глаза берётся ЖИВАЯ (`law["eye_h_live"]`), а объявленная — только когда живой нет: 08-23
мерено, что объявлено 1.5 м при камере на 2.043, и судья с объявленной судил бы свою ошибку.
⊙ На `carla_truth` живая объявлена нулём ⇒ берётся 1.5, и это ПОДТВЕРЖДЕНО замером: у самой земли
`z_истина / z_земли` = 1.009 на 3-5 высотах. На 10-40 отношение уходит к 1.08 — либо наклон камеры,
либо уклон дороги; это СМЕЩЕНИЕ судьи, и его надо помнить, читая дальние полосы.

## ЧТО ЧИТАЕТСЯ (пары обязательны — поодиночке каждая геймится)

  ① ЗАНЯТО      точность и полнота `state == 2` против истины. ⚠ Читать С ②: поле, которое всюду
                говорит «не знаю», имеет идеальную точность и не несёт ничего.
  ② ОХВАТ       доля клеток `state == 0`. Растёт вместе с точностью ⇒ поле не поумнело, а замолчало.
  ③ ТЕМП        СЛЕДИТ ли `v_open` за истинно допустимой скоростью (закон Ли на ИСТИННОМ пробеге).
                Мера — корреляция по кадрам, а не отношение: отношением соперник «всегда полный
                ход» выигрывает ПО ПОСТРОЕНИЮ, потому что он ближе к пределу и при этом слеп.
                Отношение печатается рядом как СМЕЩЕНИЕ (>1 — едет быстрее, чем успеет встать).
  ④ ПРИЦЕЛ      доля кадров, где клетка прицела ПО ИСТИНЕ занята — «целюсь ли я в стену».

⊙ СОПЕРНИК, КОТОРЫЙ ВЫИГРЫВАТЬ НЕ ДОЛЖЕН (правило дома, 08-25): «всегда полный ход» — величина,
не несущая ни бита. По корреляции у неё ноль ПО ПОСТРОЕНИЮ, и если подсудимый не выше нуля
уверенно, значит темпа он не несёт тоже.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth .venv/Scripts/python.exe scripts/field_truth_probe.py
     FT_N=… кадров (умолчание 60)
"""
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("FT_N", 60))
OCC_BAR = 0.85          # ближе этой доли земли ⇒ что-то торчит
FLAT_BAR = 0.15         # ближе этой доли к земле ⇒ это и есть земля


def main() -> int:
    need = ("frames.npy", "depths.npy")
    if not all(os.path.exists(os.path.join(DATA, f)) for f in need):
        print(f"  [SKIP] нужны {', '.join(need)} в {DATA}")
        return 1
    frames = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r")
    deps = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    _rp = os.path.join(DATA, "frames_right.npy")
    rights = np.load(_rp, mmap_mode="r") if os.path.exists(_rp) else None

    from adapters.phase_visual import set_retina
    from api.runtime import Runtime
    from process.video import _sample_angles
    from utils.recording import open_set

    rec = open_set(n=N)
    law = rec.feed_kwargs(0).get("law") if rec is not None else None
    if not law:
        print("  [SKIP] у записи нет закона камеры")
        return 1
    eye_h = float(law.get("eye_h_live") or law["eye_h"])
    rt = Runtime(auto_load=False)

    occ_tp = occ_fp = occ_fn = 0
    unknown, cells = 0, 0
    pace, rival, aim_wall, aim_n = [], [], 0, 0
    used = 0
    for i in range(min(N, len(frames))):
        fr = np.asarray(frames[i])
        set_retina(fr.shape[1])
        rt.feed_video_frame(fr, depth_law=law, skip_recall=True, dt=0.06,
                            frame_right=(None if rights is None else np.asarray(rights[i])))
        vs = getattr(rt, "_video_stream", None)
        fld = getattr(vs, "_last_field", None)
        if fld is None or getattr(fld, "state", None) is None or i < 4:
            continue
        thy, thx = fld.angles()
        st = np.asarray(fld.state)
        if st.shape != (len(thy), len(thx)):
            continue
        used += 1
        # ── истина на углах поля
        zt = _sample_angles(np.asarray(deps[i], float) / eye_h, law, thy, thx)
        zg = np.where(thy > 1e-6, 1.0 / np.maximum(np.tan(thy), 1e-9), np.inf)[:, None]
        below = np.isfinite(zg) & np.isfinite(zt) & (zt > 0.5)
        occ_t = below & (zt < OCC_BAR * zg)
        free_t = below & (np.abs(zt - zg) < FLAT_BAR * zg)
        judged = occ_t | free_t
        # ① занято — точность и полнота, ② охват
        said_occ = (st == 2) & judged
        occ_tp += int((said_occ & occ_t).sum())
        occ_fp += int((said_occ & free_t).sum())
        occ_fn += int((occ_t & (st != 2)).sum())
        unknown += int(((st == 0) & judged).sum())
        cells += int(judged.sum())
        # ③ темп: истинный пробег по коридору тела против закона Ли
        _bh = float(getattr(fld, "body_half", 0.6))
        x_h = zg * np.tan(thx)[None, :]
        lane = np.abs(x_h) < 2.0 * _bh
        _oc = np.where(occ_t & lane, zt, np.inf)
        z_block = float(np.nanmin(_oc)) if np.isfinite(_oc).any() else float(np.nanmax(zt[below]))
        v_true = math.sqrt(max(2.0 * float(getattr(fld, "a_brake", 3.0)) * max(z_block, 1e-3), 1e-6))
        v_des = float(law["v_design"])
        pace.append((float(fld.v_open) * v_des, v_true))     # (что сказало поле, что позволял мир)
        rival.append(1.0 * v_des / max(v_true, 1e-6))       # соперник: «всегда полный ход»
        # ④ прицел: занята ли по истине клетка, куда целится поле
        _a = float(getattr(fld, "aim", 0.0))
        _c = int(np.argmin(np.abs(np.tan(thx) - _a)))
        _col = occ_t[:, _c]
        aim_n += 1
        aim_wall += int(bool(_col.any() and not free_t[:, _c].any()))

    if not used:
        print("  [SKIP] поле не построилось ни разу")
        return 1
    prec = occ_tp / max(occ_tp + occ_fp, 1)
    rec_ = occ_tp / max(occ_tp + occ_fn, 1)
    print(f"{os.path.basename(DATA)} — {used} полей · клеток судимых {cells}")
    print()
    print("① ЗАНЯТО против геометрической истины (⚠ читать вместе с ②)")
    print(f"   точность {prec:.3f} · полнота {rec_:.3f}   (TP {occ_tp} · FP {occ_fp} · FN {occ_fn})")
    print("② ОХВАТ")
    print(f"   «не знаю» {unknown / max(cells, 1):.1%} судимых клеток")
    print("③ ТЕМП против закона Ли на ИСТИННОМ пробеге")
    p = np.asarray(pace, float)
    said, allow = p[:, 0], p[:, 1]
    _c = (float(np.corrcoef(said, allow)[0, 1])
          if len(said) > 2 and said.std() > 1e-9 and allow.std() > 1e-9 else float("nan"))
    print(f"   СЛЕДИТ ли за миром: corr(v_open, v_допустимая) = {_c:+.3f}")
    print(f"   ⊙ соперник «всегда полный ход»: corr = 0.000 ПО ПОСТРОЕНИЮ — он обязан проиграть")
    print(f"   смещение: медиана поле/истина {np.median(said / np.maximum(allow, 1e-6)):.3f} "
          f"(>1 = едет быстрее, чем успеет встать)")
    print("④ ПРИЦЕЛ")
    print(f"   целится в занятое {aim_wall / max(aim_n, 1):.1%} кадров")
    print()
    print("⊙ ① и ② читать ВМЕСТЕ: точность растёт вместе с «не знаю» = поле замолчало, а не поумнело.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
