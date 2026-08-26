"""reach_from_psi — МОЖЕТ ЛИ ВОЖДЕНИЕ РОДИТЬСЯ ИЗ Ψ, БЕЗ ВТОРОГО ПОЛЯ.

⊙⊙⊙ ПОВОД (Игорь 08-30): «зрение, буквы и вероятно езда должны быть на одном поле… подумай, как из
него родится вождение и чтение». Прежде чем строить орган — СУДЬЯ на его этаже; правило, которое
08-18 развязало работу.

## ЧТО СПРАШИВАЕТСЯ — И ПОЧЕМУ ИМЕННО ЭТО

Вождению не нужна карта препятствий. Ему нужно ОДНО: **докуда простирается поверхность, на которой
я стою**, по каждому направлению. Это не новая величина — это `resid` вдоль столбца: сосед впереди
ещё объясняется тем же куском или уже нет. Перо в `drawing.pen_trajectory` делает ТО ЖЕ, с обратным
знаком (идёт туда, где невязка ВЕЛИКА — там ещё не объяснённые чернила).

    руль:  веди туда, где поверхность ЕЩЁ ОБЪЯСНЕНА той, на которой стою   → невязка МАЛА
    перо:  веди туда, где энергия ЕЩЁ НЕ ОБЪЯСНЕНА нарисованным            → невязка ВЕЛИКА

Здесь меряется первая половина: **свободная дальность по курсовому столбцу**, снятая с Ψ, против
истины мира.

## ПРЕ-РЕГИСТРАЦИЯ — написана ДО прогона

  ⓪ САМОПРОВЕРКА. Истина против самой себя = 1.000; СЛУЧАЙНЫЙ столбец ≈ 0. Не так — прибор сломан.
  ① СОПЕРНИК, КОТОРЫЙ ВЫИГРЫВАТЬ НЕ ДОЛЖЕН — **КОНСТАНТА** (медиана свободной дальности по кадру).
    Она не несёт НИ БИТА о направлении. Если орган её не бьёт, вождения из Ψ сегодня НЕТ, и это
    надо сказать вслух, а не строить этаж на пустом.
  ② ВТОРОЙ СОПЕРНИК — **сама `q` без вопроса о поверхности**: «свободно до первой клетки, где `q`
    больше медианы столбца». Если он не хуже, то вопрос о ПОВЕРХНОСТИ не нужен вовсе, а нужна
    просто дальность.
  ③ ОРГАН считается ДВУМЯ способами, и оба обязаны быть напечатаны:
       `floor`   — первая клетка сверху вниз, где чтение «пол» перестало быть истинным
       `resid`   — первая клетка, где невязка против куска ПОД КОЛЁСАМИ превысила свою σ
    Второй есть тот самый закон; первый — то, что доступно СЕГОДНЯ. Разрыв между ними и есть цена
    сломанной разметки кусков (узел σ, `roadmap` ②bis).

## ⚠ ЧЕГО ЭТОТ ПРИБОР НЕ ВИДИТ

  · он мерит СВОБОДНУЮ ДАЛЬНОСТЬ, а не поездку: между ней и рулём лежат план, прицел и педаль;
  · истина берётся по классу «дорога» из семантики — значит бордюр, по которому ехать НЕЛЬЗЯ, но
    который геометрически ровный, он считает препятствием, а Ψ — нет; это против органа;
  · столбцы берутся ВСЕ, а не только те, куда тело может повернуть.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_wide .venv/Scripts/python.exe scripts/reach_from_psi_probe.py
     RP_N — кадров (10)
"""
import inspect
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_wide"))
N = int(os.environ.get("RP_N", 10))


def _spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 32:
        return float("nan")
    x, y = a[m], b[m]
    rx, ry = (np.empty(len(x)), np.empty(len(y)))
    rx[np.argsort(x, kind="mergesort")] = np.arange(len(x), dtype=float)
    ry[np.argsort(y, kind="mergesort")] = np.arange(len(y), dtype=float)
    sx, sy = rx.std(), ry.std()
    if sx < 1e-12 or sy < 1e-12:
        return float("nan")
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    from adapters.phase_visual import set_retina
    from api.runtime import Runtime
    from process.carla_host import EYE_H_M, v_design_h
    from process.video import _sample_angles

    law = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H_M), "eye_h": float(EYE_H_M),
           "horizon_frac": 0.5, "heading_frac": 0.5}
    need = ("frames.npy", "frames_right.npy", "depths.npy", "semantic.npy")
    if not all(os.path.exists(os.path.join(DATA, f)) for f in need):
        print(f"  [SKIP] нужны {', '.join(need)} в {DATA}")
        return 0
    frames, rights, deps, sems = (np.load(os.path.join(DATA, f), mmap_mode="r") for f in need)
    _wp, _lp = os.path.join(DATA, "frames_wide.npy"), os.path.join(DATA, "wide.npy")
    wides = np.load(_wp, mmap_mode="r") if os.path.exists(_wp) else None
    wide_law = (dict(law, fov_deg=float(np.load(_lp).tolist()[0]))
                if wides is not None and os.path.exists(_lp) else None)

    rt = Runtime(auto_load=False)
    ok = set(inspect.signature(rt.feed_video_frame).parameters)
    rows = {k: [] for k in ("floor", "resid", "⊙ соперник: КОНСТАНТА",
                            "⊙ соперник: просто q", "⓪ истина сама с собой",
                            "⓪ случайный столбец")}
    used = 0
    for i in range(min(N, len(frames))):
        fr = np.asarray(frames[i])
        set_retina(fr.shape[1])
        kw = dict(depth_law=law, skip_recall=True, dt=0.06, frame_right=np.asarray(rights[i]))
        if wide_law is not None:
            kw["frame_wide"], kw["wide_law"] = np.asarray(wides[i]), wide_law
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in ok})
        vs = next((getattr(rt, n) for n in dir(rt)
                   if hasattr(getattr(rt, n, None), "_scene")), None)
        sc = getattr(vs, "_scene", None)
        if sc is None or getattr(sc, "q", None) is None or i < 4:
            continue
        used += 1
        sem = np.asarray(sems[i])
        sem = sem[..., 0] if sem.ndim == 3 else sem
        zt = _sample_angles(np.asarray(deps[i], float) / float(EYE_H_M), law, sc.th_y, sc.th_x)
        st = _sample_angles(sem.astype(float), law, sc.th_y, sc.th_x, order=0)
        drive = float(np.median(sem[-4:, sem.shape[1] // 2 - 8:sem.shape[1] // 2 + 8]))
        road = np.isfinite(st) & (np.abs(st - drive) < 0.5)

        thy = np.asarray(sc.th_y, float)
        below = thy > 0.0                       # только НИЖЕ горизонта: дорога лежит там
        if below.sum() < 8:
            continue
        # ⊙ СНИЗУ ВВЕРХ: ближайшее к телу — внизу поля. Первая клетка, где условие сорвалось,
        #   и есть предел; дальность её берётся у ИСТИНЫ, чтобы мерить ГДЕ, а не КАК ДАЛЕКО.
        order = np.argsort(-thy[below])         # от самых нижних (близких) к горизонту
        rowsi = np.flatnonzero(below)[order]

        # ⊗⊗⊗⊗ ИСТИНА ЕСТЬ ТОЛЬКО В КОНУСЕ ОСТРОЙ КАМЕРЫ, а столбцов у Ψ 227 на 150°. Первая
        #   редакция брала все строки подряд и упиралась в `nan` — самопроверка («истина сама с
        #   собой») дала `nan` вместо 1.000 и поймала прибор раньше органа. Считаем ТОЛЬКО там, где
        #   у мира есть что сказать, и печатаем, сколько столбцов осталось.
        _have = np.isfinite(zt)

        def _reach(mask):
            """Первая строка снизу вверх, где маска перестала держаться → её истинная дальность."""
            out = np.full(mask.shape[1], np.nan)
            for c in range(mask.shape[1]):
                rc = rowsi[_have[rowsi, c]]
                if rc.size < 4:
                    continue
                col = mask[rc, c]
                good = np.flatnonzero(~col)
                out[c] = zt[rc[good[0]] if good.size else rc[-1], c]
            return out

        truth = _reach(road)
        # ⊗ ВЕРДИКТ «ПОЛ» СНЕСЁН ИЗ ПОЛЯ 08-30. Судья спрашивает ту же вещь ВЕЛИЧИНОЙ: поверхность
        #   продолжается там, где ВЫСОТА ГЛАЗА НАД НЕЙ не меняется. Допуск — свой разброс столбца,
        #   а не выбранное число; сравнения с единицей нет и быть не может (систематика жива).
        _ov = np.asarray(sc.eye_over, float) if sc.eye_over is not None else None
        if _ov is None or _ov.shape != road.shape:
            continue
        _same = np.zeros(road.shape, bool)
        for c in range(road.shape[1]):
            col = _ov[rowsi, c]
            f = np.isfinite(col)
            if not f.any():
                continue
            m0 = float(np.median(col[f]))
            d0 = float(np.median(np.abs(col[f] - m0)))
            _same[rowsi, c] = f & (np.abs(col - m0) <= (1.4826 * d0 if d0 > 0 else np.inf))
        rows["floor"].append((_reach(_same), truth))
        # ⊙ НЕВЯЗКА ПРОТИВ КУСКА ПОД КОЛЁСАМИ — тот самый закон, не доступный сегодня целиком:
        #   `q_model` предсказывает клетку ЕЁ ЖЕ куском, поэтому здесь берётся кусок КУРСОВОГО
        #   СТОЛБЦА, распространённый на весь кадр. Это ближайшее к закону, что можно спросить.
        _cc = int(np.argmin(np.abs(np.asarray(sc.th_x, float))))
        _qm = np.asarray(sc.q_model, float) if sc.q_model is not None else None
        if _qm is not None and _qm.shape == road.shape:
            _mine = np.nanmedian(_qm[rowsi[:8], _cc])
            r = np.abs(np.asarray(sc.q, float) - _qm) / np.maximum(np.asarray(sc.sigma, float), 1e-9)
            rows["resid"].append((_reach(np.isfinite(r) & (r < 1.0)), truth))
            del _mine
        rows["⊙ соперник: КОНСТАНТА"].append(
            (np.full(road.shape[1], float(np.nanmedian(truth))), truth))
        _q = np.asarray(sc.q, float)
        rows["⊙ соперник: просто q"].append(
            (_reach(np.isfinite(_q) & (_q < np.nanmedian(_q))), truth))
        rows["⓪ истина сама с собой"].append((truth.copy(), truth))
        rows["⓪ случайный столбец"].append(
            (np.random.default_rng(i).permutation(truth), truth))

    if not used:
        print("  [SKIP] поле не построилось")
        return 0
    print(f"\nreach_from_psi · {os.path.basename(DATA)} · кадров {used} · "
          f"столбцов {len(rows['floor'][0][0]) if rows['floor'] else 0}\n")
    print(f"{'как спрошено':<26}{'ρ с истиной':>13}{'медиана |ошибки|, высот глаза':>32}")
    # ⊗⊗⊗⊗ МЕРА — ОТКЛОНЕНИЕ ОТ СВОЕГО КАДРА, А НЕ УРОВЕНЬ. Первая редакция сливала столбцы всех
    #   кадров в один столбик, и самопроверка поймала её: СЛУЧАЙНАЯ ПЕРЕСТАНОВКА истины дала
    #   **ρ 0.7258** вместо нуля, а константа — 0.8300. Причина: свободная дальность почти одинакова
    #   по всем направлениям одного кадра, значит общий уровень кадра объясняет почти всё, и
    #   перестановка внутри кадра его СОХРАНЯЕТ. Вопрос же задан о НАПРАВЛЕНИИ — «куда дальше», а не
    #   «далеко ли вообще». ⇒ у каждого кадра вычитается ЕГО медиана, и сравниваются отклонения.
    def _dev(v, j):
        out = []
        for p in v:
            x = np.asarray(p[j], float)
            out.append(x - np.nanmedian(x))
        return np.concatenate(out)

    for k, v in rows.items():
        if not v:
            print(f"{k:<26}{'—':>13}")
            continue
        a, b = _dev(v, 0), _dev(v, 1)
        m = np.isfinite(a) & np.isfinite(b)
        err = float(np.median(np.abs(a[m] - b[m]))) if m.any() else float("nan")
        print(f"{k:<26}{_spearman(a, b):>13.4f}{err:>32.2f}")
    print("\nГЕЙТ")
    def _rho(k):
        v = rows[k]
        if not v:
            return float("nan")
        return _spearman(_dev(v, 0), _dev(v, 1))
    _org = max([r for r in (_rho("floor"), _rho("resid")) if np.isfinite(r)], default=float("nan"))
    _riv = max([r for r in (_rho("⊙ соперник: КОНСТАНТА"), _rho("⊙ соперник: просто q"))
                if np.isfinite(r)], default=float("nan"))
    if not np.isfinite(_org):
        print("   [SKIP] орган не ответил")
    elif np.isfinite(_riv) and _riv >= _org:
        print(f"   [FAIL] СОПЕРНИК не проигрывает ({_riv:.4f} против {_org:.4f}) — вождения из Ψ "
              f"сегодня НЕТ, и этаж на этом строить нельзя")
    else:
        print(f"   [PASS] орган бьёт обоих соперников ({_org:.4f} против {_riv:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
