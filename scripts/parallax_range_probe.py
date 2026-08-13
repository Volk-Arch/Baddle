"""parallax_range — ДАЁТ ЛИ СОБСТВЕННОЕ ДВИЖЕНИЕ ДАЛЬНОСТЬ, КОТОРОЙ НЕ ДАЁТ ПАРА ГЛАЗ.

⚠⚠ ПОВОД (08-13). `false_mass_probe` говорит: 94.7% массы, которую заявляет субстрат, выдумана, и
сидит она на 10-20 высотах глаза. Разведка признаков тем же днём показала, ГДЕ дефект: связка
«медиана строки ⊕ избыток» на ИСТИННОЙ глубине разделяет пол и торчащее почти идеально (AUC 0.979),
а на ЗАРАБОТАННОЙ падает до 0.646 — потеря 0.334, самая большая из четырёх соперников. ⇒ чинить
надо не поле, а КАНАЛ, и единственный оставшийся источник дальности — собственное движение.

## ГЕОМЕТРИЯ, ИЗ КОТОРОЙ ВЫВЕДЕНА ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона)

Машина едет ВДОЛЬ ВЗГЛЯДА, а не вбок, и это меняет закон. Точка на удалении `Z`, отстоящая от
фокуса расширения на `r` пикселей, при пройденной базе `b` смещается радиально на `r·b/Z`; у точки
пола, снимаемой строкой `dy` ниже горизонта, это `f·h·b/Z²`. У пары глаз диспаритет `f·b_s/Z`.
Обе величины меряются ОДНИМ фазовым шумом σ, значит относительная ошибка дальности выходит

    параллакс   σ·Z² / (2·f·h·b)          стерео   σ·Z / (f·b_s)

    ⇒ ПАРАЛЛАКС ЛУЧШЕ ПРИ  Z < 2·h·b / b_s = 47·b  метров

При h = 1.5 м и b_s = 64 мм: за один толстый тик (b ≈ 0.18 м на нынешней средней 1 м/с) параллакс
лучше лишь до 8 м; за секунду (b ≈ 1 м) — до 47 м; чтобы ПРЕВЗОЙТИ предел пары (68 м = 45.5 высот),
нужна база больше 1.45 м, то есть около полутора секунд накопления.
⇒ **выигрыш в дальности покупается ВРЕМЕНЕМ**, и прибор обязан мерить по РАЗНЫМ базам, иначе он
ответит про одну и выдаст это за ответ про способ.

  · подтвердится ⇒ порог по базе виден в таблице как пересечение строк «параллакс» и «стерео»,
    и он ложится на 47·b. Тогда лечение дальности есть накопление, а не другой алгоритм;
  · параллакс проигрывает ВЕЗДЕ, включая ближнюю зону ⇒ движение не несёт дальности в этом мире
    (нечего сопоставлять / эгодвижение грязное), и пункт закрывается ОТРИЦАТЕЛЬНО;
  · параллакс выигрывает и на БОЛЬШИХ Z вопреки закону ⇒ соврал прибор, а не геометрия: искать
    подсказку (истинная база, истинный фокус расширения) раньше, чем радоваться.

## ТОЖДЕСТВО В СОПЕРНИКАХ — ИНАЧЕ ЧИТАТЬ НЕЛЬЗЯ

Семейство «задержать ⊕ сравнить» содержит «не преобразовывать» (сдвиг 0 ⇔ `Z → ∞`), и на слабом
сигнале оно выигрывает: так параллакс уже давал ошибку 620%, ОДИНАКОВУЮ в двух прогонах (08-04).
Поэтому здесь два предохранителя, и оба обязательны:
  · **запас над тождеством** берётся у самого примитива (`best_fit ... identity=(0,0)`) и клетки с
    нулевым запасом выбывают — это «не измерилось», а не «бесконечно далеко»;
  · **соперник «НИЧЕГО НЕ ДЕЛАТЬ» — ПЛОСКИЙ ПОЛ**: `Z = f·h/dy`, чистая геометрия строки, без
    единого сопоставления. Это то, что поле и так предполагает. Считывание, не побеждающее плоского
    пола, не добавляет ничего, как бы красиво оно ни было выведено.

## БАЗА БЕРЁТСЯ У МИРА, И ЭТО ОБЪЯВЛЕНО

Вопрос C1 — «несёт ли ДВИЖЕНИЕ дальность», а не «умеет ли субстрат мерить свою скорость». Поэтому
база берётся истинной (пройденный путь у мира), и рядом печатается, во что обойдётся собственная
оценка темпа: `_pace_abs` покадрово согласуется с истинной скоростью на −0.2 (`drive_reference`,
08-13), и если ответ упирается в базу, то следующий вопрос — про неё, а не про параллакс.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/parallax_range_probe.py
     PR_FRAMES — кадров (600) · PR_SEED — сид (0) · PR_LAGS — базы в толстых тиках (1,2,4,8)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("PR_FRAMES", 600))
SEED = int(os.environ.get("PR_SEED", 0))
LAGS = [int(x) for x in os.environ.get("PR_LAGS", "1,2,4,8").split(",")]
PATCH = 48                      # сторона заплаты в пикселях источника
MAX_PX = 10                     # предел поиска сдвига — из `flow_ego`, не своё число

from utils.determinism import pin  # noqa: E402

pin()


def main():
    import inspect

    from process.carla_host import VIEW_M as _VIEW, _DEPTH_SCALE as _SC, EYE_H_M as _H
    from process.delay_compare import best_fit, shift_xy
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=0.4)
    law = world.depth_law()
    fov, hfrac = float(law["fov_deg"]), float(law["horizon_frac"])
    steer = throttle = 0.0
    hist = []                                   # (серый кадр, пройденный путь, поза)
    rows = []                                   # (полоса Z, база, |ΔZ|/Z параллакс · стерео · пол)
    n_ident = n_all = 0
    try:
        for i in range(FRAMES):
            world.step(0.06, steer=steer, throttle=throttle)
            frame = world.render()
            d_true_near = np.asarray(world.depth, dtype=float).copy()
            crashed, cspeed, kinds = world.take_hits()
            thin = (i % 3 != 0)
            kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                      depth_law=law, crashed=crashed, crash_speed=cspeed, crash_kinds=kinds,
                      skip_recall=True, dt=0.06, thin=thin)
            if not thin:
                kw["frame_right"] = world.render_right()
            tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
            m = tr.get("motor") or {}
            steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
            if thin:
                continue
            g = np.asarray(frame, dtype=float)
            g = g.mean(-1) if g.ndim == 3 else g
            ag = world.env.agent
            pos = np.array([float(ag.position[0]), float(ag.position[1])])
            trav = (0.0 if not hist else hist[-1][1] + float(np.linalg.norm(pos - hist[-1][2])))
            hist.append((g, trav, pos))
            if len(hist) < max(LAGS) + 1:
                continue
            H, W = g.shape
            # ГЕОМЕТРИЯ КАДРА — та же, что у поля: фокус в пикселях из угла, горизонт из контракта
            fpx = 0.5 * W / np.tan(np.radians(0.5 * fov))
            y_hor = hfrac * H
            # ⊙ ИСТИНА в метрах — обратный закон канала, сторона МИРА
            z_true = _VIEW * (1.0 - np.clip(d_true_near, 0.0, _SC) / _SC)
            # ⊙ СТЕРЕО — то, чем субстрат живёт сейчас, взятое у него же
            vs = getattr(rt, "_video_stream", None)
            dm = getattr(vs, "_depth_map", None)
            if dm is None:
                continue
            dmn = np.asarray(dm, dtype=float)
            z_ster_full = _VIEW * (1.0 - np.clip(dmn, 0.0, _SC) / _SC)
            for lag in LAGS:
                prev_g, prev_tr, _pp = hist[-1 - lag]
                b = float(trav - prev_tr)
                if b < 1e-3:
                    continue
                # ⊙⊙ ВРАЩЕНИЕ СНИМАЕТСЯ ГЛОБАЛЬНЫМ СДВИГОМ. Малый поворот двигает ВЕСЬ кадр почти
                # одинаково, перенос — тем сильнее, чем ближе точка. Общий сдвиг меряется тем же
                # примитивом по всему кадру и вычитается; остаток и есть радиальное расширение.
                gp, _ga, _gm = best_fit(
                    g[::4, ::4], prev_g[::4, ::4], shift_xy,
                    [(dx, dy) for dx in range(-6, 7) for dy in range(-3, 4)], identity=(0, 0))
                gdx, gdy = (4.0 * gp[0], 4.0 * gp[1]) if gp is not None else (0.0, 0.0)
                for cy in range(int(y_hor) + PATCH, H - PATCH, PATCH):
                    for cx in range(PATCH, W - PATCH, PATCH):
                        sl = (slice(cy - PATCH // 2, cy + PATCH // 2),
                              slice(cx - PATCH // 2, cx + PATCH // 2))
                        zt = float(np.median(z_true[sl]))
                        if not (1.0 < zt < _VIEW - 1.0):
                            continue
                        p, ag_, mg = best_fit(
                            g[sl], prev_g[sl], shift_xy,
                            [(dx, dy) for dx in range(-MAX_PX, MAX_PX + 1)
                             for dy in range(-MAX_PX, MAX_PX + 1)], identity=(0, 0))
                        n_all += 1
                        if p is None or mg is None or mg <= 0.0:
                            n_ident += 1              # тождество победило — «не измерилось»
                            continue
                        # радиальное направление от фокуса расширения (горизонт ⊕ центр ширины)
                        rx, ry = float(cx) - 0.5 * W, float(cy) - y_hor
                        r = float(np.hypot(rx, ry))
                        if r < 8.0:
                            continue                  # у самого фокуса переноса не видно ПО ЗАКОНУ
                        fr = ((float(p[0]) - gdx) * rx + (float(p[1]) - gdy) * ry) / r
                        if fr <= 1e-3:
                            continue
                        z_par = r * b / fr
                        z_st = float(np.median(z_ster_full[sl])) if z_ster_full.shape == g.shape \
                            else float("nan")
                        # ⊙ СОПЕРНИК «НИЧЕГО НЕ ДЕЛАТЬ»: плоский пол по строке, без сопоставления
                        z_fl = fpx * _H / max(float(cy) - y_hor, 1e-6)
                        # ⊗⊗⊗⊗ И ЗАПЛАТЫ ОБЯЗАНЫ БЫТЬ РАЗДЕЛЕНЫ НА ПОЛ И ТОРЧАЩЕЕ. Первая редакция
                        # мерила по всем сразу и получила «плоский пол точен как стерео» — верно и
                        # бесполезно: заплаты почти все лежат на дороге, где плоское допущение
                        # ВЕРНО ПО ПОСТРОЕНИЮ. Дальность нужна не полу, а вещам, которые из него
                        # торчат, и только на них соперники различимы. Признак — высота над
                        # плоскостью дороги, подобие треугольников: `h·(1 − Z/Z_пола)`.
                        thing = 1.0 if (_H * (1.0 - zt / max(z_fl, 1e-6))) > 0.25 else 0.0
                        rows.append((zt, b, abs(z_par - zt) / zt,
                                     abs(z_st - zt) / zt if np.isfinite(z_st) else np.nan,
                                     abs(z_fl - zt) / zt, float(lag), thing))
    finally:
        world.close()

    if not rows:
        print("⊗ ни одной судимой заплаты — вопрос не задаётся")
        return 1
    a = np.array(rows, dtype=float)
    print(f"\nкадров {FRAMES} · сид {SEED} · заплат судимо {len(a)} · "
          f"тождество победило на {n_ident}/{n_all} ({n_ident / max(n_all, 1):.1%})")
    print(f"из них ТОРЧАЩИХ (выше 0.25 м над плоскостью дороги) {int(a[:, 6].sum())} "
          f"({a[:, 6].mean():.1%})")
    print("\nОТНОСИТЕЛЬНАЯ ОШИБКА ДАЛЬНОСТИ (медиана |ΔZ|/Z, меньше — лучше)\n")
    for thing, lbl in ((0.0, "ПОЛ — здесь плоское допущение верно ПО ПОСТРОЕНИЮ"),
                       (1.0, "ТОРЧАЩЕЕ — ради него дальность и нужна")):
        print(f"── {lbl}")
        print(f"{'база, м':>10}{'полоса Z, м':>14}{'заплат':>8}{'ПАРАЛЛАКС':>12}{'стерео':>10}"
              f"{'плоский пол':>13}{'порог 47·b':>12}")
        for lag in LAGS:
            s = a[(a[:, 5] == lag) & (a[:, 6] == thing)]
            if not len(s):
                continue
            bmed = float(np.median(s[:, 1]))
            for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 1e9)):
                m = (s[:, 0] >= lo) & (s[:, 0] < hi)
                if m.sum() < 20:
                    continue
                hi_s = "∞" if hi > 1e8 else f"{hi:g}"
                print(f"{bmed:>10.2f}{f'{lo:g}…{hi_s}':>14}{int(m.sum()):>8}"
                      f"{np.median(s[m, 2]):>12.2f}{np.nanmedian(s[m, 3]):>10.2f}"
                      f"{np.median(s[m, 4]):>13.2f}{47 * bmed:>12.1f}")
            print()
    print("  ⊙ читать ПО СТРОКЕ: параллакс обязан быть ниже стерео ровно там, где полоса Z лежит")
    print("    ЛЕВЕЕ порога 47·b, и выше — правее. Совпадение перехода с порогом и есть")
    print("    подтверждение закона; несовпадение — вопрос к прибору, а не к геометрии.")
    print("  ⊙ «плоский пол» — соперник БЕЗ единого сопоставления. Считывание, его не побеждающее,")
    print("    не добавляет ничего: поле этот прогноз и так делает.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
