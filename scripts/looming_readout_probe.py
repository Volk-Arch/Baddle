"""НАДВИГАНИЕ: РАДИУС ПЯТНА ПРОТИВ МАСШТАБА ПО СОГЛАСИЮ — какой путь честнее, до переноса.

⊗⊗⊗⊗ ПОВОД. 08-07 в `video._field_movers` руками написан гейт приближения: радиус пятна `rad`
берётся из ПЛОЩАДИ сегмента, его производная `vrad` копится накопительным средним, и движитель
объявляется приближающимся при `vrad·2 > rad` (то есть τ = rad/vrad < 2 с — оптическая τ Ли).
Это РОВНО считывание ③ из `docs/vision-primitive.ru.md` §3 — «задержать ⊕ сравнить» на семействе
МАСШТАБА, — написанное заново вместо того, чтобы быть взятым у примитива. Литмус это запрещает:
дубликат вторичного пути есть неназванный примитив.

⊙⊙ И РАЗНИЦА НЕ В ФОРМЕ, А В ТОМ, ЧЕМ КАЖДЫЙ ПУТЬ РУЧАЕТСЯ ЗА СЕБЯ.
  · **радиус пятна** — величина СЕГМЕНТАЦИИ: она дышит вместе с гейтом массы, и её производная
    превращает пиксель шума в огромный скачок (это уже мерено 07-05 и лечится накопительным
    средним со сбросом — то есть подпоркой, а не измерением). Сказать «я не знаю» ей НЕЧЕМ;
  · **масштаб по согласию** — `best_fit(cur, prev, scale, identity=1.0)`: параметр наилучшего
    совпадения ⊕ **запас над тождеством**. Запас и есть притязание: на слабом сигнале побеждает
    «не преобразовывать», и считывание молчит вместо того, чтобы выдумать приближение.
  ⊙ Своё движение при этом УЖЕ СНЯТО: `_push_frame` варпит окно эгодвижением (сдвиг ⊕ зум), так
    что остаточный масштаб вокруг пятна есть ЕГО СОБСТВЕННОЕ приближение, а не мой ход вперёд.

## ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона)

  ⓪ **САМОПРОВЕРКА.** Истинная τ берётся из глубины МИРА в том же пятне: `τ = Z / (−dZ/dt)`.
     ⚠⚠ И МЕТРЫ ВОЗВРАЩАЮТСЯ ИЗ БЛИЗОСТИ ЯВНО: закон мира ЛИНЕЕН (`nearness = 16·(1 − Z/60)`), а
     не `1/Z`, поэтому «отношение приращения к величине» на близости даёт НЕ ту τ. Первая редакция
     так и мерила, и оба пути честно вышли около нуля — прибор производил дефект (ловушка
     `checklist-measure-what-the-organ-lives-in`).
     Если у пятна нет двух подряд кадров с конечной Z — оно не судится вовсе. И на СТОЯЩЕМ
     (|dZ/dt| ниже шума) истинная τ бесконечна: такие идут в корзину «не приближается», а не
     выбрасываются — иначе прибор судил бы только приближающихся и оба пути были бы правы.
  ① **СОГЛАСИЕ С ИСТИНОЙ.** Ранговая корреляция каждого пути с истинной `1/τ` (обратная берётся
     потому, что τ у стоящего уходит в бесконечность, а `1/τ` там просто ноль).
  ② **РЕШЕНИЕ.** Доля верных вердиктов «приближается ли» (истина: `τ_true < 2 с`) у каждого пути.
     ⚠ Судить ПАРОЙ (пропуск ⊕ ложная тревога), а не одной долей: на редком классе доля обманет.
  ③ **ЧТО ДАЁТ ЗАПАС.** У примитива есть притязание, у радиуса нет. Мерится, отсекает ли запас
     над тождеством именно ошибочные вердикты — если да, у считывания появилась своя честность.

⇒ **ПЕРЕНОС БЕРЁТСЯ, ЕСЛИ примитив не хуже по ① и ②.** Хуже — перенос не берётся, и это тоже
ответ: значит радиус несёт что-то, чего согласие не видит, и это надо назвать прежде переноса.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/looming_readout_probe.py
     LR_FRAMES — кадров на сид (700) · LR_SEEDS — сиды (0,1,2) · LR_TRAFFIC — плотность (0.4)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("LR_FRAMES", 700))
SEEDS = [int(s) for s in os.environ.get("LR_SEEDS", "0,1,2").split(",")]
TRAFFIC = float(os.environ.get("LR_TRAFFIC", 0.4))
TAU_BAR = 2.0                 # горизонт поля, тот же, что у гейта движителя

from utils.determinism import pin  # noqa: E402

pin()


def rank_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    if ra.std() < 1e-9 or rb.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def patch_scale(cur, prev, ry, rx, rad):
    """Считывание ③ — У ПРИМИТИВА, той же функцией, что зовёт продакшен (`delay_compare.looming_at`).
    Своя копия здесь была бы вторым представлением и разошлась бы с тиком на первой же правке."""
    from process.delay_compare import looming_at
    return looming_at(cur, prev, ry, rx, rad)


def run_one(seed, rows):
    import inspect

    from api.runtime import Runtime
    from process.affordance_field import ground_domain
    from process.carla_host import VIEW_M, _DEPTH_SCALE as DEPTH_SCALE
    from process.metadrive_world import MetaDriveWorld
    from process.video import PHASE_NOISE_PX, _block_max, _on_grid

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=True, seed=seed, traffic=TRAFFIC)
    steer = throttle = 0.0
    prev_truth = {}                     # id пятна → (Z истины, номер тика)
    tick = 0
    try:
        for i in range(FRAMES):
            world.step(0.06, steer=steer, throttle=throttle)
            frame = world.render()
            depth_true = np.asarray(world.depth, dtype=float).copy()   # ⚠ ДО правого глаза
            crashed, cspeed, kinds = world.take_hits()
            thin = (i % 3 != 0)
            kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                      depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                      crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                      g_lon=float(getattr(world, "g_lon", 0.0)),
                      offroad=bool(getattr(world, "offroad", False)),
                      skip_recall=True, dt=0.06, thin=thin)
            if not thin:
                kw["frame_right"] = world.render_right()
            tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
            m = tr.get("motor") or {}
            steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
            if thin:
                continue
            tick += 1
            vs = getattr(rt, "_video_stream", None)
            f_sub = getattr(vs, "_last_field", None)
            dm, dc = getattr(vs, "_depth_map", None), getattr(vs, "_depth_conf", None)
            frames = list(getattr(vs, "_frames", []) or [])
            if f_sub is None or f_sub.state is None or dm is None or len(frames) < 2:
                continue
            fs = (int(f_sub.y0) + int(f_sub.state.shape[0]), int(f_sub.state.shape[1]))
            depth_f, conf_f = _on_grid(dm, dc, fs)
            tru_f = _block_max(depth_true, fs)
            cur, prv = np.asarray(frames[-1], float), np.asarray(frames[-2], float)
            if cur.shape[:2] != fs or prv.shape[:2] != fs:
                continue
            # ── ТЕ ЖЕ ПЯТНА, ЧТО У ПРОДАКШЕНА: тот же гейт массы ⊕ то же притязание канала
            y0, _lower, excess, gate, _med = ground_domain(depth_f)
            msk = excess > gate
            if conf_f is not None and np.shape(conf_f) == depth_f.shape:
                msk = msk & (np.asarray(conf_f, float)[y0:] * excess >= PHASE_NOISE_PX)
            if not msk.any():
                continue
            from scipy.ndimage import label as _label
            lbl, _n = _label(msk)
            sizes = np.bincount(lbl.ravel()); sizes[0] = 0
            dt_s = float(getattr(f_sub, "_dt_s", 0.18))
            cur_blobs = []
            for k in np.argsort(sizes)[::-1][:3]:
                if sizes[k] < 8:
                    break
                ys, xs = np.where(lbl == k)
                ry, rx = float(ys.mean()) + y0, float(xs.mean())
                rad = float(np.sqrt(sizes[k] / np.pi))
                # ⓪ ИСТИННАЯ дальность пятна — медиана истины по его же клеткам (устойчива к краю)
                znear = float(np.median(tru_f[ys + y0, xs]))
                if not np.isfinite(znear) or znear <= 1e-6:
                    continue
                # ⊙ СОПОСТАВЛЕНИЕ — БЛИЖАЙШИМ ПЯТНОМ, как у продакшена (в пределах 25 px), а не
                # ячейкой сетки: пятно ездит по кадру, и сеточный ключ терял 15 пар из 16.
                got = patch_scale(cur, prv, ry, rx, rad)
                prev_rec, best_d2 = None, 25.0 ** 2
                for (py, px, prad, pz, pt) in prev_truth.get("blobs", []):
                    d2 = (py - ry) ** 2 + (px - rx) ** 2
                    if pt == tick - 1 and d2 < best_d2:
                        prev_rec, best_d2 = (pz, pt, prad), d2
                cur_blobs.append((ry, rx, rad, znear, tick))
                if prev_rec is None or got is None:
                    continue
                z_prev, _t, rad_prev = prev_rec
                # ⊗⊗⊗⊗ ЗДЕСЬ ПРИБОР СНАЧАЛА МЕРИЛ НЕ ТУ ВЕЛИЧИНУ, и оба пути вышли нулевыми.
                # Я взял `1/τ = (dn/dt)/n`, что верно ТОЛЬКО при `n ∝ 1/Z`. А закон мира ЛИНЕЕН:
                # `nearness = 16·(1 − Z/60)` (`carla_host.nearness`) ⇒ метры возвращаются обратно, и
                # только потом считается `1/τ = (−dZ/dt)/Z`. Признак был обманчиво «здоровым»:
                # согласие обоих путей с истиной около нуля читалось как «оба ничего не мерят».
                z_m = VIEW_M * (1.0 - min(znear, DEPTH_SCALE) / DEPTH_SCALE)
                zp_m = VIEW_M * (1.0 - min(z_prev, DEPTH_SCALE) / DEPTH_SCALE)
                if z_m <= 0.2:                       # в бампере деление на дальность бессмысленно
                    continue
                inv_tau_true = (zp_m - z_m) / max(dt_s, 1e-6) / z_m
                s, agr, margin = got
                inv_tau_prim = (float(s) - 1.0) / max(dt_s, 1e-6)
                inv_tau_rad = (rad - rad_prev) / max(dt_s, 1e-6) / max(rad, 1e-9)
                rows.append((inv_tau_true, inv_tau_prim, inv_tau_rad,
                             float(agr), float(margin) if np.isfinite(margin) else 0.0, znear))
            prev_truth["blobs"] = cur_blobs
    finally:
        world.close()
    return tick


def main():
    print(f"кадров {FRAMES} · сиды {SEEDS} · трафик {TRAFFIC} · порог приближения τ < {TAU_BAR} с\n")
    rows = []
    for s in SEEDS:
        t = run_one(s, rows)
        print(f"  сид {s}: толстых тиков {t} · пар пятен {len(rows)}")
    if len(rows) < 30:
        print("\n  ⊗ пар не набралось — судить нечем.")
        return 1
    R = np.array(rows, float)
    tru, prim, radp, agr, mar = R[:, 0], R[:, 1], R[:, 2], R[:, 3], R[:, 4]

    print(f"\n⓪ ВЫБОРКА: пар {len(R)} · приближающихся по истине (τ < {TAU_BAR} с) "
          f"{int((tru > 1.0 / TAU_BAR).sum())} · стоящих/уходящих {int((tru <= 1.0 / TAU_BAR).sum())}")
    print(f"   истинная 1/τ: медиана {np.median(tru):+.3f} · размах "
          f"{np.percentile(tru, 5):+.3f}…{np.percentile(tru, 95):+.3f} 1/с")

    print("\n① СОГЛАСИЕ С ИСТИНОЙ (ранговая корреляция 1/τ)")
    print(f"   радиус пятна          {rank_corr(radp, tru):+.3f}")
    print(f"   МАСШТАБ по согласию   {rank_corr(prim, tru):+.3f}")

    print(f"\n② РЕШЕНИЕ «приближается» (истина: 1/τ > {1.0 / TAU_BAR:.2f})")
    yt = tru > 1.0 / TAU_BAR
    print(f"   {'путь':<24}{'пропусков':>11}{'ложных':>9}{'верных':>9}")
    for lbl, v in (("радиус пятна", radp), ("МАСШТАБ по согласию", prim)):
        yp = v > 1.0 / TAU_BAR
        miss = int((yt & ~yp).sum()); fa = int((~yt & yp).sum())
        print(f"   {lbl:<24}{miss:>11}{fa:>9}{int((yt == yp).sum()):>9}"
              f"   ({(yt == yp).mean():.1%})")

    print("\n③ ЧЕМ СЧИТЫВАНИЕ РУЧАЕТСЯ ЗА СЕБЯ — две уверенности против одного «нечем»")
    yp = prim > 1.0 / TAU_BAR
    wrong = (yp != yt)
    for lbl, v in (("ЗАПАС над тождеством", mar), ("СОГЛАСИЕ `agree`", agr)):
        hi = v > np.median(v)
        print(f"   {lbl:<22} у верных {np.median(v[~wrong]):+.4f} · у ошибочных "
              f"{np.median(v[wrong]):+.4f}"
              + (f"   ·  верных на БОЛЬШЕЙ половине {(yp == yt)[hi].mean():.1%} против "
                 f"{(yp == yt)[~hi].mean():.1%}" if hi.sum() > 8 else ""))
    print("   ⊙ читать так: величина, у которой верные ВЫШЕ ошибочных, и есть притязание;"
          "\n     обратный знак значит, что она мерит СИЛУ сигнала, а не его надёжность.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
