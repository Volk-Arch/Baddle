"""range_sweep_w1bis — ПРИ КАКОМ ПРОЕЗДЕ И КАКОМ РАЗРЕШЕНИИ ТОЖДЕСТВО ПЕРЕСТАЁТ ВЫИГРЫВАТЬ.

⊗⊗⊗⊗ ПОВОД. `range_world_gate` показал, что пятое семейство на мире схлопывается в тождество:
**у верхних 5% согласия 99.9% ответов сидят на упоре `Z_MAX`**. Гипотеза объяснения — не форма
уверенности (запас над вторым пиком померен и НЕ ЛУЧШЕ), а СИГНАЛ: смещение `r·(s−1)` слишком мало,
чтобы отличить кандидатов. У него два рычага, и оба физичны:

    ПРОЕЗД `T`   — база растёт ВРЕМЕНЕМ, в этом весь смысл семейства (стерео так не умеет);
    РАЗРЕШЕНИЕ   — то же смещение в БОЛЬШЕМ числе пикселей.

## ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ САМОПРОВЕРКА. Печатается фактический проезд пары и число пар. Проезд не набрался ⇒ строку не читать.
  ① ЕСЛИ ГИПОТЕЗА ВЕРНА — доля на упоре `Z_MAX` обязана ПАДАТЬ и с проездом, и с разрешением, а ранг
    с истиной РАСТИ. Монотонность важнее уровня: одна точка тут ничего не значит.
  ② ЕСЛИ ГИПОТЕЗА ЛОЖНА — доля на упоре держится под 90% ВЕЗДЕ. Тогда дело не в силе сигнала, и
    семейство надо ЗАКРЫВАТЬ отрицательно, а не разгонять дальше.
  ③ СОПЕРНИК В ТОЙ ЖЕ ТАБЛИЦЕ — ранг ПЛОСКОСТИ ПОЛА на тех же клетках. Он не двигается от этих
    ручек по построению, и потому служит канарейкой прибора: поехал — значит поехал сам замер.
  ④ ЦЕНА печатается рядом: считывание, которое не влезает в толстый тик (~320 мс), не подключается,
    каким бы верным оно ни было.

⚠ Мир один на все ячейки развёртки: кадры снимаются ОДИН раз и раздаются всем комбинациям. Иначе
сравнивались бы разные заезды, а не разные ручки.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/range_sweep_w1bis.py
     RS_FRAMES (200) · RS_SEED (0) · RS_TRAVELS (2,4,8) · RS_RES (144x256,288x512)
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("RS_FRAMES", 200))
SEED = int(os.environ.get("RS_SEED", 0))
TRAVELS = [float(x) for x in os.environ.get("RS_TRAVELS", "2,4,8").split(",")]
RES = [tuple(int(v) for v in r.split("x")) for r in
       os.environ.get("RS_RES", "144x256,288x512").split(",")]
Z_MIN, Z_MAX, NCAND, WIN = 2.5, 60.0, 24, 9

from process.affordance_field import Z_MAX as Z_MAX_H  # noqa: E402
from process.carla_host import _DEPTH_SCALE as SC  # noqa: E402
from scripts.range_world_gate import _small, spearman  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()


def main():
    from process.delay_compare import best_fit, range_from_motion, shift_x
    from process.metadrive_world import MetaDriveWorld

    world = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=0.0)
    lw = world.depth_law()
    law = lw if isinstance(lw, dict) else {"fov_deg": 90.0, "horizon_frac": 0.5, "eye_h": 1.5}
    eye_h = float(law.get("eye_h", 1.5)) or 1.5
    hf, fov = float(law.get("horizon_frac", 0.5)), float(law.get("fov_deg", 90.0))

    shots = []                       # (путь, серый ПОЛНЫЙ, близость ПОЛНАЯ) — один заезд на всех
    try:
        for _ in range(FRAMES):
            world.step(0.06, steer=0.0, throttle=0.35)
            fr = world.render()
            if world.depth is None:
                continue
            shots.append((float(world.s) / eye_h,
                          np.asarray(fr, np.float32).mean(-1) if np.ndim(fr) == 3
                          else np.asarray(fr, np.float32),
                          np.asarray(world.depth, np.float32)))
    finally:
        world.close()

    print("=" * 92)
    print("W1bis — ПРИ КАКОМ ПРОЕЗДЕ И РАЗРЕШЕНИИ ТОЖДЕСТВО ПЕРЕСТАЁТ ВЫИГРЫВАТЬ")
    print(f"кадров снято {len(shots)} · сид {SEED} · трафик 0.0 · кандидатов {NCAND}\n")
    print(f"{'проезд':>8}{'разрешение':>13}{'пар':>6}{'на упоре Z_MAX':>17}{'ранг ДВИЖЕНИЕ':>16}"
          f"{'ранг ПЛОСКОСТЬ':>17}{'мс':>8}")
    for trav in TRAVELS:
        for (gh, gw) in RES:
            f_px = 0.5 * gw / np.tan(np.radians(fov) * 0.5)
            foe = (hf * gh, gw * 0.5)
            dy = (np.arange(gh, dtype=np.float32) - hf * gh)[:, None]
            zpl = np.repeat(np.where(dy > 1e-6, f_px / np.maximum(dy, 1e-6),
                                     np.inf).astype(np.float32), gw, axis=1)
            clip, rk_m, rk_p, ms, pairs = [], [], [], [], 0
            for i, (s_now, g_full, d_full) in enumerate(shots):
                older = [s for s in shots[:i] if s_now - s[0] >= trav]
                if not older:
                    continue
                s_old, go_full, _ = older[-1]
                g = _small(g_full, (gh, gw))
                g_old = _small(go_full, (gh, gw))
                zt = Z_MAX_H * (1.0 - np.clip(_small(d_full, (gh, gw)), 0.0, SC) / SC)
                _sh, _, _ = best_fit(g, g_old, shift_x, range(-40, 41, 2), identity=0)
                g_old = np.roll(g_old, int(_sh or 0), axis=1)
                t0 = time.perf_counter()
                z, a, _m, _pk = range_from_motion(g, g_old, s_now - s_old, foe,
                                                  Z_MIN, Z_MAX, n=NCAND, win=WIN)
                ms.append(1000.0 * (time.perf_counter() - t0))
                fin = (np.isfinite(a) & np.isfinite(z) & np.isfinite(zpl)
                       & (zt > Z_MIN) & (zt < Z_MAX))
                if fin.sum() < 200:
                    continue
                pairs += 1
                top = fin & (a >= np.nanquantile(a[fin], 0.95))
                if top.sum() > 100:
                    clip.append(float(np.mean(z[top] >= Z_MAX * 0.98)))
                cl = fin & (a >= np.nanmedian(a[fin]))
                rk_m.append(spearman(z[cl], zt[cl])); rk_p.append(spearman(zpl[cl], zt[cl]))
            mn = lambda v: float(np.nanmean(v)) if v else float("nan")   # noqa: E731
            print(f"{trav:>8.0f}{f'{gh}x{gw}':>13}{pairs:>6}{100 * mn(clip):>16.1f}%"
                  f"{mn(rk_m):>16.3f}{mn(rk_p):>17.3f}{mn(ms):>8.1f}")
    print("\n  ① гипотеза «мало сигнала» ⇒ упор ПАДАЕТ и с проездом, и с разрешением, ранг РАСТЁТ;")
    print("  ② держится под 90% везде ⇒ дело не в силе сигнала, и семейство закрывается отрицательно;")
    print("  ③ ранг ПЛОСКОСТИ — канарейка: он от этих ручек не зависит и обязан стоять на месте.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
