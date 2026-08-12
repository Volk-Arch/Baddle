"""red_light_chain_probe — где рвётся цепь «красный → стена в поле → v_open → педаль».

Школа 07-28 показала регресс на метрике, которая несёт утверждение: газ у КРАСНОГО 0.049 → 0.196 →
0.294 при газе у зелёного ~0.32-0.38. То есть торможение перед красным ушло. Счёт кадров говорит то
же самое с другой стороны: красных кадров 650 → 516 → 380 — стоящая машина дольше находится рядом с
красным, значит падение счёта само по себе есть признак того, что перестали останавливаться.

Цепь тут четырёхзвенная, и рвётся она в одном месте:

    семантика мира → state == 2 (стена)  →  v_open ↓  →  cap = 2·v_open − 1  →  throttle

Проба меряет КАЖДОЕ звено на подъезде к красному против подъезда к зелёному:
  · доля клеток state==2 — красит ли мир и видит ли поле;
  · v_open — сбрасывает ли гонка темп;
  · cap и фактический throttle — доходит ли это до педали, или его перебивает храповик `_pace_floor`.

⚠ Сравнение только на ПОДЪЕЗДЕ (light_dist ≤ near): у стоящего на красном светофор не пересекается
вовсе, и без этого окна красные кадры смешались бы со стоянием.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/red_light_chain_probe.py [кадров]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 2600
SEED = int(os.environ.get("RL_SEED", 1))
# ⊙⊙ ПОДЪЕЗД МЕРЯЕТСЯ ВРЕМЕНЕМ, А НЕ РАССТОЯНИЕМ. Прежде здесь стояло `NEAR = 2.5` — аркадных
# единиц той трассы, и на метрическом мире порог молча стал 2.5 МЕТРА: светофор подъезжается с
# тридцати, окно не открывалось ни разу, проба честно печатала «подъездов мало (0, 0)».
# ⊙ Величина потребителя здесь — «сколько осталось до линии», и она ВРЕМЕННАЯ: окно отделяет
# подъезд от стояния, а стоящий тратит время, не расстояние. Секунды переносимы между мирами,
# метры аркадной трассы — нет; расстояние считает сам мир своим объявленным темпом (`v_design_ms`).
# ⚠ Само число секунд ВЫБРАНО и ничем не выведено — три секунды это «уже поздно не решать».
NEAR_S = float(os.environ.get("RL_NEAR_S", 3.0))
# ⚠ Точный харнесс. Без него ЭТА проба дважды дала 0.252 и 0.040 газа у красного на одном сиде —
# и я успел объявить по ней регресс, которого не было. См. utils/determinism.py.
from utils.determinism import pin  # noqa: E402

pin()


def main():
    import inspect

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=None, seed=SEED)   # None → таймерный светофор
    rows = []
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0),
                  frame_right=(None if i % 3 else world.render_right()))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
        if fld is None or getattr(fld, "state", None) is None:
            continue
        st = np.asarray(fld.state)
        vo = float(getattr(fld, "v_open", 1.0) or 1.0)
        _blk = str(getattr(fld, "block", "none"))
        rows.append((1.0 if str(world.light_color) == "red" else 0.0,
                     float(world.light_dist), float((st == 2).mean()), vo,
                     2.0 * vo - 1.0, throttle, float(world.speed),
                     float(getattr(rt, "_pace_floor", 0.0)),
                     1.0 if _blk == "semantic" else 0.0,
                     1.0 if _blk == "geometry" else 0.0))

    a = np.array(rows, dtype=float)
    red, dist, occ, vo, cap, thr, spd, pf, b_sem, b_geo = (a[:, i] for i in range(10))
    near_m = NEAR_S * world.v_design_ms          # мир переводит время в свою длину сам
    near = dist <= near_m
    R, G = near & (red > 0.5), near & (red < 0.5)
    if R.sum() < 20 or G.sum() < 20:
        print(f"подъездов мало (красных {int(R.sum())}, зелёных {int(G.sum())})")
        return 1

    print(f"кадров {len(a)} · подъезд = последние {NEAR_S:g} с до линии ({near_m:.0f} м на расчётном"
          f" темпе {world.v_design_ms:.1f} м/с): красных {int(R.sum())} · зелёных {int(G.sum())}\n")
    print(f"{'звено цепи':<34}{'у КРАСНОГО':>13}{'у зелёного':>13}{'разница':>11}")
    for name, v in (("state==2 (стена в поле), доля", occ), ("v_open (гонка темпа)", vo),
                    ("cap = 2·v_open − 1", cap), ("_pace_floor (храповик)", pf),
                    ("throttle (что вышло)", thr), ("скорость", spd),
                    # поле САМО говорит, чем закрыт проезд — если стоп-линия перекрыла ряд, а
                    # block не «semantic», значит волна нашла обход (боковой выход) и стена ничего
                    # не решила
                    ("block == «semantic», доля", b_sem), ("block == «geometry», доля", b_geo)):
        print(f"{name:<34}{v[R].mean():>13.3f}{v[G].mean():>13.3f}{v[R].mean() - v[G].mean():>+11.3f}")

    print("\n⊙ Читать так: если стена и v_open проваливаются у красного, а throttle нет — рвётся ниже\n"
          "  (кап перебивается храповиком `_pace_floor`). Если не проваливается сама стена — мир не\n"
          "  красит или поле не видит. Если всё падает и газ падает — регресс не здесь.")

    # ⚠ КОНТРОЛЬ НА ОБУСЛОВЛИВАНИЕ. `v_open` — доля темпа ОТНОСИТЕЛЬНО текущего, а у красного машина
    # уже медленнее: на меньшей скорости «протекает» больше долей, и сравнение красный/зелёный может
    # мерить не светофор, а скорость. Сравниваю ВНУТРИ узких полос скорости — там этот путь закрыт.
    print(f"\n{'полоса скорости':<20}{'кадров R/G':>13}{'v_open R':>10}{'v_open G':>10}"
          f"{'разница':>10}{'throttle R':>12}{'throttle G':>12}")
    edges = np.percentile(spd[near], [0, 25, 50, 75, 100])
    for k in range(4):
        lo, hi = edges[k], edges[k + 1]
        band = near & (spd >= lo) & (spd <= hi)
        rb, gb = band & (red > 0.5), band & (red < 0.5)
        if rb.sum() < 15 or gb.sum() < 15:
            print(f"{f'{lo:.2f}…{hi:.2f}':<20}{f'{int(rb.sum())}/{int(gb.sum())}':>13}"
                  f"{'—':>10}{'—':>10}{'—':>10}{'—':>12}{'—':>12}")
            continue
        print(f"{f'{lo:.2f}…{hi:.2f}':<20}{f'{int(rb.sum())}/{int(gb.sum())}':>13}"
              f"{vo[rb].mean():>10.3f}{vo[gb].mean():>10.3f}"
              f"{vo[rb].mean() - vo[gb].mean():>+10.3f}"
              f"{thr[rb].mean():>12.3f}{thr[gb].mean():>12.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
