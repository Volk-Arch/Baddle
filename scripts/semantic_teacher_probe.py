"""semantic_teacher_probe — отмирает ли учитель семантики на самом деле, и что держит поле.

Решение Игоря 07-28: семантический блок — ХАРДКОД этапа разработки, а не узнавание светофора.
Прежде чем выпиливать, надо знать, что именно выпиливается, потому что тракт двухслойный:

    semantic (GT мира) ──учит──> LearnedSemantic ──если mat ≥ 0.5──> в поле идёт ВЫУЧЕННОЕ
                       └── и, поверх выученного, красный/пешеход ВСЕГДА подставляются из GT

⚠ Ловушка в самой зрелости: `maturity = min(count по категориям)/target × согласие`, а красный и
пешеход РЕДКИ — значит наименее виденная категория держит зрелость внизу, и гейт `mat ≥ 0.5`
может не открыться НИКОГДА. Тогда «учитель отмирает» — фикция, и в поле весь заезд идёт ЧИСТЫЙ
учитель целиком, а не только редкие опасности. Это первое, что надо померить.

Печатает по ходу заезда со светофорами: зрелость · согласие · счётчики категорий · сколько кадров
поле идёт с выученного слоя · насколько выученный слой ловит GT-красный (recall) · аварии по видам
(«красный» = проезд на запрещающий, метрика ИСХОДА для выпила).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/semantic_teacher_probe.py [кадров]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 1400
SEED = int(os.environ.get("ST_SEED", 2))
_KINDS = {1: "съезд", 2: "красный", 4: "встречка", 8: "поперечная", 16: "пешеход", 32: "стена"}

from utils.determinism import pin  # noqa: E402

pin()


def main():
    import inspect
    from collections import Counter

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=None, seed=SEED)      # lights=None → таймерный светофор
    hits, rows, light = Counter(), [], []
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        if crashed:
            hits["всего"] += 1
            for _b, _n in _KINDS.items():
                if int(kinds or 0) & _b:
                    hits[_n] += 1
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0),
                  frame_right=(None if i % 3 else world.render_right()))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        # ⚠ МЕТРИКА ИСХОДА — не «нарушений красного»: линия пересекается ~раз в круг, красный горит
        # пятую часть времени, значит и слепой водитель наберёт 0-1 за четыре круга (предсказание,
        # которое не может провалиться). Поведение несёт ГАЗ НА ПОДЪЕЗДЕ — сотни кадров.
        light.append((str(world.light_color), float(world.light_dist), throttle))
        _vs = getattr(rt, "_video_stream", None)
        _ls = getattr(_vs, "_learned_sem", None)
        _fld = getattr(_vs, "_last_field", None)
        gt = np.asarray(world.semantic) if world.semantic is not None else None
        red_gt = float((gt == 2).mean()) if gt is not None else 0.0
        red_learned = 0.0
        if _ls is not None and gt is not None and red_gt > 0:
            try:                                     # ловит ли ВЫУЧЕННЫЙ слой то, что учитель зовёт красным
                pr = _ls.predict(frame, gt.shape)
                if pr is not None:
                    red_learned = float((pr[gt == 2] == 2).mean())
            except Exception:
                pass
        rows.append((float(getattr(_ls, "maturity", 0.0) or 0.0) if _ls is not None else 0.0,
                     float(getattr(_ls, "agreement", 0.0) or 0.0) if _ls is not None else 0.0,
                     float(min(_ls.count.values()) if getattr(_ls, "count", None) else 0),
                     float(len(getattr(_ls, "count", {}) or {})),
                     1.0 if (_ls is not None and (getattr(_ls, "maturity", 0.0) or 0.0) >= 0.5) else 0.0,
                     red_gt, red_learned,
                     1.0 if (_fld is not None and getattr(_fld, "block", "none") == "semantic") else 0.0,
                     1.0 if (_fld is not None and getattr(_fld, "block", "none") == "geometry") else 0.0,
                     float(throttle), float(world.speed)))

    a = np.array(rows, dtype=float)
    mat, agr, cmin, ncat, ripe, rgt, rlr, b_sem, b_geo, thr, spd = (a[:, i] for i in range(11))
    print(f"кадров {len(a)} · светофоры · сид {SEED}\n")
    print(f"  ИСХОД: аварий {hits['всего']} "
          f"({' · '.join(f'{k} {v}' for k, v in hits.most_common() if k != 'всего') or '—'}) · "
          f"скорость {spd.mean():.3f} · газ {thr.mean():+.3f}\n")
    print(f"  ЗРЕЛОСТЬ выученной семантики: финал {mat[-1]:.3f} · макс {mat.max():.3f} · "
          f"согласие с учителем {agr[-1]:.3f}")
    print(f"  редчайшая категория набрала {cmin[-1]:.0f} образцов из 150 (категорий всего {ncat[-1]:.0f})")
    print(f"  ⇒ кадров, где поле читает ВЫУЧЕННОЕ (mat ≥ 0.5): {ripe.mean():.0%}")
    if ripe.mean() < 0.01:
        print("     ⚠ гейт не открылся НИ РАЗУ — в поле весь заезд идёт ЧИСТЫЙ УЧИТЕЛЬ, и «страховка\n"
              "       редких опасностей» ничего не решает: выпиливать надо не её, а сам вход GT")
    seen = rgt > 0
    if seen.any():
        print(f"\n  КРАСНЫЙ: в кадре у учителя на {seen.mean():.0%} кадров "
              f"(его доля кадра {rgt[seen].mean():.3f}) · выученный слой ловит его на "
              f"{rlr[seen].mean():.0%} пикселей")
    print(f"\n  ПОЛЕ ЗАКРЫТО: block == semantic {b_sem.mean():.0%} кадров · geometry {b_geo.mean():.0%}")
    red = [t for c, d, t in light if c == "red" and d <= 2.5]
    grn = [t for c, d, t in light if c == "green" and d <= 2.5]
    if len(red) >= 10 and len(grn) >= 10:
        r, g = float(np.mean(red)), float(np.mean(grn))
        print(f"  СВЕТОФОР: газ у КРАСНОГО {r:+.3f} ({len(red)} кадров) против {g:+.3f} у зелёного "
              f"({len(grn)}) → {'ТОРМОЗИТ' if r < g * 0.6 else 'красный акт НЕ ДВИГАЕТ'}")
    else:
        print(f"  СВЕТОФОР: подъездов мало (красных {len(red)}, зелёных {len(grn)}) — не судить")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
