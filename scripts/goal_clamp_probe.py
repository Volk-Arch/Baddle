"""goal_clamp — ЗАЖИМ ЦЕЛИ. Видит ли судья подсудимого (правило ④), и чем цель платит.

⊙⊙⊙⊙ ПОВОД. Перепись 08-10 показала, что из пяти «имён цели» ни одно целью не является: `road` и
`nav` — ВХОДЫ, `goal_phi` — модификатор наклона, `_look_target` — следствие решения, `intent` —
план. Сама цель жила безымянной локальной `gm` внутри `EyeField.build`, и **зажать её было
нельзя**. Оттого три редакции «цели из видимого» переписывали её ВСЛЕПУЮ (51.3% вне дороги ·
|car_x| 0.213 при σ 0.178 · 23.5%), а прибор мерил СТЕНД — `road[:2, :]`, первое правило из пяти.
Цель опубликована (`EyeField.goal`); этот прибор — первый, кто ею пользуется.

## ЧТО ЗАЖИМАЕТСЯ И ЗАЧЕМ

Цель собирается ПЯТЬЮ правилами: дальняя полоса полотна · боковой выход на повороте (две колонки
слева и справа, дальше СВОЕЙ высоты от бампера) · отсечка занятого · два отката, когда полотна не
видно. Здесь она подменяется **грубой формой — «вся верхняя полоса»**, то есть последним откатом.
Это не «сломать», а вернуть орган к состоянию «правил нет»: разница между зажатым и живым и есть
то, что пять правил СТОЯТ.

  · **ПОВЕДЕНИЕ НЕ СДВИНУЛОСЬ** ⇒ судья слеп к цели, и всё, что о цели заключалось по эталону,
    заключалось вслепую — включая три отвергнутые редакции;
  · **СДВИНУЛОСЬ** ⇒ судья видит, зажим годится как инструмент, и цена правил названа числом.

⚠ ЗАЖИМ БЕЗ ПРАВКИ ПРОДАКШЕНА: подменяется имя `solve_field` В ПРОСТРАНСТВЕ ИМЁН `eye_field`
(он импортирует его по имени), поэтому в субстрате не заводится ни ручки, ни env-флага. Орган
считает цель ровно как считал; подменяется то, ЧТО доходит до решателя.

⚠⚠ ЧИТАТЬ ТОЛЬКО ПАРОЙ ПРОГОНОВ ПОДРЯД, на одном сиде: заезд не воспроизводится бит в бит
(`use_deterministic_algorithms` стоит `warn_only`), и разницу меньше ~1 аварии на прогон читать
нельзя. Здесь смотрим на |car_x| и «вне дороги», где разброс сидов известен: σ 0.054.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/goal_clamp_probe.py
     GC_FRAMES (400) · GC_SEEDS (0,1)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("GC_FRAMES", 400))
SEEDS = [int(s) for s in os.environ.get("GC_SEEDS", "0,1").split(",")]

from utils.determinism import pin  # noqa: E402

pin()


def _install_clamp(on: bool):
    """Подменить цель, доходящую до решателя, на грубую форму — «вся верхняя полоса»."""
    import process.eye_field as EF
    if not on:
        if hasattr(EF, "_orig_march_field"):
            EF.march_field = EF._orig_march_field
            del EF._orig_march_field
        return
    if hasattr(EF, "_orig_march_field"):
        return
    EF._orig_march_field = EF.march_field

    def _clamped(cost_v, cost_h, goal_mask, **kw):
        # ⚠ ПОДМЕНЯЕТСЯ ИМЯ, КОТОРОЕ ОРГАН ЗОВЁТ СЕГОДНЯ. 08-15 решатель стал маршем,
        # а здесь оставалось `solve_field` — зажим МОЛЧА НЕ ИСПОЛНЯЛСЯ, а проба печатала
        # числа, как будто зажала. ⇒ переименование органа обязано вести СПИСКОМ ПОДМЕН.
        gm = np.zeros_like(goal_mask)
        gm[:2, :] = True                      # последний откат органа: полотна не видно
        return EF._orig_march_field(cost_v, cost_h, gm, **kw)
    EF.march_field = _clamped


def run_one(seed: int, clamped: bool):
    import inspect
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    _install_clamp(clamped)
    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=True, seed=seed, traffic=0.4)
    steer = throttle = 0.0
    car_x, off, hits, speed, goal_cells = [], 0, 0, [], []
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        if int(kinds or 0) & ~1:
            hits += 1
        _thin = (i % 3 != 0)
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()))
        if not _thin:
            kw["frame_right"] = world.render_right()
        kw.update(depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(world.g_lat), g_lon=float(world.g_lon),
                  offroad=bool(world.offroad), skip_recall=True, dt=0.06, thin=_thin)
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        car_x.append(abs(float(world.car_x)))
        off += int(bool(world.offroad))
        speed.append(float(world.speed))
        fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
        g = getattr(fld, "goal", None) if fld is not None else None
        if g is not None:
            goal_cells.append(int(np.count_nonzero(g)))
    _install_clamp(False)
    return dict(car_x=float(np.mean(car_x)), off=off / max(1, FRAMES), hits=hits,
                speed=float(np.mean(speed)),
                goal=float(np.mean(goal_cells)) if goal_cells else float("nan"))


def main():
    print("goal_clamp — видит ли эталон ЦЕЛЬ (правило ④), и чем платят пять её правил")
    print(f"\n{FRAMES} кадров · сиды {SEEDS} · зажим = «вся верхняя полоса» (последний откат)\n")
    rows = {}
    for seed in SEEDS:
        for tag, cl in (("живая", False), ("ЗАЖАТА", True)):
            rows[(seed, tag)] = run_one(seed, cl)
            r = rows[(seed, tag)]
            print(f"   сид {seed} · цель {tag:>7}   |car_x| {r['car_x']:.3f} · "
                  f"вне дороги {100*r['off']:.1f}% · ударов {r['hits']} · "
                  f"скорость {r['speed']:.3f} · клеток цели {r['goal']:.0f}")

    def agg(tag, key):
        return float(np.mean([rows[(s, tag)][key] for s in SEEDS]))

    print(f"\n   {'':>10} {'|car_x|':>9} {'вне дороги':>12} {'ударов':>8} {'скорость':>10} {'клеток':>8}")
    for tag in ("живая", "ЗАЖАТА"):
        print(f"   {tag:>10} {agg(tag,'car_x'):>9.3f} {100*agg(tag,'off'):>11.1f}% "
              f"{agg(tag,'hits'):>8.1f} {agg(tag,'speed'):>10.3f} {agg(tag,'goal'):>8.0f}")

    d_x = agg("ЗАЖАТА", "car_x") - agg("живая", "car_x")
    d_off = agg("ЗАЖАТА", "off") - agg("живая", "off")
    d_h = agg("ЗАЖАТА", "hits") - agg("живая", "hits")
    # ⊙ Бар не с потолка: σ |car_x| по сидам на эталоне = 0.054 (записано 08-10). Сдвиг МЕНЬШЕ
    #   собственного разброса судьи читать нельзя — это и есть «измерь свой разброс до „слабо“».
    seen = abs(d_x) > 0.054 or abs(d_off) > 0.01 or abs(d_h) >= 1.0
    print(f"\n   Δ|car_x| {d_x:+.3f} (σ судьи 0.054) · Δ вне дороги {100*d_off:+.1f} п.п. · "
          f"Δ ударов {d_h:+.1f}")
    print(f"   {'PASS' if seen else 'FAIL'} — "
          f"{'судья ВИДИТ цель: зажим годится как инструмент, и цена правил названа'
             if seen else 'судья СЛЕП к цели ⇒ всё, что о ней заключалось по эталону, заключалось вслепую'}")
    print("\n   ⚠ Заезд не воспроизводится бит в бит; читать пару прогонов подряд на одном сиде,")
    print("     разницу меньше ~1 аварии на прогон — нельзя.")
    return 0 if seen else 1


if __name__ == "__main__":
    sys.exit(main())
