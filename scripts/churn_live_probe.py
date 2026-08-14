"""churn_live_probe — НЕВЯЗКА ДЕРЖИМОЙ КАРТИНЫ В ЖИВОМ ГОРОДЕ, и сколько её ЛОЖНОЙ.

⊗⊗⊗⊗ ПОВОД. `eye_field` объявляет `churn_share` в `_limits` и рядом пишет своё утверждение
дословно: «На статической сцене невязка обязана быть около нуля». **Величину не читает ни один
файл в дереве** — самопроверка, названная в комментарии и ни разу не гонявшаяся, есть запись,
а не гейт. А потребитель у невязки настоящий и жёсткий:

    passable = seen & ~occ & ~churn   ⇒   видимая даль   ⇒   закон Ли   ⇒   ПЕДАЛЬ

⊙⊙⊙⊙ КОНТРОЛЬ ВСТРОЕН В САМ ВОПРОС, и в этом вся соль. «Движение есть НЕВЯЗКА» — конструкция
поля: держимая картина сносится МОИМ движением, и всё, что после этого не совпало, движется
относительно мира ПО ПОСТРОЕНИЮ. Значит:

    traffic = 0.0   мир статичен, кроме меня  ⇒  вся невязка ЛОЖНАЯ (цена допущений варпа)
    traffic = 0.4   есть настоящее движение   ⇒  РАЗНОСТЬ и есть то, ради чего невязка заведена

⇒ судить надо ПАРУ, а не уровень: правка честна, если срезала ЛОЖНУЮ половину и не тронула
разность. Срезала обе — она чинит не то, а просто глушит орган.

## ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ КАНАРЕЙКА ДВИЖЕНИЯ. Стоящая машина даёт нулевую невязку ТРИВИАЛЬНО (сносить нечего). ⇒
    печатается доля кадров, где машина ехала; ниже половины — числа не читать вовсе.
  ① `churn_share` при traffic = 0 есть ЦЕНА ДОПУЩЕНИЙ, целиком. Утверждение органа требует ≈ 0.
  ② РАЗНОСТЬ (0.4 − 0.0) есть настоящий сигнал. Она обязана ПЕРЕЖИТЬ любую правку варпа.
  ③ Рядом печатаются `d_vis` и `blocked_share` — потребитель невязки и её соседи по `_limits`:
    если ложная невязка срезана, видимая даль обязана ВЫРАСТИ, и это тот же ход, что у скорости.

## ПРЕ-РЕГИСТРАЦИЯ W10 (написана ДО прогона) — ПОЧЕМУ НОВОЕ ОСНОВАНИЕ ПОЛЗЁТ

Эталон на новом основании: вне дороги 0.0 · ударов 0.0 · |car_x| 0.153 при скорости **0.460** против
бара 3.635…4.326. Чистота, купленная ползанием, — та же сделка, что весь день, и объяснять её
рассуждением нельзя: сегодня дважды объяснение оказывалось приборным багом.

Различает ТРИ ДОЛИ состояния, и потому печатаются все три, а не один `blocked_share`:

  (а) **ПОЛЕ ЧЕСТНО ВИДИТ** то, мимо чего прежде выдумывало ⇒ «занято» СРАВНИМО или МЕНЬШЕ
    прежнего (выдумки было 84.8%), а даль коротка по настоящей причине. Правка верна, ползание — цена;
  (б) **ОРГАН МЕТИТ ФИГУРОЙ ЛИШНЕЕ** ⇒ «занято» заметно БОЛЬШЕ прежнего. Чинить порог области;
  (в) **ТОРМОЗИТ НЕЗНАНИЕ** ⇒ «занято» мало, а «НЕ ЗНАЮ» велико. Свободный пробег обрывается на
    `~passable`, куда незнание входит наравне с занятостью, — значит ползти можно и вовсе без единой
    фигуры. ⚠ По устройству органа это САМЫЙ вероятный кандидат: `figure` молчит везде, где ход пола
    не поднялся над шумом канала, а в живом городе шум не тот, что на синтетике.

⇒ Плечи: нынешнее дерево против `1066094b` (орган построен, поле ещё на масс-гейте). Сравниваются
ТРИ ДОЛИ и `d_vis`; `v_open` печатается рядом как то, чем это доходит до педали.

⚠ Тракт ПРОДАКШЕННЫЙ: `rt.feed_video_frame` с `depth=None` и правым глазом на толстых тиках —
глубина ЗАРАБОТАННАЯ. Даровая глубина здесь переворачивает вердикты (правило 08-12), а поле без
`z_meas`/`floor` уходит на запасной путь, где обе редакции варпа получают одну и ту же `_z_floor`
и правка становится НЕВИДИМОЙ.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/churn_live_probe.py
     CL_FRAMES — кадров на уровень (240) · CL_SEED — сид (0) · CL_LEVELS — плотности
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("CL_FRAMES", 240))
SEED = int(os.environ.get("CL_SEED", 0))
LEVELS = [float(x) for x in os.environ.get("CL_LEVELS", "0.0,0.4").split(",")]

from utils.determinism import pin  # noqa: E402

pin()


def run(traffic):
    import inspect

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=traffic)
    steer = throttle = 0.0
    churn, dvis, blocked, moved = [], [], [], []
    unk, flr, vop = [], [], []
    # ⊙⊙ ГДЕ ИМЕННО ЛЕЖИТ ФИГУРА — этим и различаются три чтения, и ничего строить не надо:
    #   по БОКАМ ⇒ честная застройка · полосой ВПЕРЕДИ ⇒ перекос профиля · сыпью ⇒ шум.
    side, mid, far, near_, fig_road = [], [], [], [], []
    try:
        for i in range(FRAMES):
            world.step(0.06, steer=steer, throttle=throttle)
            frame = world.render()
            crashed, cspeed, kinds = world.take_hits()
            _thin = (i % 3 != 0)
            kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()))
            if not _thin:
                kw["frame_right"] = world.render_right()
            kw.update(depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                      crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                      g_lon=float(getattr(world, "g_lon", 0.0)),
                      offroad=bool(getattr(world, "offroad", False)),
                      skip_recall=True, dt=0.06, thin=_thin)
            tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
            m = tr.get("motor") or {}
            steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
            moved.append(float(world.speed) > 0.05)
            fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
            lim = getattr(fld, "_limits", None) or {}
            if "churn_share" in lim:
                churn.append(float(lim["churn_share"]))
                dvis.append(float(lim.get("free_ahead", float("nan"))))
                blocked.append(float(lim.get("blocked_share", float("nan"))))
                vop.append(float(getattr(fld, "v_open", float("nan")) or 0.0))
                # ⊙⊙ ТРЕТЬЯ ДОЛЯ — «НЕ ЗНАЮ», и без неё вопрос не решается. Свободный пробег
                # обрывается на `~passable`, а туда входит НЕЗНАНИЕ наравне с занятостью. Значит
                # ползти можно и вовсе без единой фигуры — если орган молчит на половине кадра.
                _st = getattr(fld, "state", None)
                if _st is not None:
                    unk.append(float((_st == 0).mean())); flr.append(float((_st == 1).mean()))
                    _o = _st == 2
                    _nr, _nw = _st.shape
                    _c0, _c1 = _nw // 3, 2 * _nw // 3
                    side.append(float(_o[:, :_c0].mean() + _o[:, _c1:].mean()) / 2.0)
                    mid.append(float(_o[:, _c0:_c1].mean()))
                    far.append(float(_o[:_nr // 2].mean()))
                    near_.append(float(_o[_nr // 2:].mean()))
                    # ⊙ ПОЛОТНО ПОД КОЛЁСАМИ — нижняя треть центральной трети. Там дорога почти
                    # наверняка, и медиана `fig` обязана быть ≈ 0, если профиль пола не перекошен.
                    _fg = getattr(fld, "figure", None)
                    if _fg is not None and np.shape(_fg) == np.shape(_st):
                        _pat = np.asarray(_fg)[int(0.66 * _nr):, _c0:_c1]
                        if np.isfinite(_pat).any():
                            fig_road.append(float(np.nanmedian(_pat)))
    finally:
        world.close()
    mn = lambda v: float(np.nanmean(v)) if v else float("nan")   # noqa: E731
    return (mn(churn), mn(dvis), mn(blocked), (float(np.mean(moved)) if moved else 0.0),
            len(churn), mn(unk), mn(flr), mn(vop),
            mn(side), mn(mid), mn(far), mn(near_), mn(fig_road))


def main():
    print("=" * 92)
    print("НЕВЯЗКА ДЕРЖИМОЙ КАРТИНЫ В ЖИВОМ ГОРОДЕ — СКОЛЬКО ЕЁ ЛОЖНОЙ")
    print(f"кадров {FRAMES} · сид {SEED} · заработанная глубина, продакшенный тракт\n")
    print(f"{'traffic':>9}{'НЕ ЗНАЮ':>10}{'пол':>8}{'ЗАНЯТО':>9}{'видимая даль':>15}"
          f"{'v_open':>9}{'невязка':>10}{'ехала':>8}")
    got = {}
    for t in LEVELS:
        c, dv, bl, mv, n, uk, fl, vo, sd, md, fr, nr_, fgr = run(t)
        got[t] = (c, dv, bl, mv)
        print(f"{t:>9.2f}{100 * uk:>9.1f}%{100 * fl:>7.1f}%{100 * bl:>8.1f}%{dv:>15.2f}"
              f"{vo:>9.3f}{100 * c:>9.2f}%{100 * mv:>7.0f}%")
        print(f"           ГДЕ ФИГУРА: бока {100 * sd:.1f}% · центр {100 * md:.1f}% ·"
              f" даль {100 * fr:.1f}% · близь {100 * nr_:.1f}%"
              f"   ·  `fig` НА ПОЛОТНЕ (обязана ≈0): {fgr:+.3f}")
        if mv < 0.5:
            print("   ⚠⚠ МАШИНА СТОЯЛА больше половины кадров — невязке нечего сносить, "
                  "числа НЕ ЧИТАТЬ")
    if 0.0 in got and 0.4 in got:
        f0, f4 = got[0.0][0], got[0.4][0]
        print(f"\n  ⓪ ЛОЖНАЯ (traffic 0, мир статичен кроме меня): {100 * f0:.3f}% — "
              f"утверждение органа требует ≈ 0")
        print(f"  ① СИГНАЛ (разность 0.4 − 0.0): {100 * (f4 - f0):+.3f}% — то, ради чего невязка есть")
        print("  ⇒ правка честна, если ⓪ упала, а ① выжила. Упали обе — глушит орган, а не чинит.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
