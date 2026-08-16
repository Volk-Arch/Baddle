"""ВИДЕЛО ЛИ ПОЛЕ ТО, ВО ЧТО ВЪЕХАЛО — атрибуция удара, а не его счёт.

⊗⊗⊗⊗ ПОВОД (Игорь 08-07): «а если на дороге с машинами, то промахи будут критичными же». После
снятия даровой глубины эталон даёт **2.0 удара** (6 на сиде 2, все «встречка») против нуля на
подаренной. Вопрос не «сколько», а **ЧЬЯ ЭТО НЕДОСТАЧА** — глубины, поля или тела.

⊗ Первый заход отвечать НЕ СМОГ, и это дефект прибора, а не отсутствие проблемы: харнесс не
передавал телесные каналы (`g_lat`, `g_lon`, `offroad`), политика разошлась с гейтом, и за 700
кадров не случилось НИ ОДНОГО удара. ⇒ здесь харнесс повторяет ездовой гейт ДОСЛОВНО.

## ТРИ ИСХОДА, И У КАЖДОГО СВОЙ ВЛАДЕЛЕЦ (объявлено ДО прогона)

  · **ИСТИНА видит, СУБСТРАТ нет** ⇒ **ПРОПУСК**: удар от слепоты канала. Тогда опасение Игоря
    подтверждено, и чинить надо глубину;
  · **оба НУЛЬ** ⇒ вещь была ВНЕ коридора, когда её ещё можно было увидеть. Удар не от глубины —
    от геометрии сближения (встречный входит в полосу поздно) или от руля;
  · **оба ВИДЯТ, а удар случился** ⇒ поле знало и не подействовало. Недостача у ТЕЛА: восприятие
    честно, а акт не последовал.

## КАК МЕРЯЕТСЯ

Каждый толстый тик строится ВТОРОЕ поле — на `world.depth` (истина мира), тем же `build`, теми же
законом и семантикой. Отличается ровно один вход: глубина. Оба поля спрашиваются об одном —
доля занятого В МОЁМ КОРИДОРЕ (`|X| < BODY_HALF`) на дальности 0…15 высот глаза, то есть там,
где на этом темпе ещё можно среагировать.
⚠ Второе поле НИКУДА не подключено — субстрат его не видит и ехать оно не помогает.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/crash_attribution_probe.py
     CA_FRAMES — кадров на сид (700) · CA_SEEDS — сиды (0,1,2) · CA_TRAFFIC — плотность (0.4)
"""
import collections
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("CA_FRAMES", 700))
SEEDS = [int(s) for s in os.environ.get("CA_SEEDS", "0,1,2").split(",")]
TRAFFIC = float(os.environ.get("CA_TRAFFIC", 0.4))
BACK = 8                     # толстых тиков памяти до удара (~0.5 с)

from utils.determinism import pin  # noqa: E402

pin()


def corridor(f, z_hi=15.0):
    """Доля ЗАНЯТОГО в моём коридоре ближе `z_hi` — та же мерка обоим полям."""
    import process.eye_field as EF
    if f is None or getattr(f, "state", None) is None or f._dy is None:
        return float("nan")
    n = int(f.state.shape[1])
    dy = f._dy[:, 0]
    z = f._fpx / dy
    cc = np.arange(n, dtype=float) - n / 2.0
    X = np.abs(cc[None, :] / dy[:, None])
    sel = (X < fld.body_half) & ((z >= 0) & (z < z_hi))[:, None]
    if int(sel.sum()) < 8:
        return float("nan")
    return float((f.state == 2)[sel].mean())


def run_one(seed):
    import inspect

    import process.eye_field as EF
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=True, seed=seed, traffic=TRAFFIC)
    steer = throttle = 0.0
    ring = collections.deque(maxlen=BACK)
    events = []
    try:
        for i in range(FRAMES):
            world.step(0.06, steer=steer, throttle=throttle)
            frame = world.render()
            # ⚠⚠ ИСТИНУ СНИМАТЬ ДО ПРАВОГО ГЛАЗА (найдено 08-08). `render(eye_shift=…)`
            # перезаписывает `world.depth` глубиной ПРАВОГО глаза, и второе поле строилось на
            # истине ЧУЖОГО глаза — сдвиг 6.4 см, молча и без единого признака в выводе.
            depth_true = np.asarray(world.depth, dtype=float).copy()
            crashed, cspeed, kinds = world.take_hits()
            thin = (i % 3 != 0)
            # ⚠ ДОСЛОВНО тот же контракт, что у `drive_reference_probe` — иначе политика разойдётся
            kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                      depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                      crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                      g_lon=float(getattr(world, "g_lon", 0.0)),
                      offroad=bool(getattr(world, "offroad", False)),
                      skip_recall=True, dt=0.06, thin=thin)
            if not thin:
                kw["frame_right"] = world.render_right()   # база объявлена миром, не здесь
            tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
            m = tr.get("motor") or {}
            steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
            if not thin:
                vs = getattr(rt, "_video_stream", None)
                f_sub = getattr(vs, "_last_field", None)
                if f_sub is not None and getattr(f_sub, "psi", None) is not None:
                    f_tru = EF.EyeField()
                    f_tru.build(depth_true, image=world.frame_hi,
                                speed_frac=max(0.05, float(getattr(vs, "_pace_abs", 0.35))),
                                semantic=world.semantic, law=world.depth_law(), dt_s=0.06)
                    ring.append((corridor(f_sub), corridor(f_tru),
                                 float((f_sub._limits or {}).get("free_ahead", np.nan)),
                                 float(world.speed)))
            if int(kinds or 0) & ~1 and len(ring) >= BACK // 2:
                events.append((int(kinds or 0), list(ring)))
    finally:
        world.close()
    return events


def main():
    print(f"кадров {FRAMES} · сиды {SEEDS} · трафик {TRAFFIC} · глубина ЗАРАБОТАННАЯ\n")
    allev = []
    for s in SEEDS:
        ev = run_one(s)
        print(f"  сид {s}: ударов записано {len(ev)}")
        allev += ev
    if not allev:
        print("\n  ⊗ ударов не случилось — атрибутировать нечего. Поднять трафик (CA_TRAFFIC) "
              "или число кадров.")
        return 1
    print(f"\nвсего ударов {len(allev)}\n")
    print(f"{'тик до удара':>13}{'СУБСТРАТ видел':>17}{'ИСТИНА видела':>16}"
          f"{'d_vis':>9}{'скорость':>10}")
    K = min(BACK, min(len(e[1]) for e in allev))
    sub = np.array([[x[0] for x in e[1][-K:]] for e in allev], float)
    tru = np.array([[x[1] for x in e[1][-K:]] for e in allev], float)
    dvs = np.array([[x[2] for x in e[1][-K:]] for e in allev], float)
    spd = np.array([[x[3] for x in e[1][-K:]] for e in allev], float)
    for k in range(K):
        print(f"{-(K - k):>13}{np.nanmean(sub[:, k]):16.2%}{np.nanmean(tru[:, k]):15.2%}"
              f"{np.nanmean(dvs[:, k]):9.2f}{np.nanmean(spd[:, k]):10.2f}")

    # ── ВЕРДИКТ ПО КАЖДОМУ УДАРУ, по объявленным трём исходам
    miss = both = none = 0
    for k in range(len(allev)):
        s_any = np.nanmax(sub[k]) > 1e-9
        t_any = np.nanmax(tru[k]) > 1e-9
        if t_any and not s_any:
            miss += 1
        elif t_any and s_any:
            both += 1
        else:
            none += 1
    n = len(allev)
    print(f"\n{'исход':<46}{'ударов':>8}")
    print(f"{'ПРОПУСК — истина видела, субстрат нет':<46}{miss:8d}   ⇒ слепота канала")
    print(f"{'ОБА ВИДЕЛИ — и всё равно удар':<46}{both:8d}   ⇒ недостача у ТЕЛА")
    print(f"{'НИ ОДИН не видел в коридоре':<46}{none:8d}   ⇒ вещь вошла в полосу поздно")
    print(f"\n  ⊙ вердикт: {'ПРОПУСК' if miss > n/2 else ('ТЕЛО' if both > n/2 else 'ГЕОМЕТРИЯ СБЛИЖЕНИЯ')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
