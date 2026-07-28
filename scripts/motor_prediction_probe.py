"""motor_prediction_probe — предсказывает ли `_motor_expected_rpe` то, что потом случается.

Это пред-замер к правке `conf`. Вес выученного сейчас — константа (`min(0.6, wsum)` при wsum ≈ 6.5),
и заменить её собирались на ТОЧНОСТЬ собственного предсказания: «ведёт то, что позволяет вести».
Но у этого есть ловушка, записанная заранее: **точность может быть высокой по случайности**. Исходы
почти все одинаковые (выжил → +0.05…+0.20), так что предсказание «около +0.12» будет попадать почти
всегда, ничего при этом не зная. Тогда вес, построенный на такой точности, — снова константа, только
дороже.

Различает это одно: предсказание должно РАЗЛИЧАТЬ. Меряю:
  · corr(предсказано, прожито) — есть ли связь вообще;
  · насколько предсказание отличает АВАРИЮ от не-аварии (это и есть его смысл: «отсюда обычно
    кончалось плохо»). Если у аварий и выживаний предсказание одинаковое — оно слепо к своему вопросу;
  · разброс предсказания против разброса исхода — не вырождено ли оно в константу;
  · контроль: та же связь на ПЕРЕМЕШАННЫХ парах (должна исчезнуть; если нет — считаю не то).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/motor_prediction_probe.py [кадров]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
SEED = int(os.environ.get("MP_SEED", 0))
from utils.determinism import pin  # noqa: E402

pin()                                # точный харнесс: см. utils/determinism.py


def main():
    import inspect

    from api.runtime import Runtime
    from process.drive_world import DriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = DriveWorld(w=256, h=144, lights=[], seed=SEED)
    pairs, seen = [], set()
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=world.depth, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        # предсказание, сделанное ДО акта, и запись самого акта — исход ей проставят следующим тиком
        ent = getattr(rt, "_pending_motor_entry", None)
        pred = getattr(rt, "_motor_expected_rpe", None)
        if ent is not None and pred is not None and id(ent) not in seen:
            seen.add(id(ent))
            pairs.append((float(pred), ent))

    got = [(p, float(e.outcome_rpe)) for p, e in pairs if getattr(e, "outcome_rpe", None) is not None]
    if len(got) < 30:
        print(f"пар мало ({len(got)}) — сказать нечего")
        return 1
    pred = np.array([g[0] for g in got]); lived = np.array([g[1] for g in got])
    crash = lived < -0.3                                   # авария по шкале исхода (−0.65 − 0.5·speed)

    def corr(u, v):
        if u.std() < 1e-12 or v.std() < 1e-12:
            return float("nan")
        return float(np.corrcoef(u, v)[0, 1])

    rng = np.random.default_rng(0)
    shuf = corr(pred, rng.permutation(lived))

    print(f"пар предсказание→исход: {len(got)} · аварий среди них {int(crash.sum())} "
          f"({crash.mean():.0%})\n")
    print(f"  corr(предсказано, прожито): {corr(pred, lived):+.3f}   "
          f"[контроль на перемешанных: {shuf:+.3f}]")
    print(f"  предсказание: медиана {np.median(pred):+.3f} · σ {pred.std():.3f} · "
          f"размах {pred.min():+.3f}…{pred.max():+.3f}")
    print(f"  прожито:      медиана {np.median(lived):+.3f} · σ {lived.std():.3f} · "
          f"размах {lived.min():+.3f}…{lived.max():+.3f}")
    if crash.any() and (~crash).any():
        a, b = pred[crash].mean(), pred[~crash].mean()
        sd = np.sqrt(pred[crash].var(ddof=1) / max(1, crash.sum())
                     + pred[~crash].var(ddof=1) / max(1, (~crash).sum()))
        print(f"\n  РАЗЛИЧАЕТ ли беду: предсказание перед АВАРИЕЙ {a:+.3f} против {b:+.3f} перед "
              f"обошлось · разница {a - b:+.3f} ± {2 * sd:.3f} "
              f"{'ЗНАЧИМО' if abs(a - b) > 2 * sd else 'В ШУМЕ — предсказание слепо к своему вопросу'}")

    # ⊙⊙⊙ И ЧТО ЭТОТ PE ДВИГАЕТ. `_err = |предсказано − прожито|` при `_err > 0.05` зовёт
    # `_ground_consequence` — гейт «на что я смотрел, когда мой акт перестал предсказывать мир».
    # Он ДОЛЖЕН срабатывать на сломанном акте. Но если предсказание — почти константа, то ошибка
    # велика там, где всё прошло ХОРОШО, и мала на аварии: гейт перевёрнут.
    err = np.abs(pred - lived)
    print(f"\n  ЧТО ДВИГАЕТ ЭТОТ PE — гейт заземления предмета (_err > 0.05):")
    print(f"    ошибка на АВАРИИ      {err[crash].mean():.3f}   (гейт открыт "
          f"{(err[crash] > 0.05).mean():.0%} раз)")
    print(f"    ошибка когда ОБОШЛОСЬ {err[~crash].mean():.3f}   (гейт открыт "
          f"{(err[~crash] > 0.05).mean():.0%} раз)")
    d = err[~crash].mean() - err[crash].mean()
    sd2 = np.sqrt(err[crash].var(ddof=1) / max(1, crash.sum())
                  + err[~crash].var(ddof=1) / max(1, (~crash).sum()))
    verdict = ("ПЕРЕВЁРНУТ — тише на беде, громче на спокойном" if d > 2 * sd2
               else "в нужную сторону" if d < -2 * sd2 else "не различает")
    print(f"    разница {d:+.3f} ± {2 * sd2:.3f} → {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
