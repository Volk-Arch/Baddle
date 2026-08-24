"""selfmotion_one — ЧЕТЫРЕ ОРГАНА ИЛИ ОДНА ВЕЛИЧИНА? Замер до всякой стройки.

⊙⊙⊙⊙ ПОВОД (Игорь 08-01): «волновая физика должна быть непрерывной же… мне всё ещё кажется, что
у нас слишком много преобразований». Перепись (`retina_census_probe`) показала, что СОСТАВ органа
скупой — 17 преобразований, каждое исполняется раз за тик. Значит «лишнее» надо искать не в
повторах, а в СОДЕРЖАНИИ: не меряют ли два разных преобразования одну и ту же физику.

И один такой куст виден глазами. Из одной и той же пары кадров считаются ЧЕТЫРЕ величины, и все
четыре — про то, как движется точка зрения:

    `_egomotion`     фазовая корреляция по полному кадру → (dx, dy)   — СРЕДНЕЕ поля потока
    `_global_scale`  перебор 17 масштабов                → s          — ДИВЕРГЕНЦИЯ поля потока
    `_looming`       радиальный профиль ⊕ кросс-корреляция → сдвиг    — она же, но РАДИАЛЬНО
    `_ground_flow`   поток по нижнему полю                → gf        — модуль потока у пола

В оптическом потоке это ОДНО поле и три его момента. Двух алгоритмов для дивергенции быть не
должно вовсе: `_global_scale` и `_looming` меряют одну физику — приближается мир или отдаляется.

## ПРЕ-РЕГИСТРАЦИЯ (до чисел)

Пишутся все четыре величины и ИСТИНА мира (своя скорость), тик за тиком, на одном заезде.

  · **Субсумция оправдана, если** |corr(зум, надвигание)| ≥ 0.6 — тогда это одна величина в двух
    обличьях, и один из двух алгоритмов должен уйти, а не остаться «для надёжности».
  · **Субсумция ОТВЕРГНУТА, если** |corr| < 0.3: значит они меряют РАЗНОЕ (например, один ловит
    движение всей сцены, другой — приближение ОТДЕЛЬНОГО предмета), и тогда четыре органа
    оправданы, а моё «это одна величина» — красивая догадка, которой не место в коде.
  · Отдельно: КТО из четырёх лучше всех несёт истину (свою скорость). Тот, кто несёт, — кандидат
    в носители; тот, кто не несёт НИЧЕГО, — кандидат на снятие независимо от субсумции.

⚠ Мерить надо ПАРУ величин на ОДНИХ И ТЕХ ЖЕ кадрах, поэтому значения снимаются обёрткой прямо с
продакшен-вызовов, а не пересчитываются пробой: моя проба уже дважды за день оказывалась виновата.
⚠ Корреляция по одному заезду — это связь, а не причина. Она может ОТВЕРГНУТЬ субсумцию (если
связи нет) и не может её доказать; поэтому положительный исход = «строить можно», не «доказано».

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/selfmotion_one_probe.py [кадров]
     SM_W / SM_H — окно (умолчание 256×144)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 400
W = int(os.environ.get("SM_W", 256))
H = int(os.environ.get("SM_H", 144))

from utils.determinism import pin  # noqa: E402

pin()

REC: dict = {"ego_dx": [], "ego_dy": [], "zoom": [], "loom": [], "gflow": []}
_TICK: dict = {}


def wrap(mod, name: str, key, post):
    fn = getattr(mod, name)

    def wrapped(*a, **kw):
        out = fn(*a, **kw)
        try:
            post(out)
        except Exception:
            pass
        return out

    setattr(mod, name, wrapped)


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    print("=" * 86)

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    import process.video as vid

    wrap(vid, "_egomotion", None, lambda o: _TICK.update(ego_dx=float(o[0]), ego_dy=float(o[1])))
    # ⊗⊗ `_global_scale` СНЯТ 08-05 — зум больше не ищется перебором, а читается РАДИАЛЬНОЙ
    # КОМПОНЕНТОЙ локального поля движения (`process/motion_field`). Обёртка по ИМЕНИ на исчезнувшую
    # функцию не упала бы, а тихо ничего не делала — то есть проба питалась бы нулём и молчала.
    # ⇒ зум берётся у самого потока: `_video_stream._last_scale`, куда его кладёт толстый тик.
    wrap(vid, "_looming", None, lambda o: _TICK.update(loom=float(o)))
    wrap(vid, "_ground_flow", None, lambda o: _TICK.update(gflow=float(o)))

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(lights=[], city=True, seed=2)
    steer = throttle = 0.0
    rows = []
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        _TICK.clear()
        tr = rt.feed_video_frame(world.render(), semantic=world.semantic,
                                 nav=float(world.nav_hint()), depth_law=world.depth_law(),
                                 skip_recall=True, dt=0.06, thin=False,
                                 frame_right=world.render_right())
        _zs = getattr(getattr(getattr(rt, "_video_stream", None), "body", None), "zoom", None)
        if _zs is not None:                       # зум — у потока, а не у снятой функции
            _TICK.update(zoom=float(_zs))
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        if len(_TICK) >= 5:                      # тик, где посчитались ВСЕ четыре — только такие
            rows.append((_TICK["ego_dx"], _TICK["ego_dy"], _TICK["zoom"], _TICK["loom"],
                         _TICK["gflow"], float(world.speed), float(getattr(world, "g_lat", 0.0))))

    a = np.array(rows, dtype=float)
    if len(a) < 20:
        print(f"**FAIL** — полных тиков всего {len(a)}, судить нечего")
        return 1
    names = ["ego|dx|", "ego dy", "ЗУМ", "НАДВИГАНИЕ", "поток пола", "скорость", "g_lat"]
    a[:, 0] = np.abs(a[:, 0])
    print(f"тиков с полным набором: {len(a)} из {FRAMES}\n")
    print("   разброс (σ) — величина, которая не шевелится, ничего и не несёт:")
    for j, nm in enumerate(names):
        print(f"      {nm:<12} σ = {a[:, j].std():.4f}   среднее {a[:, j].mean():+.4f}")

    def c(i, j) -> float:
        u, v = a[:, i], a[:, j]
        if u.std() < 1e-9 or v.std() < 1e-9:
            return float("nan")
        return float(np.corrcoef(u, v)[0, 1])

    print("\n   корреляции:")
    print(f"      ⭐ ЗУМ ↔ НАДВИГАНИЕ           {c(2, 3):+.3f}   ← про эту пару и вопрос")
    print(f"         зум ↔ скорость            {c(2, 5):+.3f}")
    print(f"         надвигание ↔ скорость     {c(3, 5):+.3f}")
    print(f"         поток пола ↔ скорость     {c(4, 5):+.3f}")
    print(f"         |ego dx| ↔ |g_lat|        {c(0, 6):+.3f}")
    print(f"         зум ↔ поток пола          {c(2, 4):+.3f}")

    r = c(2, 3)
    print("\n" + "=" * 86)
    if not np.isfinite(r):
        print("⊗ ОДНА ИЗ ВЕЛИЧИН НЕ ШЕВЕЛИТСЯ — это ответ сам по себе: тракт, питающийся константой.")
        return 1
    if abs(r) >= 0.6:
        print(f"⊙ СУБСУМЦИЯ ОПРАВДАНА: зум и надвигание идут вместе ({r:+.3f}) — одна физика,")
        print("  два алгоритма. Один должен уйти, а не остаться «для надёжности».")
    elif abs(r) < 0.3:
        print(f"⊗ СУБСУМЦИЯ ОТВЕРГНУТА: связь {r:+.3f} — они меряют РАЗНОЕ, и четыре органа")
        print("  оправданы. «Это одна величина» было красивой догадкой; в код её не пускать.")
    else:
        print(f"⚠ НЕОПРЕДЕЛЁННО ({r:+.3f}): ни субсумировать, ни оправдать. Нужен разбор ПО РЕЖИМАМ")
        print("  (прямая против поворота), а не общая корреляция по всему заезду.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
