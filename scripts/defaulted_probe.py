"""defaulted — ГДЕ В ТИКЕ ВОЗВРАЩАЕТСЯ УМОЛЧАНИЕ ВМЕСТО ВЕЛИЧИНЫ. Один прибор на весь класс.

⊙⊙⊙⊙ ПОВОД. 08-05 нашлось, что `EyeField` не публикует `_sf`, а потребитель читает его через
`getattr(fld, "_sf", 1.0) or 1.0` — и получает 1.0 ВСЕГДА. Гейт против самолока стал тождественно
истинным, и **два сида из трёх не ехали вовсе трое суток**, а числа с них цитировались как замеры
поля. Дефект не ловится НИЧЕМ из того, что у нас есть:

  · `swallowed_probe` слеп — ничего не возбуждается;
  · перепись вызовов слепа — орган зовётся;
  · таймер слеп — быстрее не становится.

Тракт исполняется ЦЕЛИКОМ, в полную скорость, **на чужой величине**. Проглоченное `except` хотя бы
МОЛЧИТ; `getattr` с правдоподобным умолчанием ВОЗВРАЩАЕТ ЧИСЛО, и потому неотличим от исправной
работы по любому признаку, кроме одного: **атрибута НЕТ**. Его и ловим.

⇒ Здесь `builtins.getattr` подменяется обёрткой, которая записывает КАЖДЫЙ случай, когда запрошенного
атрибута на объекте не оказалось и вернулось умолчание. Тот же приём, что `sys.settrace` у
`swallowed_probe`: не искать по коду, а видеть факт.

## ПРЕ-РЕГИСТРАЦИЯ — что считать дефектом (объявлено ДО прогона)

**Дефект — умолчание, вернувшееся ЧЕРЕЗ СТЫК**: объект принадлежит одному органу, а читает его
другой. Такое отсутствие есть поломка, притворившаяся значением.
**Не дефект — ленивая инициализация СВОЕГО состояния** (`getattr(self, "_моё", 0.0)`): там отсутствие
и правда значит «ещё не было», и это законный способ не заводить поле в `__init__`.
⚠ Различить их автоматически нельзя, поэтому прибор не судит, а РАЗДЕЛЯЕТ: «своё» (объект есть тот же
`self`, что и вызывающий) против «чужого». Второй столбец читается глазами, и он короткий.
  · ЗДОРОВО: ни одного чужого умолчания на тике.
  · БОЛЬНО: хоть одно ⇒ величина, которой живёт потребитель, ему не приходит.

⚠ Обёртка на `getattr` дорога — миллисекунды здесь читать нельзя, читаются ИМЕНА и МЕСТА.
⚠ Видны только вызовы с ТРЕМЯ аргументами: `getattr(o, "x")` без умолчания и так падает.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/defaulted_probe.py
     DF_TICKS — тиков (умолчание 6)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import builtins  # noqa: E402
from collections import Counter  # noqa: E402

TICKS = int(os.environ.get("DF_TICKS", 6))

from utils.determinism import pin  # noqa: E402

pin()

_HITS: Counter = Counter()
_ARMED = [False]
_REAL = builtins.getattr


def _watch(obj, name, *default):
    if default and _ARMED[0]:
        try:
            _REAL(obj, name)
        except AttributeError:
            f = sys._getframe(1)
            fn = f.f_code.co_filename
            # ⚠ `.venv` лежит ВНУТРИ корня, поэтому одной проверки корня мало: scipy и numpy
            # пользуются тем же приёмом законно и забивают список (672 вызова из шести тиков).
            if _ROOT in fn and ".venv" not in fn and "site-packages" not in fn:
                own = f.f_locals.get("self", None) is obj
                _HITS[(os.path.relpath(fn, _ROOT), f.f_lineno,
                       type(obj).__name__, name, repr(default[0]), own)] += 1
        except Exception:
            pass
    return _REAL(obj, name, *default) if default else _REAL(obj, name)


builtins.getattr = _watch          # ⚠ без этой строки прибор молчит и выглядит здоровым


def main():
    import numpy as np

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    print("=" * 88)
    # ⊙ САМОПРОВЕРКА: без неё ноль ничего не значит. Заведомо отсутствующий атрибут обязан попасть в
    # список; заведомо присутствующий — НЕ обязан. Прибор, не пойманный на подставном случае, не
    # имеет права говорить «чисто».
    class _Probe:
        pass

    _ARMED[0] = True
    _p = _Probe()
    _p.here = 1
    getattr(_p, "missing_on_purpose", 7)
    getattr(_p, "here", 7)
    _ARMED[0] = False
    _self_ok = any(k[3] == "missing_on_purpose" for k in _HITS)
    _self_no = not any(k[3] == "here" for k in _HITS)
    print(f"⊙ самопроверка: отсутствующий пойман {_self_ok} · присутствующий не пойман {_self_no}")
    if not (_self_ok and _self_no):
        print("⚠ ПРИБОР НЕИСПРАВЕН — читать его нельзя")
        return 1
    _HITS.clear()

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(lights=[], seed=0)
    import inspect
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    steer = throttle = 0.0
    for i in range(TICKS):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=world.depth, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(world.g_lat), g_lon=float(world.g_lon),
                  offroad=bool(world.offroad), skip_recall=True, dt=0.06, thin=(i % 3 != 0))
        _ARMED[0] = True
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        _ARMED[0] = False
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))

    print(f"\nтиков: {TICKS} · умолчаний вернулось: {sum(_HITS.values())} "
          f"· разных мест: {len(_HITS)}\n")
    cross = [(k, v) for k, v in _HITS.items() if not k[5]]
    own = [(k, v) for k, v in _HITS.items() if k[5]]
    print(f"{'раз':>6}  {'ТИП ОБЪЕКТА':<22}{'атрибут':<26}{'умолчание':<12}место")
    print("─" * 88)
    print(f"⊗ ЧУЖИЕ — читаются ЧЕРЕЗ СТЫК ({len(cross)} мест):")
    for (fn, ln, tp, nm, dv, _o), n in sorted(cross, key=lambda kv: -kv[1]):
        print(f"{n:>6}  {tp:<22}{nm:<26}{dv:<12}{fn}:{ln}")
    if not cross:
        print("       — ни одного")
    print(f"\n⊙ СВОИ — ленивое собственное состояние ({len(own)} мест, показаны первые 12):")
    for (fn, ln, tp, nm, dv, _o), n in sorted(own, key=lambda kv: -kv[1])[:12]:
        print(f"{n:>6}  {tp:<22}{nm:<26}{dv:<12}{fn}:{ln}")
    print("\n" + "=" * 88)
    print("⚠ ЧИТАТЬ СТОЛБЕЦ «ЧУЖИЕ»: у каждого спросить, ПУБЛИКУЕТ ли этот тип такой атрибут вообще,")
    print("  и ОБЯЗАН ли. Отсутствие НЕОБЯЗАТЕЛЬНОГО — законный ответ; отсутствие ОБЯЗАТЕЛЬНОГО —")
    print("  поломка, притворившаяся значением.")
    print("\n⊙ РАЗОБРАНО 08-05 И ПРИЗНАНО ЗАКОННЫМ (не пере-подозревать):")
    print("  · `BeliefCore.MIND_HOLD` / `MOMENT_CHARGE` — ставятся рантаймом в мысленном пути и")
    print("    объявлены необязательными в самом коде («zero unless the runtime sets it»): голый")
    print("    орган обязан соперничать ровно как раньше. Отсутствие = «мысль не держится».")
    print("  · `Runtime._vision_saved` / `_fog_prior` / `_tau_act`, читаемые VideoStream — срабатывают")
    print("    ПО ОДНОМУ разу, на первом тике, и дальше атрибут существует. Ленивое рождение.")
    print("    ⊙ У `_tau_act` отсутствие означает «тело себя ещё не нащупало» — упреждения нет, и")
    print("    это честно: ноль тут не подделка величины, а её отсутствие по существу.")
    _ = np
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
