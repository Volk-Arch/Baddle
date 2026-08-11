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
     DF_TICKS — тиков (умолчание 6) · **DF_TRACT — drive | chat | night**
⊙⊙ Тракт добавлен 08-10: прежний вывод «чужих 5, все законные» верен ровно для ЕЗДЫ. И тем же
прогоном снимается ВТОРАЯ цепочка честности — счётчик `utils.swallow`: у обеих остаток был один
и тот же (чат · ночь · задачи), и держать под него два прогона значило бы иметь два представления
одного долга. ⚠ Чат и ночь требуют живого рта — без него тракт ампутирован, и прибор это скажет.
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
# ⊙⊙⊙⊙ ТРАКТ — ОТДЕЛЬНАЯ ОСЬ, и это не удобство. Прибор покрывал только ЕЗДУ, и вывод «чужих 5,
# все законные» верен РОВНО для неё: чат, ночь и задачи ходят другими путями и не проверялись ни
# этим прибором, ни счётчиком глотаний. У ОБЕИХ цепочек честности (`except: pass` и класс E)
# остаток один и тот же — этот прогон, — поэтому тракт выбирается здесь, а второго прибора не
# заводится. ⊗ Я успел построить такой второй (`fallback_probe`) и снёс: литмус прямо запрещает.
# ⊙⊙ САМИ ТРАКТЫ ЖИВУТ В `scripts/_tracts.py` — их спрашивают ДВА прибора (этот и `reach_probe`,
# «была ли строка достигнута»), вопросы у них разные, а харнесс один. Вторая копия тракта была бы
# ровно тем «вторым представлением», которое мы вычищаем в субстрате.
TRACT = os.environ.get("DF_TRACT", "drive")     # drive | chat | night | tasks
# ⊙⊙ ПРОГРЕТЫЙ СНАПШОТ — не удобство, а условие ЧТЕНИЯ ночи. На холодном рантайме REM даёт пять
# умолчаний всего, и «чужих ноль» там значит «консолидировать было нечего», а не «чисто». Это тот
# же класс, что «не мокай часть петли»: тракт исполнился, а содержания в нём не было.
WARM = os.environ.get("DF_WARM", "")            # путь к бандлу; пусто — холодный рантайм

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


def _run_other_tract(rt):
    """ЧАТ и НОЧЬ под тем же прибором. ⚠ Оба требуют живого рта (`lms load qwen/qwen3-8b`): без него
    тракт АМПУТИРОВАН, и «чисто» будет значить «не исполнялось» — та самая ловушка «не мокай часть
    петли». Прибор говорит об этом вслух и отказывается печатать таблицу."""
    alive = bool(rt._llm_active())
    _nodes = len(getattr(rt.graph, "nodes", ()) or ())
    _pm = len(getattr(getattr(rt, "substrate", None), "phase_memory", ()) or ())
    print(f"⊙ тракт: {TRACT} · живой рот: {alive} · узлов графа: {_nodes} · снимков: {_pm}")
    # ⊗⊗ ГЕЙТ НА СОДЕРЖАНИЕ, а не только на рот. Я сам чуть не прочитал «чужих 0» на ночи как
    # покрытие: бандл грузился (снимков 578), а ГРАФА в нём не было — `warm_school` греет тело и
    # гиппокамп, не семантику, — и REM консолидировать было НЕЧЕГО. Пустой тракт даёт ноль по любой
    # величине, и этот ноль неотличим от здоровья ничем, кроме счётчика содержания.
    if TRACT == "night" and _nodes < 10:
        print(f"⚠⚠ ГРАФ ПУСТ ({_nodes} узлов) — REM нечего консолидировать, и «чужих 0» здесь")
        print("   значит «не исполнялось», а не «чисто». Подать бандл С ГРАФОМ: DF_WARM=…")
        return False
    if TRACT == "tasks":
        # ⊙ ЗАДАЧАМ РОТ НЕ НУЖЕН: тракт живёт графом и оценкой ёмкости, а не языком. Гейт на рот
        # здесь был бы ложным препятствием — он стоит только там, где без языка петля ампутирована.
        _ARMED[0] = True
        try:
            from process.tasks import add_task
            tid = add_task(rt.graph, "проверить проводку задач", category="work",
                           complexity=0.4, base_minutes=30)
            rt.task_capacity_check_for_task(tid)
            rt.touch_task(tid)
            rt.suggest_task_power(tid) if hasattr(rt, "suggest_task_power") else None
            rt.complete_task(tid)
        finally:
            _ARMED[0] = False
        return True
    if not alive:
        print("⚠⚠ РТА НЕТ — тракт не исполнится целиком, и результат читать НЕЛЬЗЯ.")
        print("   Поднять: `lms load qwen/qwen3-8b` (пустой сервер отдаёт HTTP 400).")
        return False
    _ARMED[0] = True
    try:
        if TRACT == "chat":
            for q in ("Привет, что ты сейчас чувствуешь?",
                      "А почему именно так?",
                      "Расскажи, что помнишь про дорогу."):
                rt.chat(q, prefer_chat=True, session_id="defaulted")
        elif TRACT == "night":
            from process.rem_cycle import run_rem_cycle
            run_rem_cycle(rt.graph, None, rt.text_encoder, rt.llm_gateway,
                          rt.substrate, rt.loop.state, runtime=rt,
                          skip_emotional=False, skip_nrem=False,
                          health_score=rt._current_pattern_health())
        else:
            print(f"⚠ неизвестный тракт {TRACT!r} — drive | chat | night")
            return False
    finally:
        _ARMED[0] = False
    return True


def _swallow_tail():
    """⊙ ВТОРАЯ ЦЕПОЧКА ЧЕСТНОСТИ СНИМАЕТСЯ ТЕМ ЖЕ ПРОГОНОМ. `except … : swallowed()` и `getattr`
    с умолчанием — два разных класса (один МОЛЧИТ, другой ВРЁТ правдоподобно), но покрытие у них
    одно и то же, и держать для него два прогона значило бы иметь два представления одного долга."""
    print("\n" + "=" * 88)
    print("⊙ ГЛОТАНИЯ НА ЭТОМ ЖЕ ТРАКТЕ (`utils.swallow`) — вторая цепочка честности:")
    try:
        from utils import swallow as _sw
        rep = _sw.report() if hasattr(_sw, "report") else None
    except Exception as e:
        print(f"   ⚠ счётчик недоступен: {e!r}")
        return
    if not rep:
        print("   — ни одно `except … : swallowed()` не сработало")
        return
    items = sorted(rep.items(), key=lambda kv: -kv[1]) if isinstance(rep, dict) else list(rep)
    for k, n in items[:20]:
        print(f"{n:>6}  {k}")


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

    rt = Runtime(data_path=WARM, auto_load=True) if WARM else Runtime(auto_load=False)
    if TRACT != "drive":
        ok = _run_other_tract(rt)
        if not ok:
            return 1
        print(f"\nтракт {TRACT} · умолчаний вернулось: {sum(_HITS.values())} "
              f"· разных мест: {len(_HITS)}\n")
        _print_table()
        _swallow_tail()
        return 0
    world = MetaDriveWorld(lights=[], seed=0)
    import inspect
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    steer = throttle = 0.0
    for i in range(TICKS):
        world.step(0.06, steer=steer, throttle=throttle)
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
    _print_table()
    _swallow_tail()
    return _verdict()


def _print_table():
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


def _verdict():
    """⊙ Гейта здесь нет и быть не может: «чужое» умолчание бывает законным, и решает это ГЛАЗ.
    Прибор возвращает 0 всегда и печатает список — его работа показать, а не судить."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
