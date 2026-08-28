"""bind_probe — ВЫЗОВ, КОТОРЫЙ НЕ СВЯЖЕТСЯ СО СВОЕЙ СИГНАТУРОЙ, ЕСТЬ КРАШ, А НЕ МЁРТВЫЙ ПРОВОД.

⭐ ПОВОД (08-28). Толстый тик живого прогона (`drive_runner._parvo_loop`) звал `feed_video_frame`
с двумя параметрами, снятыми из сигнатуры (`depth` 08-18, `nav` 08-25 — вторым тем же коммитом,
что переписал эту строку). Связывание не проходило ⇒ `TypeError` на ПЕРВОЙ итерации ⇒ поток
восприятия умирал, `except Exception` уносил его в `self.error`, а руль ехал на устаревшем
held-состоянии. Мерено `inspect.signature(...).bind`, не чтением. Три дня, и ни один гейт не видел:
у `wiring` нет такого вопроса (провод-то на месте), а проглоченный `except` съедал ответ.

⊙ ЧЕГО ЭТОТ ПРИБОР НЕ ВИДИТ, и это сказано вслух: вызовы через `*args`/`**kw` (не судятся),
вызовы не по атрибуту рантайма, и имена вне префиксов `feed_`/`hear_`/`see_`. Он про КЛАСС, а не
про полноту.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/bind_probe.py
"""
import ast, importlib, inspect, sys, os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api.runtime import Runtime

FILES = ["process/drive_runner.py", "process/video.py", "process/drive_host.py",
         "api/routes/sensors.py", "process/self_goals.py", "api/runtime.py",
         "api/runtime_sensors.py", "process/carla_host.py"]
bad = 0
for rel in FILES:
    p = os.path.join(_ROOT, rel)
    if not os.path.exists(p):
        continue
    tree = ast.parse(open(p, encoding="utf-8").read())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        name = node.func.attr
        fn = getattr(Runtime, name, None)
        if fn is None or not callable(fn) or not name.startswith(("feed_", "hear_", "see_")):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue                                   # *args/**kw — не судим
        try:
            sig = inspect.signature(fn)
            sig.bind(*([None] * (len(node.args) + 1)), **{k.arg: None for k in node.keywords})
        except TypeError as e:
            bad += 1
            print(f"{rel}:{node.lineno}  {name}(...)  ⊗ {e}")
# ── ② ПРОБА, КОТОРАЯ НЕ ИМПОРТИРУЕТСЯ, ЕСТЬ ГЕЙТ, КОТОРЫЙ НЕ МОЖЕТ ПОКРАСНЕТЬ ─────────────────
# Тот же класс с другого конца: связь формально есть (имя написано), а исполниться не может. Дом
# ловил это 08-27 («одиннадцать проб не импортировались с 08-25, и гейт среди них не запускался
# ни разу») и прибора не оставил — оттого к 08-28 их снова стало шестнадцать, и среди них судьи
# ДВУХ открытых пунктов роадмапа.
_SCRIPTS = os.path.join(_ROOT, "scripts")
_ALL = [f for f in sorted(os.listdir(_SCRIPTS)) if f.endswith(".py")]
dead = []
for _f in _ALL:
    if _f == os.path.basename(__file__):
        continue
    try:
        _tree = ast.parse(open(os.path.join(_SCRIPTS, _f), encoding="utf-8").read())
    except SyntaxError as _e:
        dead.append((_f, f"SyntaxError: {str(_e)[:50]}")); continue
    for _n in ast.walk(_tree):
        if not (isinstance(_n, ast.ImportFrom) and _n.module and _n.level == 0):
            continue
        if _n.module.split(".")[0] not in ("adapters", "core", "process", "api", "utils", "sensors"):
            continue
        try:
            _m = importlib.import_module(_n.module)
        except Exception as _e:
            dead.append((_f, f"{_n.module}: {type(_e).__name__} {str(_e)[:40]}")); break
        # ⊗⊗ ЛОЖНАЯ ТРЕВОГА, ПОЙМАННАЯ НА СЕБЕ (08-28): `from process import piper_voice` — импорт
        # ПОДМОДУЛЯ, а `hasattr(process, "piper_voice")` до его загрузки ЛОЖЕН. Прибор объявил
        # мёртвыми три живые пробы. ⇒ имя, которого нет атрибутом, пробуется КАК МОДУЛЬ, и только
        # потом считается пропавшим.
        _gone = []
        for _a in _n.names:
            if hasattr(_m, _a.name):
                continue
            try:
                importlib.import_module(f"{_n.module}.{_a.name}")
            except Exception:
                _gone.append(_a.name)
        if _gone:
            dead.append((_f, f"{_n.module} не имеет {_gone}")); break
for _f, _why in dead:
    print(f"{_f:38s} ⊗ {_why}")
print(f"проб, которые не импортируются: {len(dead)} из {len(_ALL)}")
print("")
print(f"вызовов, не связывающихся с сигнатурой: {bad}   ·   проб, которые не импортируются: {len(dead)}")
print("PASS — каждый вызов связывается, каждая проба импортируется" if not (bad or dead)
      else f"FAIL — {bad} вызов(ов) есть КРАШ, съедаемый ближайшим except; "
           f"{len(dead)} гейт(ов) не может покраснеть")
sys.exit(1 if (bad or dead) else 0)
