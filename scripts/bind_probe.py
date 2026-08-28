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
import ast, inspect, sys, os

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
print(f"\nвызовов, не связывающихся с сигнатурой: {bad}")
print("PASS — каждый вызов связывается со своей сигнатурой" if not bad
      else f"FAIL — {bad}: такой вызов есть КРАШ, и его съест ближайший except")
sys.exit(1 if bad else 0)
