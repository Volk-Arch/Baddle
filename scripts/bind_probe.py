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
from house.runtime import Runtime

# ⊗⊗ И ПРОБЫ ТОЖЕ (08-28, второй раз поймано на себе): прибор связывал вызовы только в файлах
#    ТРАКТА, а `redundancy_probe` звал `feed_video_frame(...)` — параметра,
#    снятого тем же днём, — и прошёл гейт зелёным. Список файлов теперь тракт ⊕ все пробы.
FILES = ["world/sources.py", "house/frame.py", "world/drive_ring.py",
         "api/routes/sensors.py", "process/self_goals.py", "house/runtime.py",
         "house/door.py", "world/carla_host.py"]
bad = 0
FILES += ["scripts/" + _f for _f in sorted(os.listdir(os.path.join(_ROOT, "scripts")))
          if _f.endswith(".py")]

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
    # ⊗⊗ ПРИБОР ВИДЕЛ ТОЛЬКО `from X import Y` (08-28, поймано на себе): `import process.video as _pv`
    #    и `__import__("process.video", fromlist=[...])` он пропускал, и три пробы снесённого органа
    #    прошли его гейт зелёными. ⇒ спрашивай у нового прибора, ЧТО он не видит, и чини, когда ответит.
    _mods = []
    for _n in ast.walk(_tree):
        if isinstance(_n, ast.Import):
            _mods += [(a.name, []) for a in _n.names]
        elif isinstance(_n, ast.ImportFrom) and _n.module and _n.level == 0:
            _mods.append((_n.module, [a.name for a in _n.names]))
        elif (isinstance(_n, ast.Call) and isinstance(_n.func, ast.Name)
              and _n.func.id == "__import__" and _n.args
              and isinstance(_n.args[0], ast.Constant) and isinstance(_n.args[0].value, str)):
            _mods.append((_n.args[0].value, []))
    for _mod_name, _wanted in _mods:
        # ⊗⊗⊗ ТРЕТЬЯ СЛЕПОТА ЭТОГО ПРИБОРА, и снова нашёл её НЕ ОН: в списке не было `scripts`,
        #    то есть ссылки ПРОБА → ПРОБА не проверялись ВОВСЕ. Так `object_as_abstraction_probe`
        #    стоял ✔ в `docs/probes.md`, падая `ModuleNotFoundError` на первом же своём импорте:
        #    он звал `facet_conjunction_probe`, снесённый вместе с гранями старого зрения.
        # ⊙ Проверяем СТАТИЧЕСКИ, по дереву: исполнить пробу ради её импорта значит запустить
        #    двести семьдесят прогонов. Имя ищется в обеих формах — `scripts.X` и голое `X`,
        #    потому что пробы зовут друг друга и так и этак.
        _bare = _mod_name[len("scripts."):] if _mod_name.startswith("scripts.") else _mod_name
        _pp = os.path.join(_SCRIPTS, _bare.replace(".", os.sep) + ".py")
        if _mod_name.startswith("scripts.") or os.path.exists(_pp):
            if not os.path.exists(_pp):
                dead.append((_f, f"{_mod_name}: файла нет")); break
            try:
                _t2 = ast.parse(open(_pp, encoding="utf-8").read())
            except SyntaxError as _e2:
                dead.append((_f, f"{_mod_name}: SyntaxError {str(_e2)[:40]}")); break
            _have = {_d.name for _d in ast.walk(_t2)
                     if isinstance(_d, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
            # ⚠ И ТРЕТЬЯ СЛЕПОТА ЭТОГО ПРИБОРА: имя, объявленное РАСПАКОВКОЙ КОРТЕЖА
            # (`W, H, FOV = 1024, 576, 90.0`), не есть `ast.Name` в `targets` — это `ast.Tuple`, и
            # обходить его надо внутрь. Из-за этого прибор записал ЖИВУЮ пробу (`landing_probe`) в
            # «не может покраснеть», хотя она исполняется и печатает числа. Прибор даёт кандидатов,
            # а не вердикт, — но кандидат, полученный слепотой, есть просто ложь.
            _have |= {_t.id for _d in ast.walk(_t2) if isinstance(_d, ast.Assign)
                      for _tt in _d.targets
                      for _t in (ast.walk(_tt) if isinstance(_tt, (ast.Tuple, ast.List)) else [_tt])
                      if isinstance(_t, ast.Name)}
            _have |= {_d.target.id for _d in ast.walk(_t2)
                      if isinstance(_d, ast.AnnAssign) and isinstance(_d.target, ast.Name)}
            _have |= {_a.asname or _a.name.split(".")[0] for _d in ast.walk(_t2)
                      if isinstance(_d, (ast.Import, ast.ImportFrom)) for _a in _d.names}
            _gone = [_a for _a in _wanted if _a not in _have]
            if _gone:
                dead.append((_f, f"{_mod_name} не имеет {_gone}")); break
            continue
        if _mod_name.split(".")[0] not in ("api", "house", "vision", "hearing", "body", "memory", "chem", "speech", "world"):
            continue
        try:
            _m = importlib.import_module(_mod_name)
        except Exception as _e:
            dead.append((_f, f"{_mod_name}: {type(_e).__name__} {str(_e)[:40]}")); break
        _gone = []
        for _a in _wanted:
            if hasattr(_m, _a):
                continue
            try:
                importlib.import_module(f"{_mod_name}.{_a}")
            except Exception:
                _gone.append(_a)
        if _gone:
            dead.append((_f, f"{_mod_name} не имеет {_gone}")); break
for _f, _why in dead:
    print(f"{_f:38s} ⊗ {_why}")
print(f"проб, которые не импортируются: {len(dead)} из {len(_ALL)}")
print("")
print(f"вызовов, не связывающихся с сигнатурой: {bad}   ·   проб, которые не импортируются: {len(dead)}")
print("PASS — каждый вызов связывается, каждая проба импортируется" if not (bad or dead)
      else f"FAIL — {bad} вызов(ов) есть КРАШ, съедаемый ближайшим except; "
           f"{len(dead)} гейт(ов) не может покраснеть")
sys.exit(1 if (bad or dead) else 0)
