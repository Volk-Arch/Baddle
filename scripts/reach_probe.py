"""reach — БЫЛА ЛИ СТРОКА ДОСТИГНУТА. Мера, которой не хватало, чтобы снести 398 сторожей.

⊗⊗⊗⊗ ПОВОД, и он важнее самого прибора. Цепочка `except: pass` дошла до шага ③ — «снести тех, кто
не сработал НИ РАЗУ, вместе со сторожем, тогда следующая поломка упадёт громко» — и там встала.
Четыре тракта (езда · чат · ночь · задачи) дали НОЛЬ срабатываний, и соблазн снести очевидный. Но
`house/swallow` считает **СРАБАТЫВАНИЯ**, а не **ПОСЕЩЕНИЯ**, и потому им нельзя отличить

    «сторож лишний — тело `try` выполнялось и ни разу не сломалось»
        от
    «строка вообще не выполнялась — мы про этот сторож не знаем НИЧЕГО»

Снос сторожа необратим, а разница между этими двумя — вся суть решения. ⇒ нужна ДРУГАЯ величина:
достижимость. Она и меряется здесь.

## КАК

`sys.monitoring` (PEP 669, есть с 3.12) с событием LINE: каждая строка сообщает о себе ОДИН раз и
тут же отключается (`DISABLE`), поэтому цена почти не растёт с длиной прогона. Ни `coverage.py`, ни
зависимости не нужны.

Сторож находится РАЗБОРОМ (`ast`): всякий вызов `swallowed()` внутри `except`-обработчика даёт свой
`Try`, а у него — **первая строка тела**. Достигнут сторож ⟺ эта строка выполнялась.

## ЧТО ЗНАЧИТ ИТОГ

  · **ДОСТИГНУТ и не сработал** ⇒ кандидат на снос вместе со сторожем: тело шло, ошибки не было;
  · **ДОСТИГНУТ и сработал** ⇒ сузить тип до того, что он законно глотает (`swallow.report()`);
  · **НЕ ДОСТИГНУТ** ⇒ **не трогать**: про него не измерено ничего. Это не «лишний», это «не знаем».

⚠ И честная граница, которую прибор обязан повторять: покрыты ЧЕТЫРЕ тракта. UI-роуты, радио,
книга, рука/рисование и слух не тронуты ни одним, поэтому «достигнут» здесь всегда означает
«достигнут НА ЭТИХ трактах», а «не достигнут» — «на этих не был», а не «мёртв».

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reach_probe.py
     RP_TRACT (drive|chat|night|tasks) · RP_WARM (бандл) · RP_FRAMES (90) · RP_SEED (0)
     RP_OUT — куда дописать достигнутые строки (накопление по трактам; умолчание — scratch-файл)
"""
import ast
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import _tracts  # noqa: E402

TRACT, WARM, FRAMES, SEED = _tracts.env("RP")
OUT = os.environ.get("RP_OUT", os.path.join(_HERE, "_reach.json"))
_ROOTS = ("api", "house", "vision", "hearing", "body", "memory", "chem", "speech", "world")

_SEEN: set = set()
_TOOL = 3                      # свободный id инструмента (0-5); PROFILER_ID занят профилировщиком
#: ⊙⊙ ОПЦИОНАЛЬНАЯ ИЗОЛЯЦИЯ ФАЗЫ. По умолчанию мера считает ВСЁ, включая постройку рантайма и мира —
#: сторож, достигнутый на конструкторе, достигнут по-настоящему, и сужать это молча значит ПОТЕРЯТЬ
#: покрытие. Но у составного тракта (`day` = прожить и консолидировать) подсудимый ОДИН — ночь, а
#: день для неё есть подготовка. `RP_ARMED=1` включает запись только там, где тракт зовёт `arm`.
#: ⚠ Числа двух режимов НЕСРАВНИМЫ между собой: в armed выпадает вся инициализация.
ARMED_ONLY = os.environ.get("RP_ARMED", "") == "1"
_REC = [not ARMED_ONLY]


def _install():
    m = sys.monitoring
    m.use_tool_id(_TOOL, "reach")

    def _line(code, lineno):
        if not _REC[0]:
            # ⚠ Строку тут НЕ гасим: она обязана прийти снова, когда фаза встанет под прибор.
            # Цена этого — в неармированной фазе событие платится КАЖДОЕ исполнение, как settrace.
            # Потому режим и опционален: он для составного тракта, а не для обычного прогона.
            return
        fn = code.co_filename
        if _ROOT in fn and ".venv" not in fn and "site-packages" not in fn:
            _SEEN.add((os.path.relpath(fn, _ROOT).replace("\\", "/"), lineno))
        # ⊙ Строка сообщила о себе — больше она нам не нужна. Без этого LINE-события стоили бы
        #   как settrace; с ним цена платится ОДИН раз на строку, а не на исполнение.
        return m.DISABLE

    m.register_callback(_TOOL, m.events.LINE, _line)
    m.set_events(_TOOL, m.events.LINE)


def _uninstall():
    m = sys.monitoring
    m.set_events(_TOOL, 0)
    m.register_callback(_TOOL, m.events.LINE, None)
    m.free_tool_id(_TOOL)


def guards() -> list:
    """Все сторожа дерева: (файл, строка `try`, ПЕРВАЯ СТРОКА ТЕЛА, строка `swallowed()`)."""
    out = []
    for r in _ROOTS:
        base = os.path.join(_ROOT, r)
        for dirpath, _dn, files in os.walk(base):
            if "__pycache__" in dirpath:
                continue
            for f in files:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(dirpath, f)
                rel = os.path.relpath(p, _ROOT).replace("\\", "/")
                try:
                    tree = ast.parse(open(p, encoding="utf-8", errors="ignore").read())
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Try) or not node.body:
                        continue
                    for h in node.handlers:
                        hit = any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "swallowed"
                                  for n in ast.walk(h))
                        if hit:
                            out.append((rel, node.lineno, node.body[0].lineno, h.lineno))
    return out


def main():
    print("reach — была ли строка ДОСТИГНУТА (мера для шага ③ цепочки `except: pass`)")
    rt = _tracts.make_runtime(WARM)
    ok, why = _tracts.ready(rt, TRACT)
    nodes, pm = _tracts.content(rt)
    print(f"\n⊙ тракт {TRACT} · узлов графа {nodes} · снимков {pm} · кадров {FRAMES}")
    if not ok:
        print(f"⚠⚠ {why}\n   Результат читать НЕЛЬЗЯ: пустой тракт даёт ноль по любой величине.")
        return 1
    _install()
    try:
        _tracts.run(rt, TRACT, frames=FRAMES, seed=SEED,
                    arm=(lambda on: _REC.__setitem__(0, on)) if ARMED_ONLY else None)
    finally:
        _uninstall()

    prev = {}
    if os.path.exists(OUT):
        try:
            prev = json.load(open(OUT, encoding="utf-8"))
        except Exception:
            prev = {}
    acc = {k: set(v) for k, v in prev.items()}
    acc.setdefault(TRACT, set())
    acc[TRACT] = {f"{f}:{ln}" for f, ln in _SEEN}
    json.dump({k: sorted(v) for k, v in acc.items()}, open(OUT, "w", encoding="utf-8"))

    union = set()
    for v in acc.values():
        union |= v
    g = guards()
    reached = [x for x in g if f"{x[0]}:{x[2]}" in union]
    print(f"\n   строк выполнено на ЭТОМ тракте : {len(_SEEN)}")
    print(f"   трактов накоплено в {os.path.basename(OUT)} : {sorted(acc)}")
    print(f"   строк выполнено ВСЕГО (объединение): {len(union)}\n")
    print(f"=== СТОРОЖА: {len(g)} всего ===")
    print(f"   ДОСТИГНУТЫ (тело `try` выполнялось) : {len(reached)}")
    print(f"   НЕ достигнуты                       : {len(g) - len(reached)}")
    print("\n   ⊙ Снос — только у ДОСТИГНУТЫХ и не сработавших. «Не достигнут» есть «не знаем»,")
    print("     а не «лишний»; снос сторожа необратим, и это единственное, что здесь решает.")
    print("   ⚠ Покрыты ЧЕТЫРЕ тракта. UI-роуты · радио · книга · рука · слух не тронуты ни одним,")
    print("     поэтому «достигнут» значит «на этих трактах», а «не достигнут» — «на этих не был».")
    return 0


if __name__ == "__main__":
    sys.exit(main())
