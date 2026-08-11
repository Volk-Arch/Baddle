"""ДОХОДИТ ЛИ ОРГАН ДО АКТА — какие величины субстрат считает, но НЕ действует ими.

⊗⊗⊗⊗ ПОВОД (хэндофф 08-09, счётом): «до акта доходит ОДНА НОГА ИЗ ЧЕТЫРЁХ» — мотор читает два
числа, оба от поля; вигор не читает НИКТО; зрение «что дальше» доходит до точности канала, тело —
до чувства и взгляда. И там же назван вопрос, которого не задаёт НИ ОДИН прибор проекта:
**«ЧЕЙ ПОТРЕБИТЕЛЬ УМЕР»**. `wiring_probe` смотрит «есть ли читатель», `cohesion_probe` — «кто чей
`self` читает», `dead_name_probe` — «кого не зовут». Ни один не спрашивает, ДОХОДИТ ЛИ величина до
того, чем субстрат действует на мир.

## ⊙⊙⊙⊙ ВЕЛИЧИНА (названа ДО замера)

Потребитель — решение «какого сцепления не хватает». Он живёт НЕ числом читателей, а **длиной пути
до ВЫХОДА**: орган, от которого нет пути к акту, не участвует в поведении, сколько бы раз его ни
прочли. ⇒ мера = достижимость выхода по графу «величина влияет на величину».

  · УЗЕЛ    — имя атрибута (`.attr` где угодно): величина, у которой есть имя;
  · РЕБРО   — X → Y, если СУЩЕСТВУЕТ функция, которая читает X и пишет Y;
  · ВЫХОД   — функция, которая ДЕЙСТВУЕТ: пишет команду мотора, зовёт `_record_action(command=)`,
              говорит, двигает взгляд или рисует. Всё, что она читает, — достигает акта.

⚠ ФУНКЦИЯ БЕРЁТСЯ ЧЁРНЫМ ЯЩИКОМ: считается, что всё читаемое влияет на всё записываемое. Это даёт
ЛИШНИЕ рёбра, то есть мера ЗАВЫШАЕТ связность ⇒ **«не достигает» есть надёжный вывод, а
«достигает» — нет**. Прибор честен ровно в ту сторону, ради которой построен.

## ПРЕ-РЕГИСТРАЦИЯ (бар проговорён)

Известно из 08-09: `pedal` и `v_open` ДОХОДЯТ (обе ноги поля), вигор (`_pace_floor`) — НЕТ.
⇒ канарейки: `pedal` обязан оказаться в достигающих, `_pace_floor` — вне их. Прибор, у которого
наоборот, сломан, и списку ниже верить нельзя.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reach_act_probe.py
     RA_FULL=1 — печатать все имена
"""
from __future__ import annotations

import ast
import os
import sys
from collections import defaultdict, deque

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FULL = os.environ.get("RA_FULL", "") == "1"
SKIP = {"__pycache__", "worktrees", ".venv", ".venv-carla10", ".git", "media", "data",
        "metadrive-src", "node_modules", ".claude", "Carla2"}
ORGANISM = ("api", "core", "process", "memory", "utils", "sensors", "adapters", "radio")

#: ЧЕМ СУБСТРАТ ДЕЙСТВУЕТ НА МИР. Список объявлен явно — это не «важные имена», а ВЫХОДЫ:
#: за ними мира больше нет, дальше только среда.
ACT_WRITES = {"_motor_steer", "_motor_throttle"}
ACT_CALLS = {"_record_action", "say", "speak", "_say_text", "draw", "write",
             "push_command", "apply_control"}
#: ⊙ Взгляд — тоже акт (саккада есть действие), но ОТДЕЛЬНЫЙ: орган, доходящий только до взгляда,
#: участвует в восприятии, а не в поведении. Печатается отдельной строкой, а не смешивается.
GAZE_WRITES = {"_look_target", "_gaze", "_fixation"}


def walk_files():
    for root in ORGANISM:
        base = os.path.join(_ROOT, root)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, names in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP]
            for n in names:
                if n.endswith(".py"):
                    yield os.path.join(dirpath, n)


def scan():
    """(рёбра X→Y) ⊕ (имена, читаемые действующими функциями) ⊕ (все публикуемые имена)."""
    edges: dict[str, set[str]] = defaultdict(set)
    reach_seed: set[str] = set()
    gaze_seed: set[str] = set()
    written: dict[str, str] = {}
    read_any: set[str] = set()
    for p in walk_files():
        rel = os.path.relpath(p, _ROOT).replace(os.sep, "/")
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            reads: set[str] = set()
            writes: set[str] = set()
            calls: set[str] = set()
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Attribute):
                    (writes if isinstance(sub.ctx, ast.Store) else reads).add(sub.attr)
                elif isinstance(sub, ast.Call):
                    f = sub.func
                    calls.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
            read_any |= reads
            for w in writes:
                written.setdefault(w, f"{rel}:{fn.lineno}")
            #: функция как ЧЁРНЫЙ ЯЩИК — читаемое влияет на записываемое
            for r in reads:
                edges[r] |= writes
            if (writes & ACT_WRITES) or (calls & ACT_CALLS):
                reach_seed |= reads | writes
            if writes & GAZE_WRITES:
                gaze_seed |= reads | writes
    return edges, reach_seed, gaze_seed, written, read_any


def closure(edges: dict[str, set[str]], seed: set[str]) -> set[str]:
    """Всё, что влияет на seed — обход НАЗАД по рёбрам."""
    back: dict[str, set[str]] = defaultdict(set)
    for x, ys in edges.items():
        for y in ys:
            back[y].add(x)
    seen, q = set(seed), deque(seed)
    while q:
        cur = q.popleft()
        for prev in back.get(cur, ()):
            if prev not in seen:
                seen.add(prev)
                q.append(prev)
    return seen


def main() -> int:
    edges, act_seed, gaze_seed, written, read_any = scan()
    if len(written) < 200:
        print(f"⚠ ПРИБОР ПУСТ: публикуемых имён {len(written)} — отказ разбора")
        return 1

    reaches_act = closure(edges, act_seed)
    reaches_gaze = closure(edges, gaze_seed)

    #: ⊙ КАНАРЕЙКИ — известное из 08-09
    ok_pedal = "pedal" in reaches_act
    ok_vigor = "_pace_floor" not in reaches_act
    print(f"имён публикуется {len(written)} · рёбер влияния {sum(len(v) for v in edges.values())}")
    print(f"канарейки: pedal ДОХОДИТ = {ok_pedal} · вигор НЕ доходит = {ok_vigor}")
    if not ok_pedal:
        print("⚠ МЕРА СЛОМАНА: нога, которая заведомо доходит, не найдена — списку верить нельзя")
        return 1

    #: судим ТОЛЬКО собственные величины субстрата (`_`-имена): у чужих библиотек свои акты
    own = {n for n in written if n.startswith("_") and not n.startswith("__")}
    cut = sorted(n for n in own if n not in reaches_act)
    gaze_only = sorted(n for n in cut if n in reaches_gaze)
    nowhere = sorted(n for n in cut if n not in reaches_gaze)

    print(f"\n⊗ НЕ ДОХОДЯТ ДО АКТА — {len(cut)} из {len(own)} собственных величин")
    print(f"   из них доходят ХОТЯ БЫ ДО ВЗГЛЯДА: {len(gaze_only)} · не доходят никуда: {len(nowhere)}")

    def show(tag, names):
        print(f"\n{tag}")
        for n in (names if FULL else names[:22]):
            print(f"    {n:<34} ← {written[n]}")
        if len(names) > 22 and not FULL:
            print(f"    … ещё {len(names) - 22} (RA_FULL=1)")

    show("⊙ ДОХОДЯТ ДО ВЗГЛЯДА, НО НЕ ДО КОМАНДЫ (участвуют в восприятии, не в поведении)", gaze_only)
    show("⊗⊗ НЕ ДОХОДЯТ НИКУДА — считаются и никуда не действуют", nowhere)
    print("\n⊙ Мера ЗАВЫШАЕТ связность (функция — чёрный ящик) ⇒ «не доходит» надёжно, «доходит» нет.")
    print("⊙ Вопрос по каждому имени: ЧЕЙ ПОТРЕБИТЕЛЬ УМЕР — или его не было никогда?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
