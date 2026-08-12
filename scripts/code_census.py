"""code_census — ЧЕМ ЗАНЯТ КОД: сколько в нём физики, а сколько всего остального.

## ⊙⊙⊙⊙ ВЕЛИЧИНА ПОТРЕБИТЕЛЯ — НАЗВАНА ДО ЗАМЕРА

Потребитель — решение «что резать и где лежит масса». Оно живёт НЕ в числе строк: у этого проекта
комментарий несёт науку и стоит рядом с кодом абзацами, поэтому LoC врёт ПЕРВЫМ. Величина —
**РОД РАБОТЫ, которую строка делает**, и прозу надо отделить прежде всякого деления.

    ПРОЗА       комментарии ⊕ докстринги — память проекта, НЕ шелуха, но и не работа
    ФИЗИКА      счёт над массивами: поле · волна · химия · геометрия. То, ради чего проект есть
    ПРОВОДКА    сборка словарей наружу, роуты, отчёт в UI — перенос уже готового
    ХРАНЕНИЕ    сериализация, save/load, bundle
    ЯЗЫК        промпты, разбор ответа, шлюз LLM
    ОРКЕСТРАЦИЯ диспетчер: почти только вызовы чужого, своего счёта нет

## ⚠ ЧЕМ ЭТОТ ПРИБОР ОПАСЕН И ЧТО ЕГО ДЕРЖИТ

Классификатор по именам есть ВКУС, переодетый в замер: назови «физикой» всё, где встретилось `np.`,
и получишь любой ответ, какой хотел. Держат его ДВЕ вещи:
  ① род определяется СЧЁТОМ ПРИЗНАКОВ в теле функции (арифметика над массивами · строковые ключи
     наружу · вызовы шлюза · доля чужих вызовов), а не словарём имён;
  ② КАНАРЕЙКИ: функции, чей род известен заранее, ОБЯЗАНЫ попасть куда положено. `solve_field` —
     физика, роут — проводка, `save`/`load` — хранение. Прибор, ошибшийся на них, есть мнение,
     и остальным его числам верить нельзя.

⚠ Мера ОГРУБЛЯЕТ: род присваивается ФУНКЦИИ целиком, а функция бывает смешанной. Поэтому число
читается как «столько-то массы занято преимущественно тем-то», а не как точная доля.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/code_census.py
     CC_FULL=1 — печатать самые крупные функции каждого рода
"""
from __future__ import annotations

import ast
import os
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FULL = os.environ.get("CC_FULL", "") == "1"
ORGANISM = ("api", "core", "process", "memory", "utils", "sensors", "adapters", "radio")
SKIP = {"__pycache__", "worktrees", ".venv", ".venv-carla10", ".git", "media", "data",
        "metadrive-src", "node_modules", ".claude", "Carla2"}

#: ⊙ Канарейки: (файл, имя функции, ожидаемый род). Известны НЕ по вкусу — по тому, что этот код
#: делает буквально: эйконал решает уравнение на сетке; роут отдаёт JSON; `save` пишет бандл.
CANARIES = [
    # ⊗ ПЕРВАЯ КАНАРЕЙКА БЫЛА МОЯ НЕВЕРНАЯ, и это тоже урок: я взял `solve_field`, а он —
    # четырнадцатистрочный ДРАЙВЕР (цикл вокруг развёртки), сама же арифметика эйконала лежит в
    # `_sweep`. Прибор честно назвал драйвер «прочим». ⇒ когда канарейка падает, спрашивать надо
    # обе стороны: не ошибся ли прибор И не ошибся ли я в том, чего от него жду.
    ("process/affordance_field.py", "_sweep", "физика"),            # развёртка эйконала
    ("core/cortical_resonator.py", "step", "физика"),              # такт коры
    ("api/routes/sensors.py", "api_book_feed", "проводка"),        # дверь наружу
    ("api/runtime_persistence.py", "save", "хранение"),
]


def _files():
    for top in ORGANISM:
        d = os.path.join(_ROOT, top)
        if not os.path.isdir(d):
            continue
        for root, dirs, names in os.walk(d):
            dirs[:] = [x for x in dirs if x not in SKIP]
            for n in names:
                if n.endswith(".py"):
                    yield os.path.join(root, n)


def _kind(fn: ast.AST) -> str:
    """Род работы функции — по СЧЁТУ признаков в её теле, а не по имени.

    ⊗ ПОРЯДОК ПРОВЕРОК ПОЙМАН КАНАРЕЙКОЙ. Первая редакция ставила «хранение» впереди «проводки», и
    роут `api_book_feed` уехал в хранение — потому что внутри он зовёт `rt.save()`. Но роут,
    который вдобавок сохраняет, остаётся ДВЕРЬЮ: его работа — принять снаружи и отдать наружу.
    ⇒ дверь опознаётся ДЕКОРАТОРОМ, а не счётом признаков: это единственный признак, который
    говорит о РОЛИ функции, а не о том, что она попутно делает.
    """
    for d in getattr(fn, "decorator_list", ()):
        src = ast.dump(d)
        if "route" in src or "get(" in src or "post(" in src:
            return "проводка"
    arith = keys = gateway = store = calls = nodes = 0
    for w in ast.walk(fn):
        nodes += 1
        if isinstance(w, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.AugAssign)):
            arith += 1
        elif isinstance(w, ast.Dict):
            #: строковые ключи наружу — это ОТЧЁТ; числовые/переменные ключи бывают и у счёта
            keys += sum(1 for k in w.keys if isinstance(k, ast.Constant) and isinstance(k.value, str))
        elif isinstance(w, ast.Call):
            f = w.func
            # ⊗⊗ ВЕКТОРНАЯ ФИЗИКА ВЫГЛЯДИТ ВЫЗОВАМИ, И ЭТО ПОЙМАЛА КАНАРЕЙКА. `np.minimum(a, b)` есть
            # СЛОЖЕНИЕ, просто записанное функцией, потому что операнды — массивы; считать его
            # «вызовом чужого» значит объявить оркестрацией весь эйконал (`solve_field`, 34 строки,
            # ушёл в «прочее»). ⇒ вызов numpy/math засчитывается АРИФМЕТИКОЙ.
            if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                    and f.value.id in ("np", "numpy", "math", "_np", "sp", "scipy")):
                arith += 1
                continue
            calls += 1
            nm = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            low = nm.lower()
            if any(s in low for s in ("prompt", "llm", "complete", "chat_", "gateway", "generate")):
                gateway += 1
            if any(s in low for s in ("dumps", "loads", "to_dict", "from_dict", "save", "load",
                                      "write", "read_text", "json")):
                store += 1
            if nm in ("jsonify", "get_json", "make_response", "send_file"):
                keys += 3          # роут отдаёт наружу — сильный признак проводки
        elif isinstance(w, ast.Attribute) and w.attr in ("np", "ndarray"):
            arith += 1
    if nodes < 6:
        return "мелочь"
    if store >= 2 and store * 3 >= arith:
        return "хранение"
    if gateway >= 1:
        return "язык"
    if keys >= 4 and keys * 2 >= arith:
        return "проводка"
    if arith >= 12 and arith >= calls:
        return "физика"
    # ⊙⊙⊙⊙ ОСТАТОК РАЗДЕЛЯЕТСЯ НА ДВА, И ЭТО НЕ ПОДГОНКА, А САМ ОТВЕТ. Первая редакция сваливала
    # сюда 45% массы под именем «прочее» — то есть прибор молчал о половине предмета. Крупнейшие
    # его жители — `host_main` 392 · `see_object` 297 · `feed_frame` 255 · `feed_video_frame` 201 ·
    # `tick` 125, то есть ОРГАНЫ ЦЕЛИКОМ. Ни один род в них не доминирует ПОТОМУ, что в одной
    # функции идут вперемешку счёт, сборка наружу и вызовы чужого.
    #   · СМЕШАННОЕ  — ни один сигнал не берёт половины: орган не разделён, роды сплетены;
    #   · МЕЛКИЙ СЧЁТ — сигнал доминирует, но слаб: короткая функция, которой просто мало работы.
    # ⊗ И «мелкий счёт» одним именем ТОЖЕ был молчанием: 42% массы под ярлыком «слабый сигнал» не
    # говорят, КАКОЙ. Остаток называется своим доминирующим родом с пометкой «слабый» — тогда видно,
    # что это: недомеренная физика, недомеренная проводка или ОРКЕСТРАЦИЯ (ветка которой в первой
    # редакции не срабатывала ни разу, потому что сравнивалась с числом ВСЕХ узлов дерева).
    sig = {"счёт·слабый": arith, "наружу·слабый": keys, "оркестрация": calls}
    tot = sum(sig.values())
    if not tot:
        return "мелочь"
    if max(sig.values()) / tot < 0.5:
        return "смешанное"
    return max(sig, key=sig.get)


def main():
    prose = code = 0
    by_kind: dict[str, int] = defaultdict(int)
    by_dir: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    biggest: dict[str, list] = defaultdict(list)
    got_canary: dict[tuple, str] = {}

    for path in _files():
        rel = os.path.relpath(path, _ROOT).replace("\\", "/")
        top = rel.split("/")[0]
        try:
            src = open(path, encoding="utf-8").read()
            tree = ast.parse(src)
        except Exception:
            continue
        lines = src.splitlines()
        # ── ПРОЗА: строки-комментарии ⊕ строки докстрингов. Считается ПЕРВОЙ, потому что без неё
        #    любое деление кода по родам стоит на числе, которое врёт.
        doc_lines = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                d = ast.get_docstring(n, clean=False)
                if d and n.body and isinstance(n.body[0], ast.Expr):
                    e = n.body[0]
                    doc_lines |= set(range(e.lineno, (e.end_lineno or e.lineno) + 1))
        for i, ln in enumerate(lines, 1):
            s = ln.strip()
            if not s:
                continue
            if i in doc_lines or s.startswith("#"):
                prose += 1
            else:
                code += 1

        for n in ast.walk(tree):
            if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            span = (n.end_lineno or n.lineno) - n.lineno + 1
            body = sum(1 for i in range(n.lineno, (n.end_lineno or n.lineno) + 1)
                       if i not in doc_lines and lines[i - 1].strip()
                       and not lines[i - 1].strip().startswith("#"))
            k = _kind(n)
            by_kind[k] += body
            by_dir[top][k] += body
            biggest[k].append((body, f"{rel}:{n.lineno}", n.name))
            for cf, cn, ck in CANARIES:
                if rel == cf and n.name == cn:
                    got_canary[(cf, cn)] = k

    total = prose + code
    print("=" * 94)
    print(f"МАССА ОРГАНИЗМА — {total} непустых строк в {len(ORGANISM)} каталогах")
    print("=" * 94)
    print(f"  ПРОЗА (комментарии ⊕ докстринги) : {prose:>6}   {prose / total:>5.1%}"
          f"   ← память проекта, не шелуха")
    print(f"  КОД                              : {code:>6}   {code / total:>5.1%}")

    print("\n  ⊗⊗ КАНАРЕЙКИ — род известен заранее; ошибка на них делает прибор МНЕНИЕМ:")
    ok = True
    for cf, cn, ck in CANARIES:
        got = got_canary.get((cf, cn), "НЕ НАЙДЕНА")
        good = got == ck
        ok &= good
        print(f"     {'✔' if good else '✘'} {cn:<18} ждали «{ck}», вышло «{got}»")
    if not ok:
        raise SystemExit("КАНАРЕЙКА УПАЛА — числам ниже верить нельзя")

    tot_fn = sum(by_kind.values())
    print(f"\n  КОД ПО РОДУ РАБОТЫ (тело функций, {tot_fn} строк):")
    for k, v in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        print(f"     {k:<14}{v:>7}   {v / max(tot_fn,1):>5.1%}")

    print("\n  ПО КАТАЛОГАМ (доля ФИЗИКИ в каждом):")
    for d, kinds in sorted(by_dir.items(), key=lambda kv: -sum(kv[1].values())):
        s = sum(kinds.values())
        print(f"     {d:<10}{s:>7} строк · физика {kinds.get('физика',0)/max(s,1):>5.1%}"
              f" · проводка {kinds.get('проводка',0)/max(s,1):>5.1%}"
              f" · оркестрация {kinds.get('оркестрация',0)/max(s,1):>5.1%}")

    if FULL:
        for k in ("проводка", "оркестрация", "прочее", "язык", "хранение", "физика"):
            print(f"\n  КРУПНЕЙШИЕ — {k}:")
            for b, loc, nm in sorted(biggest[k], reverse=True)[:10]:
                print(f"     {b:>5}  {nm:<34} {loc}")
    else:
        print("\n  ⊙ CC_FULL=1 — крупнейшие функции каждого рода (там и видно, что резать)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
