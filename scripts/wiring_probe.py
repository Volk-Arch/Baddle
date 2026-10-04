"""ПРОВОДКА: что ОБЪЯВЛЕНО и что ПОДКЛЮЧЕНО. Один прибор на весь класс «мёртвого провода».

⊗⊗⊗⊗ ПОВОД (08-06, вечер). За один день на ОДНОМ органе нашлись ТРИ мёртвых провода, и все три —
случайно, по дороге к другой задаче:
  · `EyeField.escape_dir(from_time_s=…)` — параметр в сигнатуре, вызывающий его ПЕРЕДАЁТ,
    тело не читает НИ РАЗУ. Руль полтора месяца мерил снос от места, где машины уже нет;
  · `EyeField.trajectory(max_time_s=…)` — то же самое, и докстринг строкой ниже утверждает
    «`max_time_s` режет его точно». Передаётся из двух мест;
  · `EyeField.road` — выученный слой дороги ПИШЕТСЯ И НЕ ЧИТАЕТСЯ НИКЕМ. Цена поля про дорогу
    не знает вовсе.
⊙⊙ Один орган, один день, три штуки — значит это не невезение, а СТАВКА. Ловить их поштучно
глазами нельзя: ни один не возбуждает исключения, не замедляет тик и не портит счётчик. Каждый
возвращает правдоподобное значение и потому неотличим от исправности НИ ОДНИМ прежним прибором
(`swallowed` слеп — ничего не падает; перепись слепа — орган зовётся; таймер слеп — не медленнее).

⇒ Прибор статический: ищет НЕСОЕДИНЁННОСТЬ в самом тексте, до всякого прогона. Он не судит
качество кода — он отвечает на один вопрос: **объявлено ли то, чего никто не читает.**

## ШЕСТЬ ФОРМ (каждая — реально пойманный случай, не выдуманная категория)

  A. **ПЕРЕДАВАЕМЫЙ МЁРТВЫЙ ПАРАМЕТР** — в сигнатуре есть, вызывающий передаёт ЯВНО, тело не
     читает. Гарантированный дефект: кто-то верит, что управляет, и не управляет. (`from_time_s`)
  B. **мёртвый параметр** — в сигнатуре есть, тело не читает, но и никто не передаёт. Мусор.
  C. **МЁРТВАЯ ПУБЛИКАЦИЯ** — `self.X = …` есть, а `.X` не читает НИКТО во всём дереве. (`road`)
  D. **ПУСТОЙ СОСУД** — тело возвращает только пустое (`[]`, `{}`, `None`, `0.0`) на всех путях.
     ⊗ Заглушка ХУЖЕ отсутствия: отсутствие упало бы.
  E. **`getattr` С ЧИСЛОВЫМ УМОЛЧАНИЕМ** — стык, который вместо поломки отдаёт число. (`_sf`)
  E″. **`.get("имя", число)` НА ВНУТРЕННЕМ СЛОВАРЕ** — то же умолчание в одежде словаря (роадмап 32, 09-13):
      связка, закон источника, след мотора, состояние взгляда читаются прямо — ключ либо объявлен писателем,
      либо его отсутствие есть поломка. Не считаются внешние входы: `os.environ`, тело HTTP-запроса
      (`request.*`, файлы `api/routes/`) — у них писатель снаружи, и умолчание там есть протокол.
  F. **ПРОГЛОЧЕННЫЙ `except`** — `except …: pass` и голый `except:`.

## ЧЕСТНЫЕ ГРАНИЦЫ ПРИБОРА (объявлены ДО прогона)

  · чтения атрибутов собираются ПО ИМЕНИ по всему дереву: `.road` где угодно засчитывает
    `self.road` живым. ⇒ прибор даёт ЛОЖНЫЕ ОТРИЦАНИЯ и НЕ даёт ложных срабатываний в C.
    Найденное им — нижняя граница, а не оценка;
  · динамика невидима: `getattr(o, name)`, `setattr`, `**kwargs`, `eval`. Помечается отдельно;
  · A требует, чтобы имя функции было уникально в дереве — иначе вызов может метить в тёзку.
    Неуникальные имена в A НЕ попадают (перечисляются отдельной строкой как непросматриваемые).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/wiring_probe.py
     WP_ROOTS — корни через запятую (api,core,process,memory,utils,sensors,adapters,radio)
     WP_FULL=1 — печатать все находки, а не первые 12 в классе
"""
import ast
import os
import re
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ROOTS = os.environ.get("WP_ROOTS", "api,core,process,memory,utils,sensors,adapters,radio").split(",")
FULL = os.environ.get("WP_FULL", "") == "1"
LIMIT = 10 ** 9 if FULL else 12

#: параметры, которые не обязаны читаться — они часть протокола, а не провод
EXEMPT_PARAMS = {"self", "cls", "args", "kwargs", "_"}
#: имена методов протокола: их «не читает никто» ничего не значит
DUNDER = lambda n: n.startswith("__") and n.endswith("__")   # noqa: E731


def _walk(base):
    for dirpath, dirnames, names in os.walk(base):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for n in names:
            if n.endswith(".py"):
                yield os.path.join(dirpath, n)


def files():
    for root in ROOTS:
        base = os.path.join(_ROOT, root.strip())
        if os.path.isdir(base):
            yield from _walk(base)


def probe_reads():
    """Имена, которые читают ТОЛЬКО ПРИБОРЫ (`scripts/`). Отдельный диагноз, а не то же самое.

    ⊙⊙ Орган, чью величину читает лишь проба, СИНТАКСИЧЕСКИ жив и БИОЛОГИЧЕСКИ мёртв: в организме
    у неё потребителя нет. Смешивать это с «не читает вообще никто» нельзя — лечится разное.
    Мерено 08-06: `_motion_vxy`, `wall_dist`, `_flow_agree`, `_motor_vigor` — все четыре так."""
    out = set()
    for p in _walk(os.path.join(_ROOT, "scripts")):
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except (SyntaxError, UnicodeDecodeError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                out.add(n.attr)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                    and n.func.id in ("getattr", "hasattr") and len(n.args) >= 2 \
                    and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                out.add(n.args[1].value)
    return out


def rel(p):
    return os.path.relpath(p, _ROOT).replace(os.sep, "/")


def _external_source(node) -> bool:
    """Словарь, чей писатель СНАРУЖИ организма: окружение процесса и разбор HTTP-запроса. Умолчание там — протокол."""
    if isinstance(node, ast.Name):
        return node.id in ("environ", "request")
    if isinstance(node, ast.Attribute):
        if node.attr == "environ":
            return True
        return isinstance(node.value, ast.Name) and node.value.id == "request"
    return False


#: ⊙⊙ ОБЪЯВЛЕННОЕ ОКНО. Не всякая публикация без потребителя есть дефект: МИР законно печатает
#: истину для проб (он не орган), и у органа бывает окно для интроспекции. Но «законно» должно
#: быть СКАЗАНО в коде и НАЗВАТЬ читателя — иначе прибор не отличит окно от забытого провода, а
#: список из двадцати вопросов, где половина не вопросы, читают один раз и бросают.
WINDOW_MARK = "⊙окно"
#: ⊙ И то же для МОЛЧАНИЯ: `pass` законен ровно там, где сторож защищает ПРЕДМЕТ от ПРИБОРА.
#: Промолчать нельзя — можно только сказать вслух, назвав причину.
SILENT_MARK = "⊙молчит"
#: ⊙ ЧИТАТЕЛЬ ОКНА — проба или гейт из `scripts/`, названный в самой строке объявления.
READER = re.compile(r"([a-z_]+(?:_probe|_gate))")
SELF_ATTR = re.compile(r"self\.(\w+)")


def window_decl(lines, lineno):
    """Строка, объявляющая окно у публикации в строке `lineno`: она сама, если метка стоит на ней,
    или строка НАД ней, если метка висит там без собственного `self.X` (так объявлено
    `_place_next` → `ahead_probe`, и первая редакция W из-за этого ловила два случая из трёх).
    None — окна нет.

    ⊗ МЕТКУ ЧИТАЛИ ДВАЖДЫ, И ЧТЕНИЯ РАЗОШЛИСЬ (09-10): класс публикации смотрел только строку
    публикации и принимал любую метку, а W искал читателя сам и окно без имени пропускал с
    пометкой «его ловит C′». Не ловил никто: окно без читателя проходило гейт как объявленное,
    а окно строкой выше падало в C′. Теперь чтение одно, и оба класса берут его отсюда."""
    ln = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
    if WINDOW_MARK in ln:
        return ln
    up = lines[lineno - 2] if 2 <= lineno <= len(lines) + 1 else ""
    if WINDOW_MARK in up and not SELF_ATTR.search(up):
        return up
    return None


class Collect(ast.NodeVisitor):
    """Один проход: всё, что нужно всем шести формам."""

    def __init__(self, path):
        self.path = path
        self.src_lines = open(path, encoding="utf-8").read().splitlines()
        self.attr_reads = set()          # имена, прочитанные как `.X`
        self.attr_writes = []            # (имя, файл, строка, класс, читатели окна | None)
        self.calls_kw = defaultdict(set)  # имя функции → переданные ключевые слова
        self.called = set()              # имена, встреченные как вызов/ссылка
        self.funcs = []                  # (имя, узел, файл, класс)
        self.getattr_num = []            # (файл, строка, атрибут, умолчание)
        self.getattr_none = []           # (файл, строка, атрибут) — умолчание None: провод в никуда молчит
        self.get_num = []                # (файл, строка, ключ, умолчание) — `.get("имя", число)` на своём словаре
        self.swallowed = []              # (файл, строка, тип) — МОЛЧА
        self.counted = 0                 # `except …: swallowed()` — глотает, но СЧИТАЕТСЯ
        self.dynamic = 0                 # setattr/getattr(имя-переменная)/**kwargs
        self.str_lits = set()            # ЛЮБАЯ строка-константа: имя могли прочесть по ней
        self._cls = []

    # ── классы и функции ────────────────────────────────────────────────
    def visit_ClassDef(self, node):
        self._cls.append(node.name)
        self.generic_visit(node)
        self._cls.pop()

    def _func(self, node):
        self.funcs.append((node.name, node, self.path, self._cls[-1] if self._cls else None))
        self.generic_visit(node)

    visit_FunctionDef = _func
    visit_AsyncFunctionDef = _func

    # ── атрибуты ────────────────────────────────────────────────────────
    def visit_AugAssign(self, node):
        # ⚠ `self._nz += 1` есть И ЧТЕНИЕ, И ЗАПИСЬ: у цели ctx = Store, и без этой ветви прибор
        # объявлял мёртвыми все счётчики. Пойман на `LearnedSemantic._nz`.
        if isinstance(node.target, ast.Attribute):
            self.attr_reads.add(node.target.attr)
        self.generic_visit(node)

    def visit_Constant(self, node):
        # ⚠⚠ ИМЯ, ЛЕЖАЩЕЕ В СТРОКЕ, — ТОЖЕ ИМЯ. `self.__dict__.get("_memo_prep")` читает атрибут,
        # не касаясь его точкой; так же читают `getattr`, `hasattr`, конфиги и сериализация.
        # Прибор пойман на `RetinalPhaseAdapter._memo_prep` — он ЧИТАЕТСЯ строкой двумя строками
        # выше собственной записи. ⇒ любое имя, встреченное строкой где угодно в дереве, считается
        # прочитанным. Это даёт ложные ОТРИЦАНИЯ и не даёт ложных срабатываний — ровно тот перекос,
        # который здесь нужен: сказать «мёртв» о живом дороже, чем промолчать о мёртвом.
        if isinstance(node.value, str) and node.value:
            self.str_lits.add(node.value)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            self.attr_reads.add(node.attr)
        elif isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name) \
                and node.value.id in ("self", "cls"):
            _decl = window_decl(self.src_lines, node.lineno)
            self.attr_writes.append((node.attr, self.path, node.lineno,
                                     self._cls[-1] if self._cls else None,
                                     None if _decl is None else tuple(READER.findall(_decl))))
        else:                            # del / store не на self — читаем как чтение
            self.attr_reads.add(node.attr)
        self.generic_visit(node)

    # ── вызовы ──────────────────────────────────────────────────────────
    def visit_Call(self, node):
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
        if name:
            self.called.add(name)
            for kw in node.keywords:
                if kw.arg is None:
                    self.dynamic += 1    # **kwargs — состав неизвестен
                else:
                    self.calls_kw[name].add(kw.arg)
        if name in ("setattr", "delattr"):
            self.dynamic += 1
        # E″: `X.get("имя", число)` — умолчание на словаре; внешние входы (`environ`, `request.*`) не считаются
        if name == "get" and isinstance(fn, ast.Attribute) and len(node.args) == 2 \
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) \
                and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, (int, float)) \
                and not isinstance(node.args[1].value, bool) and not _external_source(fn.value) \
                and "/api/routes/" not in self.path.replace(os.sep, "/"):
            self.get_num.append((self.path, node.lineno, node.args[0].value, node.args[1].value))
        if name in ("getattr", "hasattr", "setattr", "delattr") and len(node.args) >= 2:
            a = node.args[1]
            # ⚠ ЧТЕНИЕ ЧЕРЕЗ ИМЯ-СТРОКУ ЕСТЬ ЧТЕНИЕ. Без этой строки прибор объявил бы мёртвым
            # всё, что читается только через `getattr(o, "_sf", …)`, — то есть ровно тот класс,
            # ради которого он и написан. Ложное срабатывание тут дороже пропуска.
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                self.attr_reads.add(a.value)
        if name == "getattr" and len(node.args) >= 2:
            a = node.args[1]
            if not isinstance(a, ast.Constant) or not isinstance(a.value, str):
                self.dynamic += 1        # имя атрибута вычисляется — прибор слеп
            elif len(node.args) == 3 and isinstance(node.args[2], ast.Constant) \
                    and isinstance(node.args[2].value, (int, float)) \
                    and not isinstance(node.args[2].value, bool):
                self.getattr_num.append((self.path, node.lineno, a.value, node.args[2].value))
            elif len(node.args) == 3 and isinstance(node.args[2], ast.Constant) and node.args[2].value is None:
                self.getattr_none.append((self.path, node.lineno, a.value))
        self.generic_visit(node)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.called.add(node.id)
        self.generic_visit(node)

    # ── проглоченные except ─────────────────────────────────────────────
    def visit_ExceptHandler(self, node):
        # ⊙⊙ ДВА РАЗНЫХ ГЛОТАНИЯ, И ТОЛЬКО ОДНО ДЕФЕКТНО. `pass` молчит по построению; `swallowed()`
        # глотает ровно так же, но ЗАПИСЫВАЕТ (файл, строку, тип), и его читают после ЛЮБОГО
        # прогона — включая чат и ночь, куда `settrace`-проба не достаёт. ⇒ гейт держит НОЛЬ
        # молчаливых, а считаемые лишь пересчитываются: они ждут шага ③ (снести те, что не
        # сработали ни разу, вместе со сторожем).
        body = node.body
        if len(body) == 1 and isinstance(body[0], ast.Pass):
            _pl = (self.src_lines[body[0].lineno - 1]
                   if 0 < body[0].lineno <= len(self.src_lines) else "")
            if SILENT_MARK not in _pl:
                t = "голый except" if node.type is None else ast.unparse(node.type)
                self.swallowed.append((self.path, node.lineno, t))
        elif len(body) == 1 and isinstance(body[0], ast.Expr)                 and isinstance(body[0].value, ast.Call)                 and isinstance(body[0].value.func, ast.Name)                 and body[0].value.func.id == "swallowed":
            self.counted += 1
        self.generic_visit(node)


def body_names(fn_node):
    """Все имена, упомянутые в ТЕЛЕ функции (сигнатура исключена)."""
    out = set()
    for st in fn_node.body:
        for n in ast.walk(st):
            if isinstance(n, ast.Name):
                out.add(n.id)
            elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                out.add(n.attr)          # ⚠ ТОЛЬКО ЧТЕНИЕ: `self.movers = []` не читает параметр
                #                          `movers`, а ЗАТЕНЯЕТ его. Без этой ветви прибор считал
                #                          запись одноимённого атрибута за чтение параметра и
                #                          пропустил самый дорогой мёртвый провод поля — движители,
                #                          которые принимались и выбрасывались (08-07, пятый раз,
                #                          и снова в ложное ОТРИЦАНИЕ).
            elif isinstance(n, ast.arg):
                out.add(n.arg)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                out.add(n.value)          # имя в строке (getattr/локали) — считаем чтением
    return out


def params_of(fn_node):
    a = fn_node.args
    return [p.arg for p in (a.posonlyargs + a.args + a.kwonlyargs)]


def empty_vessel(fn_node):
    """Тело возвращает ТОЛЬКО пустое на всех путях (и не пустая заглушка `...`/docstring)."""
    rets = [n for n in ast.walk(fn_node) if isinstance(n, ast.Return)]
    if not rets:
        return None
    kinds = set()
    for r in rets:
        v = r.value
        if v is None:
            kinds.add("None")
        elif isinstance(v, ast.List) and not v.elts:
            kinds.add("[]")
        elif isinstance(v, ast.Dict) and not v.keys:
            kinds.add("{}")
        elif isinstance(v, ast.Tuple) and not v.elts:
            kinds.add("()")
        elif isinstance(v, ast.Constant) and (v.value == 0 or v.value == 0.0 or v.value == ""
                                              or v.value is False or v.value is None):
            kinds.add(repr(v.value))
        else:
            return None
    # ⊗⊗⊗⊗ СОСУД — ТОТ, ЧЬЁ ТЕЛО НЕ ДЕЛАЕТ НИЧЕГО, а не тот, кто ничего не ВОЗВРАЩАЕТ. Здесь
    # стояло «тело короче трёх операторов» — и прибор объявил сосудами шестнадцать обычных
    # процедур с ранним `return` (`_note_own_voice`, `maybe_run`, `_loop`…). Все шестнадцать —
    # ложные: они работают, просто не возвращают значения. ⇒ проверять надо ДЕЙСТВИЯ: в теле не
    # должно быть ничего, кроме возвратов, `pass` и докстринга. Четвёртый раз, когда прибор
    # поймал себя, и снова в сторону ложного СРАБАТЫВАНИЯ — самого дорогого здесь направления.
    for st in fn_node.body:
        if isinstance(st, (ast.Return, ast.Pass)):
            continue
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue                                   # докстринг или `...`
        return None                                    # что-то делает — не сосуд
    return "/".join(sorted(kinds))


def main():
    per_file = {}
    for p in files():
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except (SyntaxError, UnicodeDecodeError) as e:
            print(f"  ⚠ не разобран: {rel(p)} — {type(e).__name__}")
            continue
        c = Collect(p)
        c.visit(tree)
        per_file[p] = c

    # ── сводим дерево целиком ───────────────────────────────────────────
    all_reads, all_called, dynamic, all_strs, n_counted = set(), set(), 0, set(), 0
    kw_by_func = defaultdict(set)
    for c in per_file.values():
        all_reads |= c.attr_reads
        all_strs |= c.str_lits
        all_called |= c.called
        dynamic += c.dynamic
        n_counted += c.counted
        for k, v in c.calls_kw.items():
            kw_by_func[k] |= v

    # имена функций, встречающиеся больше одного раза — по ним A судить нельзя
    fname_count = defaultdict(int)
    for c in per_file.values():
        for name, _n, _p, _cl in c.funcs:
            fname_count[name] += 1

    seen_by_probes = probe_reads()
    A, Aq, B, C, Cp, Cw, D, E, F = [], [], [], [], [], [], [], [], []
    En: list = []
    Eg: list = []
    n_funcs = n_params = 0
    for c in per_file.values():
        for name, node, path, cls in c.funcs:
            n_funcs += 1
            names = body_names(node)
            for prm in params_of(node):
                if prm in EXEMPT_PARAMS or prm.startswith("_"):
                    continue
                n_params += 1
                if prm in names:
                    continue
                passed = prm in kw_by_func.get(name, ())
                where = f"{rel(path)}:{node.lineno}"
                if passed and fname_count[name] == 1:
                    A.append((where, f"{cls + '.' if cls else ''}{name}", prm))
                elif passed:
                    # ⊗ ТЁЗКА: имя функции в дереве не одно, значит вызов мог метить в другую.
                    # Молча выбрасывать нельзя — ровно сюда провалился `trajectory(max_time_s=…)`,
                    # мёртвый параметр, который сегодня искали руками.
                    Aq.append((where, f"{cls + '.' if cls else ''}{name}", prm, fname_count[name]))
                else:
                    B.append((where, f"{cls + '.' if cls else ''}{name}", prm))
            ev = empty_vessel(node)
            if ev and not DUNDER(name):
                D.append((f"{rel(path)}:{node.lineno}", f"{cls + '.' if cls else ''}{name}", ev))
        for attr, path, line, cls, readers in c.attr_writes:
            if attr in all_reads or attr in all_strs or DUNDER(attr):
                continue
            row = (f"{rel(path)}:{line}", f"{cls or '?'}.{attr}")
            # ⊗ ОКНО БЕЗ ИМЕНИ ЧИТАТЕЛЯ — НЕ ОКНО. Метка снимает вопрос к публикации, лишь назвав
            # того, кто её читает (его и проверяет W); без имени она ничего не объявляет, и
            # публикация судится как необъявленная — C′, если её читает проба, иначе C.
            if readers:
                Cw.append(row)
            else:
                if readers is not None:
                    row = (row[0], row[1] + f"   {WINDOW_MARK} без имени читателя")
                (Cp if attr in seen_by_probes else C).append(row)
        for path, line, attr, dflt in c.getattr_num:
            E.append((f"{rel(path)}:{line}", attr, dflt))
        for path, line, attr in c.getattr_none:
            En.append((f"{rel(path)}:{line}", attr))
        for path, line, key, dflt in c.get_num:
            Eg.append((f"{rel(path)}:{line}", key, dflt))
        for path, line, t in c.swallowed:
            F.append((f"{rel(path)}:{line}", t))

    def head(title, rows, fmt):
        print(f"\n{'=' * 92}\n{title}  —  {len(rows)}")
        for r in sorted(set(rows))[:LIMIT]:
            print("   " + fmt(r))
        if len(set(rows)) > LIMIT:
            print(f"   … ещё {len(set(rows)) - LIMIT} (WP_FULL=1)")

    print(f"корни: {', '.join(ROOTS)} · файлов {len(per_file)} · функций {n_funcs} · "
          f"параметров {n_params}")
    print(f"⚠ динамических обращений (setattr / вычисляемый getattr / **kwargs): {dynamic} — "
          f"на столько прибор слеп по построению")

    head("A. ПЕРЕДАВАЕМЫЙ МЁРТВЫЙ ПАРАМЕТР — вызывающий передаёт, тело не читает",
         A, lambda r: f"{r[0]:<44} {r[1]}({r[2]}=…)")
    head("A′. то же, но имя функции в дереве НЕ ОДНО — вызов мог метить в тёзку. Смотреть глазами",
         Aq, lambda r: f"{r[0]:<44} {r[1]}({r[2]}=…)   тёзок: {r[3]}")
    head("B. мёртвый параметр — не читается и никем не передаётся",
         B, lambda r: f"{r[0]:<44} {r[1]}({r[2]})")
    head("C. МЁРТВАЯ ПУБЛИКАЦИЯ — пишется, не читает НИКТО: ни субстрат, ни прибор",
         C, lambda r: f"{r[0]:<44} {r[1]}")
    head("C′. ПУБЛИКАЦИЯ ДЛЯ ПРИБОРА, НЕ ОБЪЯВЛЕННАЯ ОКНОМ — вопрос: чей это орган и кто его читает",
         Cp, lambda r: f"{r[0]:<44} {r[1]}")
    head(f"C″. объявленное ОКНО (`{WINDOW_MARK}` с именем читателя) — сказано вслух, вопросом не считается",
         Cw, lambda r: f"{r[0]:<44} {r[1]}")
    head("D. ПУСТОЙ СОСУД — возвращает только пустое на всех путях",
         D, lambda r: f"{r[0]:<44} {r[1]} → {r[2]}")
    head("E. `getattr` С ЧИСЛОВЫМ УМОЛЧАНИЕМ — стык, отдающий число вместо поломки",
         E, lambda r: f"{r[0]:<44} getattr(…, {r[1]!r}, {r[2]})")
    head("E′. `getattr` С УМОЛЧАНИЕМ None — молчит ровно тогда, когда писатель умер (09-12: `_route_scene_cues`)",
         En, lambda r: f"{r[0]:<44} getattr(…, {r[1]!r}, None)")
    head("E″. `.get(\"имя\", число)` НА СВОЁМ СЛОВАРЕ — умолчание в одежде словаря (09-13, роадмап 32)",
         Eg, lambda r: f"{r[0]:<44} .get({r[1]!r}, {r[2]})")
    head("F. ПРОГЛОЧЕННЫЙ МОЛЧА `except … : pass` — дефект по построению",
         F, lambda r: f"{r[0]:<44} except {r[1]}: pass")
    print(f"\n{'=' * 92}\nF′. СЧИТАЕМОЕ глотание (`except … : swallowed()`) — {n_counted}")
    print("   ⊙ Не дефект и не решение: шаг ① цепочки. Считать → прогнать всё → снести тех, кто\n"
          "     не сработал НИ РАЗУ, вместе со сторожем. Счётчик — `house.swallow.report()`.")

    # ── F, РАЗОБРАННЫЙ ПО ТИПАМ ──────────────────────────────────────────────
    # ⊙⊙ 398 — число, с которым нечего делать: расставлять логи в 398 мест роадмап прямо
    # запрещает («шум, и он утонет в себе же»). А вот ТИП ловится статически и делит их на два
    # разных вопроса. ПЯТЬ типов объявлены дефектными ДО прогона (`swallowed_probe`): они
    # никогда не бывают потоком управления, они значат «код не сошёлся сам с собой». Такой
    # `except` дефектен НЕ потому, что сработал, а потому, что ОБЪЯВЛЕН ловить поломку молча.
    FATAL = ("NameError", "UnboundLocalError", "AttributeError", "TypeError", "IndexError")
    by_type = defaultdict(int)
    fatal_sites = []
    for where, t in set(F):
        by_type[t] += 1
        if any(f in t for f in FATAL):
            fatal_sites.append((where, t))
    print(f"\n{'=' * 92}\nF ПО ТИПАМ — что именно объявлено проглатывать")
    for t, n in sorted(by_type.items(), key=lambda kv: -kv[1])[:14]:
        mark = "  ⊗ ловит поломку" if any(f in t for f in FATAL) else ""
        print(f"   {n:>4}  except {t}{mark}")
    if len(by_type) > 14:
        print(f"   … ещё {len(by_type) - 14} различных типов")
    print(f"\n   ⊗ ловящих ОБЪЯВЛЕННО-ДЕФЕКТНЫЕ типы: {len(fatal_sites)}")
    for where, t in sorted(fatal_sites)[:LIMIT]:
        print(f"      {where:<41} except {t}: pass")
    print(f"   ⊙ голых `except Exception` / `except:` — {by_type.get('Exception', 0)}"
          f" + {by_type.get('голый except', 0)}: они ловят и то и другое, и потому "
          f"неразличимы по тексту")

    # ── ПООРГАННО: где болезнь гуще. Не сумма, а ПЛОТНОСТЬ — орган из 30 строк с одним
    #    мёртвым проводом болен сильнее, чем `runtime` из 6000 с пятью.
    pub_total = defaultdict(int)
    for c in per_file.values():
        for attr, path, _l, _cl, _w in c.attr_writes:
            if not DUNDER(attr):
                pub_total[rel(path)] += 1
    dead_by = defaultdict(lambda: [0, 0, 0, 0, 0])       # C, E, F, A+A′, B
    for r in set(C):
        dead_by[r[0].rsplit(":", 1)[0]][0] += 1
    for r in set(E):
        dead_by[r[0].rsplit(":", 1)[0]][1] += 1
    for r in set(F):
        dead_by[r[0].rsplit(":", 1)[0]][2] += 1
    for r in set(A) | {(x[0], x[1], x[2]) for x in set(Aq)}:
        dead_by[r[0].rsplit(":", 1)[0]][3] += 1
    for r in set(B):
        dead_by[r[0].rsplit(":", 1)[0]][4] += 1

    print(f"\n{'=' * 92}\nПООРГАННО — где провода мертвы гуще всего")
    print(f"{'файл':<38} {'публикаций':>11} {'из них МЁРТВЫХ':>15} {'getattr#':>9} "
          f"{'except:pass':>12} {'парам.':>7}")
    rows = sorted(dead_by.items(), key=lambda kv: -(kv[1][0] + kv[1][3]))[:LIMIT]
    for f_, (dc, de, df, da, db) in rows:
        tot = pub_total.get(f_, 0)
        share = f"{dc}/{tot} ({dc / tot:.0%})" if tot else f"{dc}/0"
        print(f"{f_:<38} {tot:>11} {share:>15} {de:>9} {df:>12} {da + db:>7}")

    # ⊗⊗⊗⊗ ОКНО ПРИНИМАЛОСЬ НА ВЕРУ — И ЭТО БЫЛ СПОСОБ ОБОЙТИ СОБСТВЕННЫЙ ГЕЙТ. Метка `⊙окно`
    # снимала вопрос к публикации, а НАЗВАННОГО в ней читателя никто не проверял: достаточно было
    # написать имя любой пробы. Мерено 08-10 руками — **три объявления из восьми ВРАЛИ**
    # (`world_richness_probe` не читает `race_cut` · `ground_flow_physics_probe` не читает
    # `_flow_row` · `ahead_probe` не читает `_place_next`), то есть 37%.
    # ⊙⊙ Это тот же класс, что «доктрина архитектуры врёт как число в доке», но ВНУТРИ прибора,
    # которым мы ловим враньё. Проверяется он тем же вопросом: КТО ЧИТАЕТ — и теперь спрашивается
    # у самой пробы, а не у комментария рядом с публикацией.
    # ⊙ Читатели берутся из `window_decl` — того же чтения метки, что решает класс публикации;
    # окно без имени читателя сюда не попадает, его судят C′/C. Проверяется КАЖДОЕ имя строки
    # (`self.a = self.b = …` — оба), а не только первое, как при разборе текста.
    W = []
    for c in per_file.values():
        for attr, path, line, _cl, readers in c.attr_writes:
            for nm in readers or ():
                f_ = os.path.join(_ROOT, "scripts", f"{nm}.py")
                txt = ""
                if os.path.exists(f_):
                    with open(f_, encoding="utf-8", errors="ignore") as fh:
                        txt = fh.read()
                if attr.lstrip("_") not in txt:
                    W.append((f"{rel(path)}:{line}", attr, nm,
                              "нет файла" if not txt else "не читает"))
    head("W. ОКНО, НАЗВАВШЕЕ ЧИТАТЕЛЯ, КОТОРЫЙ ЕГО НЕ ЧИТАЕТ — объявление, не исполненное кодом",
         W, lambda r: f"{r[0]:<44} self.{r[1]} → {r[2]} ({r[3]})")

    print(f"\n{'=' * 92}\nИТОГ: A {len(set(A))} · A′ {len(set(Aq))} · B {len(set(B))} · "
          f"C {len(set(C))} · C′ {len(set(Cp))} · C″ {len(set(Cw))} · "
          f"D {len(set(D))} · E {len(set(E))} · E′ {len(set(En))} · E″ {len(set(Eg))} · F {len(set(F))} · W {len(set(W))}")
    print("⊙ A и C — гарантированные дефекты: кто-то верит, что соединён, и не соединён.")
    print("⊙ Числа — НИЖНЯЯ ГРАНИЦА: чтения считаются по имени по всему дереву.")

    # ── ГЕЙТ-ХРАПОВИК ────────────────────────────────────────────────────────
    # ⊙⊙ Прибор, который только печатает, ничего не держит: список читают один раз и забывают.
    # Здесь он ПАДАЕТ, и потому мёртвый провод перестаёт быть невидимым ПО ПОСТРОЕНИЮ — ровно
    # то, чего не хватало (за один день 08-06 три штуки нашлись случайно, ни одна прибором).
    # ⊙ A держится НУЛЁМ: «передают и не читаю» — дефект без оговорок, оправдания ему нет.
    # ⊙ У C планка, а не ноль: семь оставшихся живут в органах со своими открытыми пунктами, и
    #   сносить их вслепую значит терять намерение. Храповик разрешает УМЕНЬШАТЬ и запрещает
    #   РАСТИТЬ. ⚠ Опустил число — опусти и планку, тем же коммитом.
    # ⊙ И у C′ своя планка: новая публикация «только для прибора» проходит гейт ТОЛЬКО помеченной
    #   `⊙окно` с именем читателя. Промолчать больше нельзя — можно лишь сказать вслух.
    # ⊙ C = 1 — это `SensorsMixin._fog_prior`, и он оставлен НАМЕРЕННО: он хвост цепочки
    #   `_place_agree → _place_conf → _fog → _fog_prior`, единственного (и оборванного) выхода
    #   органа места в поведение. Сносить его значит закрывать вопрос, который решать не мне.
    # ⊙ A вернулся к НУЛЮ: слой динамики подключён (гонка движителей в `EyeField.build`), и
    #   `movers` перестал быть параметром в никуда. Планка снова жёсткая.
    # ⊙ ХРАПОВИК: планка опускается тем же коммитом, что опустил число, и НЕ РАСТЁТ никогда.
    #   C: 1 → 0 (08-09) — снесён `_fog_prior`, последняя мёртвая публикация. Ноль есть ноль:
    #      теперь ЛЮБАЯ новая публикация без читателя красит гейт.
    #   C′: 10 → 9 (08-09) — пять окон объявлены вслух (`⊙окно` + имя прибора), одно ушло с туманом.
    #   W: НОЛЬ с рождения (08-10) — окно, назвавшее читателя, который его не читает, есть
    #      объявление, не исполненное кодом. Планка жёсткая ПО ПОСТРОЕНИЮ: соврать в объявлении
    #      нельзя, можно лишь назвать того, кто правда читает, — иначе метка `⊙окно` становится
    #      способом обойти собственный гейт (мерено: три объявления из восьми врали).
    A_BAR, C_BAR, CP_BAR = 0, 0, 0   # ⊙ храповик: 2 → 1 08-23 (снос `conf`) → 0 08-26 (тело
    #                                   забрало корректоры, и `_pace_raw` перестал висеть)
    ok_w = len(set(W)) == 0
    ok_f = len(set(F)) == 0
    print(f"\n{'=' * 92}\nГЕЙТ")
    ok_a, ok_c = len(set(A)) <= A_BAR, len(set(C)) <= C_BAR
    ok_p = len(set(Cp)) <= CP_BAR
    ok_d = len(set(D)) == 0
    # ⊙⊙ B ВСТАЁТ ПОД ХРАПОВИК 08-10: он назывался «потолком автомата» и держался 33, а оказался
    # разбираемым — 8 параметров сняты руками (у каждого свой вердикт), 25 объявлены ПОДЧЁРКИВАНИЕМ
    # (`_ctx` у секций `state_snapshot`: единая сигнатура диспетчер-таблицы, часть секций честно не
    # нуждается в общем контексте). Механизм объявления в приборе уже стоял — он и так пропускает
    # `_`-параметры, ровно как `⊙окно` пропускает публикацию для прибора.
    ok_b = len(set(B)) == 0
    EN_BAR = 1                       # ⊙ храповик E′ (09-12): 118 → 1; остался чужой объект CARLA (`ev.other_actor`)
    ok_en = len(set(En)) <= EN_BAR
    EG_BAR = 0                       # ⊙ храповик E″ (09-13): 91 → 0 — связка, закон источника, след мотора читаются прямо
    ok_eg = len(set(Eg)) <= EG_BAR
    print(f"   [{'PASS' if ok_a else 'FAIL'}] A ≤ {A_BAR} — передают и не читают "
          f"(сейчас {len(set(A))}; планка держит долг движителей — см. код)")
    print(f"   [{'PASS' if ok_c else 'FAIL'}] C ≤ {C_BAR} — мёртвых публикаций не прибавилось "
          f"(сейчас {len(set(C))})")
    print(f"   [{'PASS' if ok_p else 'FAIL'}] C′ ≤ {CP_BAR} — публикаций без объявленного читателя "
          f"не прибавилось (сейчас {len(set(Cp))})")
    print(f"   [{'PASS' if ok_w else 'FAIL'}] W = 0 — ни одного ОКНА, назвавшего чужого читателя "
          f"(сейчас {len(set(W))})")
    print(f"   [{'PASS' if ok_f else 'FAIL'}] F = 0 — ни одного МОЛЧАЛИВОГО `except: pass` "
          f"(сейчас {len(set(F))}; считаемых {n_counted})")
    print(f"   [{'PASS' if ok_d else 'FAIL'}] D = 0 — ни одного пустого сосуда "
          f"(сейчас {len(set(D))})")
    print(f"   [{'PASS' if ok_b else 'FAIL'}] B = 0 — ни одного мёртвого параметра "
          f"(сейчас {len(set(B))}; неиспользуемое по замыслу объявляется `_`-именем)")
    print(f"   [{'PASS' if ok_en else 'FAIL'}] E′ ≤ {EN_BAR} — `getattr(…, None)` не прибавилось "
          f"(сейчас {len(set(En))}; поле объявляется в конструкторе и читается прямо)")
    print(f"   [{'PASS' if ok_eg else 'FAIL'}] E″ ≤ {EG_BAR} — `.get(\"имя\", число)` на своём словаре не прибавилось "
          f"(сейчас {len(set(Eg))}; ключ объявляет писатель, отсутствие обязательного — поломка)")
    if ok_c and len(set(C)) < C_BAR:
        print(f"   ⊙ C опустился ниже планки ({len(set(C))} < {C_BAR}) — ОПУСТИ `C_BAR` тем же коммитом")
    if ok_p and len(set(Cp)) < CP_BAR:
        print(f"   ⊙ C′ опустился ниже планки ({len(set(Cp))} < {CP_BAR}) — ОПУСТИ `CP_BAR`")
    print("   ⊙ Новая публикация без потребителя проходит гейт ТОЛЬКО помеченной `⊙окно` с именем\n"
          "     того, кто её читает. Промолчать больше нельзя — можно только сказать вслух.")
    return 0 if (ok_a and ok_c and ok_p and ok_f and ok_d and ok_w and ok_b and ok_en and ok_eg) else 1


if __name__ == "__main__":
    sys.exit(main())
