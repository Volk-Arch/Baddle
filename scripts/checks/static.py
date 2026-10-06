"""static — текст организма и приборов без прогона, секунды.

Бары:
  проводка (корни — пакеты организма): A ≤ 0 передают и не читают · B = 0 мёртвый параметр · C ≤ 0 мёртвая
    публикация · C′ ≤ 0 публикация для прибора без окна · D = 0 пустой сосуд · E′ ≤ 1 `getattr(…, None)` ·
    E″ ≤ 0 `.get("имя", число)` на своём словаре · F = 0 молчаливый `except: pass` · W = 0 окно с не читающим читателем;
    без бара: A′ (тёзки) · C″ (объявленные окна) · E (`getattr` с числом) · F′ (считаемое глотание) · F дефектных
    типов · динамических обращений;
  связывание: вызовов `.feed_/.hear_/.see_…`, не связывающихся с сигнатурой `Runtime` (организм ⊕ приборы ⊕ набор),
    = 0 · приборов, которые не импортируются, = 0;
  мёртвые имена: канарейки не среди неиспользуемых · прибор не пуст (имён ≥ 100 и файлов ≥ 100); без бара: мёртвых
    (не упомянуты нигде) · зовёт только проба (класс C′ — ждёт потребителя, не ножа);
  гниль приборов: приборов (scripts/ ⊕ набор), зовущих снесённое, = 0.
Меры — нижние границы: чтения — по имени по всему дереву; динамика (`setattr`, `**kw`, `getattr(o, имя)`) невидима.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import os
import re
from collections import defaultdict

from checks import ROOT, Bar

#: порядок обхода решает владельца имени из двух файлов (мёртвые имена: первое объявление) — как у источника
PKGS = ("api", "house", "vision", "hearing", "body", "memory", "chem", "speech", "world")
SCRIPTS = os.path.join(ROOT, "scripts")
KIT = os.path.join(SCRIPTS, "checks")


def _walk(base):
    for dirpath, dirnames, names in os.walk(base):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for n in names:
            if n.endswith(".py"):
                yield os.path.join(dirpath, n)


def _organism_files() -> list:
    return [p for pkg in PKGS for p in _walk(os.path.join(ROOT, pkg))]


def _instrument_files() -> list:
    """Приборы: `scripts/*.py` ⊕ набор `scripts/checks/*.py`."""
    return [os.path.join(d, f) for d in (SCRIPTS, KIT) for f in sorted(os.listdir(d)) if f.endswith(".py")]


def _rel(p):
    return os.path.relpath(p, ROOT).replace(os.sep, "/")


def _few(rows, k: int = 4) -> str:
    rows = sorted(set(rows))
    head = " · ".join(str(r) for r in rows[:k])
    return f"{len(rows)}" + (f": {head}" if rows else "") + (f" · … +{len(rows) - k}" if len(rows) > k else "")


# ══ проводка ════════════════════════════════════════════════════════════════════════════════════════════════════════

EXEMPT_PARAMS = {"self", "cls", "args", "kwargs", "_"}
DUNDER = lambda n: n.startswith("__") and n.endswith("__")   # noqa: E731
FATAL = ("NameError", "UnboundLocalError", "AttributeError", "TypeError", "IndexError")
WINDOW_MARK = "⊙окно"            # публикация для прибора, названного в той же строке (или строкой выше)
SILENT_MARK = "⊙молчит"          # `pass`, объявленный вслух
READER = re.compile(r"([a-z_]+(?:_probe|_gate))")
SELF_ATTR = re.compile(r"self\.(\w+)")


def _probe_reads():
    """Имена, которые читают приборы (`scripts/` целиком): публикация, читаемая лишь ими, — C′, а не C."""
    out = set()
    for p in _walk(SCRIPTS):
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


def _external_source(node) -> bool:
    """Словарь, чей писатель снаружи организма: окружение процесса и HTTP-запрос — умолчание там протокол."""
    if isinstance(node, ast.Name):
        return node.id in ("environ", "request")
    if isinstance(node, ast.Attribute):
        if node.attr == "environ":
            return True
        return isinstance(node.value, ast.Name) and node.value.id == "request"
    return False


def _window_decl(lines, lineno):
    """Строка, объявляющая окно публикации: она сама с меткой или строка над ней (метка без своего `self.X`)."""
    ln = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
    if WINDOW_MARK in ln:
        return ln
    up = lines[lineno - 2] if 2 <= lineno <= len(lines) + 1 else ""
    if WINDOW_MARK in up and not SELF_ATTR.search(up):
        return up
    return None


class _Collect(ast.NodeVisitor):
    """Один проход по файлу: всё, что нужно всем формам."""

    def __init__(self, path):
        self.path = path
        self.src_lines = open(path, encoding="utf-8").read().splitlines()
        self.attr_reads = set()
        self.attr_writes = []            # (имя, файл, строка, класс, читатели окна | None)
        self.calls_kw = defaultdict(set)
        self.called = set()
        self.funcs = []                  # (имя, узел, файл, класс)
        self.getattr_num = []
        self.getattr_none = []
        self.get_num = []
        self.swallowed = []
        self.counted = 0
        self.dynamic = 0
        self.str_lits = set()
        self._cls = []

    def visit_ClassDef(self, node):
        self._cls.append(node.name)
        self.generic_visit(node)
        self._cls.pop()

    def _func(self, node):
        self.funcs.append((node.name, node, self.path, self._cls[-1] if self._cls else None))
        self.generic_visit(node)

    visit_FunctionDef = _func
    visit_AsyncFunctionDef = _func

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Attribute):     # `self._n += 1` — и чтение, и запись
            self.attr_reads.add(node.target.attr)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and node.value:  # имя в строке — тоже имя (getattr, сериализация)
            self.str_lits.add(node.value)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            self.attr_reads.add(node.attr)
        elif isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name) \
                and node.value.id in ("self", "cls"):
            decl = _window_decl(self.src_lines, node.lineno)
            self.attr_writes.append((node.attr, self.path, node.lineno,
                                     self._cls[-1] if self._cls else None,
                                     None if decl is None else tuple(READER.findall(decl))))
        else:
            self.attr_reads.add(node.attr)
        self.generic_visit(node)

    def visit_Call(self, node):
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
        if name:
            self.called.add(name)
            for kw in node.keywords:
                if kw.arg is None:
                    self.dynamic += 1
                else:
                    self.calls_kw[name].add(kw.arg)
        if name in ("setattr", "delattr"):
            self.dynamic += 1
        if name == "get" and isinstance(fn, ast.Attribute) and len(node.args) == 2 \
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) \
                and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, (int, float)) \
                and not isinstance(node.args[1].value, bool) and not _external_source(fn.value) \
                and "/api/routes/" not in self.path.replace(os.sep, "/"):
            self.get_num.append((self.path, node.lineno, node.args[0].value, node.args[1].value))
        if name in ("getattr", "hasattr", "setattr", "delattr") and len(node.args) >= 2:
            a = node.args[1]
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                self.attr_reads.add(a.value)
        if name == "getattr" and len(node.args) >= 2:
            a = node.args[1]
            if not isinstance(a, ast.Constant) or not isinstance(a.value, str):
                self.dynamic += 1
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

    def visit_ExceptHandler(self, node):
        body = node.body
        if len(body) == 1 and isinstance(body[0], ast.Pass):
            pl = self.src_lines[body[0].lineno - 1] if 0 < body[0].lineno <= len(self.src_lines) else ""
            if SILENT_MARK not in pl:
                t = "голый except" if node.type is None else ast.unparse(node.type)
                self.swallowed.append((self.path, node.lineno, t))
        elif len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Call) \
                and isinstance(body[0].value.func, ast.Name) and body[0].value.func.id == "swallowed":
            self.counted += 1
        self.generic_visit(node)


def _body_names(fn_node):
    """Имена, упомянутые в теле функции (сигнатура исключена); запись `self.x = …` параметр `x` не читает."""
    out = set()
    for st in fn_node.body:
        for n in ast.walk(st):
            if isinstance(n, ast.Name):
                out.add(n.id)
            elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                out.add(n.attr)
            elif isinstance(n, ast.arg):
                out.add(n.arg)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                out.add(n.value)
    return out


def _params_of(fn_node):
    a = fn_node.args
    return [p.arg for p in (a.posonlyargs + a.args + a.kwonlyargs)]


def _empty_vessel(fn_node):
    """Тело ничего не делает (только возвраты, `pass`, докстринг) и возвращает только пустое на всех путях."""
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
    for st in fn_node.body:
        if isinstance(st, (ast.Return, ast.Pass)):
            continue
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue
        return None
    return "/".join(sorted(kinds))


def wiring() -> list:
    per_file, bad_parse = {}, []
    for p in _organism_files():
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except (SyntaxError, UnicodeDecodeError) as e:
            bad_parse.append(f"{_rel(p)} {type(e).__name__}")
            continue
        c = _Collect(p)
        c.visit(tree)
        per_file[p] = c

    all_reads, all_strs, dynamic, n_counted = set(), set(), 0, 0
    kw_by_func = defaultdict(set)
    fname_count = defaultdict(int)
    for c in per_file.values():
        all_reads |= c.attr_reads
        all_strs |= c.str_lits
        dynamic += c.dynamic
        n_counted += c.counted
        for k, v in c.calls_kw.items():
            kw_by_func[k] |= v
        for name, _n, _p, _cl in c.funcs:
            fname_count[name] += 1

    seen_by_probes = _probe_reads()
    A, Aq, B, C, Cp, Cw, D, E, En, Eg, F, W = ([] for _ in range(12))
    n_funcs = n_params = 0
    for c in per_file.values():
        for name, node, path, cls in c.funcs:
            n_funcs += 1
            names = _body_names(node)
            who = f"{cls + '.' if cls else ''}{name}"
            for prm in _params_of(node):
                if prm in EXEMPT_PARAMS or prm.startswith("_"):
                    continue
                n_params += 1
                if prm in names:
                    continue
                where = f"{_rel(path)}:{node.lineno}"
                passed = prm in kw_by_func.get(name, ())
                if passed and fname_count[name] == 1:
                    A.append(f"{where} {who}({prm}=…)")
                elif passed:                       # тёзка: вызов мог метить в другую функцию того же имени
                    Aq.append(f"{where} {who}({prm}=…) тёзок {fname_count[name]}")
                else:
                    B.append(f"{where} {who}({prm})")
            ev = _empty_vessel(node)
            if ev and not DUNDER(name):
                D.append(f"{_rel(path)}:{node.lineno} {who} → {ev}")
        for attr, path, line, cls, readers in c.attr_writes:
            if attr in all_reads or attr in all_strs or DUNDER(attr):
                continue
            row = f"{_rel(path)}:{line} {cls or '?'}.{attr}"
            if readers:
                Cw.append(row)
            else:                                   # окно без имени читателя — не окно
                if readers is not None:
                    row += f" ({WINDOW_MARK} без имени читателя)"
                (Cp if attr in seen_by_probes else C).append(row)
        E += [f"{_rel(p)}:{ln} getattr(…, {a!r}, {d})" for p, ln, a, d in c.getattr_num]
        En += [f"{_rel(p)}:{ln} getattr(…, {a!r}, None)" for p, ln, a in c.getattr_none]
        Eg += [f"{_rel(p)}:{ln} .get({k!r}, {d})" for p, ln, k, d in c.get_num]
        F += [(f"{_rel(p)}:{ln}", t) for p, ln, t in c.swallowed]
        for attr, path, line, _cl, readers in c.attr_writes:     # читатель окна обязан читать имя
            for nm in readers or ():
                f_ = os.path.join(SCRIPTS, f"{nm}.py")
                txt = open(f_, encoding="utf-8", errors="ignore").read() if os.path.exists(f_) else ""
                if attr.lstrip("_") not in txt:
                    W.append(f"{_rel(path)}:{line} self.{attr} → {nm} ({'нет файла' if not txt else 'не читает'})")
    fatal_sites = [f"{w} except {t}" for w, t in set(F) if any(f in t for f in FATAL)]
    Fs = [f"{w} except {t}: pass" for w, t in F]

    n = lambda rows: len(set(rows))   # noqa: E731
    head = f"файлов {len(per_file)} · функций {n_funcs} · параметров {n_params}"
    return [
        Bar("проводка · корни — пакеты организма", head + (f" · не разобраны: {bad_parse}" if bad_parse else ""),
            "", None),
        Bar("проводка · A передают и не читают", _few(A), "≤ 0", n(A) <= 0),
        Bar("проводка · B мёртвый параметр", _few(B), "= 0", n(B) == 0),
        Bar("проводка · C мёртвая публикация", _few(C), "≤ 0", n(C) <= 0),
        Bar("проводка · C′ публикация для прибора без окна", _few(Cp), "≤ 0", n(Cp) <= 0),
        Bar("проводка · D пустой сосуд", _few(D), "= 0", n(D) == 0),
        Bar("проводка · E′ getattr(…, None)", _few(En), "≤ 1", n(En) <= 1),
        Bar("проводка · E″ .get(\"имя\", число) на своём", _few(Eg), "≤ 0", n(Eg) <= 0),
        Bar("проводка · F молчаливый except: pass", _few(Fs), "= 0", n(F) == 0),
        Bar("проводка · W окно с не читающим читателем", _few(W), "= 0", n(W) == 0),
        Bar("проводка · A′ тёзки — смотреть глазами", _few(Aq), "", None),
        Bar("проводка · C″ объявленные окна", _few(Cw), "", None),
        Bar("проводка · E getattr с числом", _few(E), "", None),
        Bar("проводка · F′ считаемое глотание swallowed()", f"{n_counted}", "", None),
        Bar("проводка · F ловящих дефектные типы", _few(fatal_sites), "", None),
        Bar("проводка · динамических обращений (прибор слеп)", f"{dynamic}", "", None),
    ]


# ══ связывание ══════════════════════════════════════════════════════════════════════════════════════════════════════

def binding() -> list:
    """① вызов `x.feed_/hear_/see_…(…)` связывается с сигнатурой `Runtime` (иначе — `TypeError`, съедаемый ближайшим
    `except`); ② каждый прибор импортируется (иначе — гейт, который не может покраснеть). Вызовы через `*args`/`**kw`
    не судятся."""
    from house.runtime import Runtime
    bad = []
    for p in _organism_files() + _instrument_files():
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except SyntaxError:
            continue                                   # неразбираемый прибор называет ②
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            name = node.func.attr
            fn = getattr(Runtime, name, None)
            if fn is None or not callable(fn) or not name.startswith(("feed_", "hear_", "see_")):
                continue
            if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
                continue
            try:
                inspect.signature(fn).bind(*([None] * (len(node.args) + 1)), **{k.arg: None for k in node.keywords})
            except TypeError as e:
                bad.append(f"{_rel(p)}:{node.lineno} {name}(…) {e}")

    dead, files = [], _instrument_files()
    for path in files:
        f = _rel(path)
        try:
            tree = ast.parse(open(path, encoding="utf-8").read())
        except SyntaxError as e:
            dead.append(f"{f} SyntaxError: {str(e)[:50]}")
            continue
        mods = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods += [(a.name, []) for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                mods.append((n.module, [a.name for a in n.names]))
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "__import__" and n.args
                  and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)):
                mods.append((n.args[0].value, []))
        for mod, wanted in mods:
            why = _import_gone(mod, wanted)
            if why:
                dead.append(f"{f} {why}")
                break
    return [Bar("связывание · вызов не связывается с сигнатурой Runtime", _few(bad), "= 0", not bad),
            Bar("связывание · прибор не импортируется", f"{_few(dead)} (из {len(files)})", "= 0", not dead)]


def _import_gone(mod: str, wanted: list) -> str:
    """Почему импорт `mod` (с именами `wanted`) не исполнится; пусто — исполнится. Прибор → прибор — по дереву
    (исполнять пробу ради её импорта значит гнать её прогон); организм — `importlib`; чужие библиотеки не судятся."""
    bare = mod[len("scripts."):] if mod.startswith("scripts.") else mod
    pp = os.path.join(SCRIPTS, bare.replace(".", os.sep) + ".py")
    if not os.path.exists(pp) and os.path.exists(os.path.join(SCRIPTS, bare.replace(".", os.sep), "__init__.py")):
        pp = os.path.join(SCRIPTS, bare.replace(".", os.sep), "__init__.py")     # пакет приборов (`checks`)
    if mod.startswith("scripts.") or os.path.exists(pp):
        if not os.path.exists(pp):
            return f"{mod}: файла нет"
        try:
            t2 = ast.parse(open(pp, encoding="utf-8").read())
        except SyntaxError as e:
            return f"{mod}: SyntaxError {str(e)[:40]}"
        have = {d.name for d in ast.walk(t2) if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        have |= {t.id for d in ast.walk(t2) if isinstance(d, ast.Assign) for tt in d.targets
                 for t in (ast.walk(tt) if isinstance(tt, (ast.Tuple, ast.List)) else [tt]) if isinstance(t, ast.Name)}
        have |= {d.target.id for d in ast.walk(t2) if isinstance(d, ast.AnnAssign) and isinstance(d.target, ast.Name)}
        have |= {a.asname or a.name.split(".")[0] for d in ast.walk(t2)
                 if isinstance(d, (ast.Import, ast.ImportFrom)) for a in d.names}
        gone = [a for a in wanted if a not in have]
        return f"{mod} не имеет {gone}" if gone else ""
    if mod.split(".")[0] not in PKGS:
        return ""
    try:
        m = importlib.import_module(mod)
    except Exception as e:
        return f"{mod}: {type(e).__name__} {str(e)[:40]}"
    gone = []
    for a in wanted:
        if hasattr(m, a):
            continue
        try:
            importlib.import_module(f"{mod}.{a}")
        except Exception:
            gone.append(a)
    return f"{mod} не имеет {gone}" if gone else ""


# ══ мёртвые имена ═══════════════════════════════════════════════════════════════════════════════════════════════════

SKIP = {"__pycache__", "worktrees", ".venv", ".venv-carla10", ".git", "media", "data",
        "metadrive-src", "node_modules", ".claude", "Carla2", "scratchpad"}
ENTRY_DECOS = {"route", "get", "post", "put", "delete", "patch", "websocket",
               "on_event", "fixture", "task", "command", "errorhandler", "before_request",
               "after_request", "teardown_request", "cli"}
CANARY = {"Runtime", "MainLoop", "Stream", "Substrate", "read_into_field"}
WORD = re.compile(r"\w+")


def _is_entry(node) -> bool:
    for d in getattr(node, "decorator_list", []):
        f = d.func if isinstance(d, ast.Call) else d
        if isinstance(f, ast.Attribute) and f.attr in ENTRY_DECOS:
            return True
        if isinstance(f, ast.Name) and f.id in ENTRY_DECOS:
            return True
    return False


def _declared_names() -> dict:
    """Функции, методы и классы организма (кроме `__dunder__` и точек входа фреймворка) → (файл, строк)."""
    out = {}
    for pkg in PKGS:
        for dirpath, dirnames, names in os.walk(os.path.join(ROOT, pkg)):
            dirnames[:] = [d for d in dirnames if d not in SKIP]
            for nm in names:
                if not nm.endswith(".py") or nm == "__init__.py":
                    continue
                p = os.path.join(dirpath, nm)
                try:
                    tree = ast.parse(open(p, encoding="utf-8").read())
                except (SyntaxError, UnicodeDecodeError, OSError):
                    continue
                for x in ast.walk(tree):
                    if not isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if _is_entry(x) or x.name.startswith("__"):
                        continue
                    out.setdefault(x.name, (_rel(p), (x.end_lineno or x.lineno) - x.lineno + 1))
    return out


def _repo_text() -> dict:
    """Весь репозиторий с корнем (`run.py`), не только `.py`."""
    out = {}
    for dirpath, dirnames, names in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP]
        for nm in names:
            if not nm.endswith((".py", ".md", ".html", ".js", ".json", ".txt", ".cfg", ".toml")):
                continue
            p = os.path.join(dirpath, nm)
            try:
                out[_rel(p)] = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
    return out


def dead_names() -> list:
    """Имя не упомянуто вне своего файла ни одним `.py/.js/.html` (док — не вызов) и не зовётся внутри своего —
    мёртвое; зовут только `scripts/` — «зовёт только проба». Упоминание `\\bимя\\b` ≡ имя есть среди слов `\\w+`
    файла (имя — сплошь словесные знаки, так что `\\b` по краям и есть граница слова)."""
    declared, text = _declared_names(), _repo_text()
    size = f"имён {len(declared)} · файлов {len(text)}"
    if len(declared) < 100 or len(text) < 100:
        return [Bar("мёртвые имена · прибор не пуст", size, "≥ 100 и ≥ 100", False)]
    words = {p: set(WORD.findall(s)) for p, s in text.items()}
    code_files = [p for p in text if p.endswith((".py", ".js", ".html"))]
    lines: dict = {}                                   # файл-владелец → [(строка, её слова)]
    dead, probe_only = [], []
    for name, (owner, loc) in declared.items():
        code = [u for u in code_files if u != owner and name in words[u]]
        inner = False
        if name in words.get(owner, ()):
            if owner not in lines:
                lines[owner] = [(ln, set(WORD.findall(ln))) for ln in text[owner].splitlines()]
            decl = re.compile(r"\s*(async\s+)?(def|class)\s+" + re.escape(name) + r"\b")
            inner = any(name in ws and not decl.match(ln) for ln, ws in lines[owner])
        if not code and not inner:
            dead.append((name, owner, loc))
        elif code and not inner and all(u.startswith("scripts/") for u in code):
            probe_only.append((name, owner, loc))
    lying = CANARY & ({d[0] for d in dead} | {d[0] for d in probe_only})
    fmt = lambda rows: _few([f"{o}:{nm} ({loc} стр.)" for nm, o, loc in rows])   # noqa: E731
    return [
        Bar("мёртвые имена · прибор не пуст", size, "≥ 100 и ≥ 100", True),
        Bar("мёртвые имена · канарейки не среди неиспользуемых", f"{sorted(lying) or 'живы'}", "живы", not lying),
        Bar("мёртвые имена · не упомянуты нигде (кандидаты, грепом)", fmt(dead), "", None),
        Bar("мёртвые имена · зовёт только проба (класс C′)", fmt(probe_only), "", None),
    ]


# ══ гниль приборов ══════════════════════════════════════════════════════════════════════════════════════════════════

def _rot(path: str) -> list:
    """→ [(имя, модуль)] реальных обращений прибора к отсутствующим атрибутам модулей организма (AST, не текст)."""
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    except SyntaxError as e:
        return [("<не разбирается>", f"строка {e.lineno}: {e.msg}")]
    ours = lambda m: m.split(".")[0] in PKGS   # noqa: E731
    alias, direct = {}, []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if ours(a.name):
                    alias[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(n, ast.ImportFrom) and n.module and ours(n.module):
            for a in n.names:
                direct.append((n.module, a.name))
    # законно отсутствующее: прибор сам кладёт атрибут · спрашивает `hasattr/getattr` · имя собрано в строке
    put = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del))}
    asked = {n.args[1].value for n in ast.walk(tree)
             if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("hasattr", "getattr")
                 and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str))}
    lits = {c.value for c in ast.walk(tree) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    skip = put | asked | {w for lit in lits for w in lit.replace("(", " ").replace(":", " ").split()}
    bad = []
    for mod, nm in direct:
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue                      # модуль не грузится — вопрос связывания, не этого
        if not hasattr(m, nm) and nm not in skip:
            try:
                importlib.import_module(f"{mod}.{nm}")        # подмодуль пакета — не атрибут, пока не импортирован
                continue
            except Exception:
                pass
            bad.append((nm, mod))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
            mod = alias[n.value.id]
            try:
                m = importlib.import_module(mod)
            except Exception:
                continue
            if not hasattr(m, n.attr) and n.attr not in skip:
                bad.append((n.attr, mod))
    return sorted(set(bad))


def probe_rot() -> list:
    files = _instrument_files()
    rot = {}
    for p in files:
        b = _rot(p)
        if b:
            rot[_rel(p)] = " · ".join(f"{m.split('.')[-1]}.{nm}" for nm, m in b)
    return [Bar("гниль приборов · зовут снесённое", f"{_few([f'{k} → {v}' for k, v in rot.items()])} (из {len(files)})",
                "= 0", not rot)]


def run(ctx) -> list:
    return wiring() + binding() + dead_names() + probe_rot()
