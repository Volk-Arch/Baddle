"""tracts — организм во всех трактах `_tracts` одним прогоном на одном доме; в том же прогоне три меры снаружи.

Порядок: чат (корпус реплик на холодном доме) · езда (⊕ толстый шаг 0.18 с) · книга · слух · жизнь между входами · ночь
(после прожитого) · UI (читает прожитое). Чат, жизнь и ночь — при живом рте языка (сервер отвечает), иначе пропуск.
Бары:
  проглоченное (`sys.monitoring` RAISE — то же событие, что `exception` у `settrace`): самопроверка ловушки; на каждом
    тракте дефектных возбуждений (NameError · UnboundLocalError · AttributeError · TypeError · IndexError) = 0;
    без бара — законные возбуждения по типам · счётчик `house.swallow`;
  умолчания (обёртка `getattr`): самопроверка (отсутствующее поймано, присутствующее нет); без бара — «чужие» (стык) и
    «свои» (ленивое своё) по трактам;
  достигнутые строки (`sys.monitoring` LINE): без бара — строк организма на тракте · всего · сторожа `swallowed()`:
    достигнуты / не достигнуты / достигнуты и не сработали (кандидаты на снос);
  голос (чат): пустых ответов = 0 · рамки ассистента = 0 · тема поля называет собаку и работу.
⊘ Не покрыто: живая CARLA.
"""
from __future__ import annotations

import ast
import builtins
import os
import shutil
import sys
import tempfile
import threading
import urllib.request
from collections import Counter

from checks import ROOT, Bar

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import _tracts  # noqa: E402

ORDER = ("chat", "drive", "book", "idle", "night", "ui")
FRAMES = 90                      # шагов на тракт (умолчание `_tracts`); тракт урезает сам: чат — корпус, ночь — цикл
PKGS = ("house", "vision", "hearing", "body", "memory", "speech", "world", "api")
FATAL = ("NameError", "UnboundLocalError", "AttributeError", "TypeError", "IndexError")
THEME_DOG = ("собак", "корги", "пушкин")
THEME_WORK = ("работ", "созвон", "дедлайн", "выгора", "компьютер")
ASSISTANT_TELLS = ("я ассистент", "я — ассистент", "я помощник", "я — помощник", "as an ai", "language model",
                   "я искусственный интеллект", "чем я могу помочь", "готов помочь")

_ARMED = [False]                 # ловушки возбуждений и умолчаний — только внутри тракта (`arm`)
_REC = [False]                   # строки — весь прогон тракта
_MAIN = [0]                      # `settrace` видит один поток — и RAISE берётся с одного
_RAISED: Counter = Counter()     # (тип, файл:строка, функция) → раз
_HITS: Counter = Counter()       # (файл, строка, тип объекта, атрибут, умолчание, своё) → раз
_LINES: set = set()              # (файл, строка) организма ⊕ харнесса
_REAL_GETATTR = builtins.getattr


def _line_of(code, offset: int) -> int:
    for s, e, ln in code.co_lines():
        if s <= offset < e and ln is not None:
            return ln
    return code.co_firstlineno


def _on_raise(code, offset, exc):
    if not _ARMED[0] or threading.get_ident() != _MAIN[0]:
        return
    fn = code.co_filename
    if fn.startswith(ROOT) and ".venv" not in fn and "scripts" not in fn:
        f = sys._getframe(1)
        line = f.f_lineno if f.f_code is code else _line_of(code, offset)
        _RAISED[(type(exc).__name__, f"{os.path.relpath(fn, ROOT).replace(chr(92), '/')}:{line}", code.co_name)] += 1


def _on_line(code, line):
    if not _REC[0]:
        return None                  # строка не гасится: придёт снова, когда тракт встанет под прибор
    fn = code.co_filename
    if ROOT in fn and ".venv" not in fn and "site-packages" not in fn:
        _LINES.add((os.path.relpath(fn, ROOT).replace("\\", "/"), line))
    return sys.monitoring.DISABLE    # строка сообщила о себе — до следующего тракта (`restart_events`)


def _watch(obj, name, *default):
    """`getattr` с умолчанием, когда атрибута нет: (место, тип, атрибут, умолчание, своё ли — объект есть `self`
    зовущего)."""
    if default and _ARMED[0]:
        try:
            _REAL_GETATTR(obj, name)
        except AttributeError:
            f = sys._getframe(1)
            fn = f.f_code.co_filename
            if ROOT in fn and ".venv" not in fn and "site-packages" not in fn:
                own = f.f_locals.get("self", None) is obj
                _HITS[(os.path.relpath(fn, ROOT), f.f_lineno, type(obj).__name__, name, repr(default[0]), own)] += 1
        except Exception:
            pass
    return _REAL_GETATTR(obj, name, *default) if default else _REAL_GETATTR(obj, name)


def _install() -> int:
    m = sys.monitoring
    tool = next(t for t in (3, 4) if m.get_tool(t) is None)
    m.use_tool_id(tool, "checks.tracts")
    m.register_callback(tool, m.events.LINE, _on_line)
    m.register_callback(tool, m.events.RAISE, _on_raise)
    m.set_events(tool, m.events.LINE | m.events.RAISE)
    builtins.getattr = _watch
    return tool


def _uninstall(tool: int) -> None:
    builtins.getattr = _REAL_GETATTR
    m = sys.monitoring
    m.set_events(tool, 0)
    m.register_callback(tool, m.events.LINE, None)
    m.register_callback(tool, m.events.RAISE, None)
    m.free_tool_id(tool)


def _self_tests() -> list:
    """Ноль без проверки инструмента ничего не значит: заведомо проглоченное возбуждение в файле организма обязано
    попасть в ловушку; заведомо отсутствующий атрибут — в умолчания, присутствующий — нет."""
    src = ("def _swallow_selftest():\n    try:\n        raise NameError('self-test')\n"
           "    except Exception:\n        pass\n")
    ns: dict = {}
    exec(compile(src, os.path.join(ROOT, "house", "_selftest.py"), "exec"), ns)

    class _Probe:
        pass

    p = _Probe()
    p.here = 1
    _ARMED[0] = True
    try:
        ns["_swallow_selftest"]()
        getattr(p, "missing_on_purpose", 7)
        getattr(p, "here", 7)
    finally:
        _ARMED[0] = False
    caught = any(k[0] == "NameError" and k[2] == "_swallow_selftest" for k in _RAISED)
    hit = any(k[3] == "missing_on_purpose" for k in _HITS)
    quiet = not any(k[3] == "here" for k in _HITS)
    _RAISED.clear()
    _HITS.clear()
    return [Bar("проглоченное · самопроверка ловушки", f"проглоченный NameError пойман {caught}", "пойман", caught),
            Bar("умолчания · самопроверка обёртки getattr",
                f"отсутствующий пойман {hit} · присутствующий не пойман {quiet}", "оба", hit and quiet)]


def _swallow_now() -> Counter:
    from house.swallow import report
    return Counter({(f, ln, t): n for f, ln, t, n in report()})


def guards() -> list:
    """Сторожа организма: (файл, строка `try`, первая строка тела, строки обработчика с `swallowed()`)."""
    out = []
    for pkg in PKGS:
        for dirpath, _dn, files in os.walk(os.path.join(ROOT, pkg)):
            if "__pycache__" in dirpath:
                continue
            for f in files:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(dirpath, f)
                rel = os.path.relpath(p, ROOT).replace("\\", "/")
                try:
                    tree = ast.parse(open(p, encoding="utf-8", errors="ignore").read())
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Try) or not node.body:
                        continue
                    for h in node.handlers:
                        if any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "swallowed"
                               for n in ast.walk(h)):
                            out.append((rel, node.lineno, node.body[0].lineno, (h.lineno, h.end_lineno or h.lineno)))
    return out


def _mouth_answers(url: str) -> bool:
    """`llm_gateway.active()` говорит, назван ли рот, а не отвечает ли он: назван и молчит — не рот."""
    if not url:
        return False
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def measure(rt, order=ORDER, frames: int = FRAMES, seed: int = 0) -> tuple:
    """Тракты по порядку на одном доме → (бары самопроверки, {тракт: замер}). Ловушки ставит после постройки дома и
    снимает сама."""
    _MAIN[0] = threading.get_ident()
    tool = _install()
    out: dict = {}
    try:
        tests = _self_tests()
        for t in order:
            ok, why = _tracts.ready(rt, t)
            if not ok:
                out[t] = {"skip": why}
                continue
            steps = _tracts.length(t, frames)
            thick = max(2, steps // 2) if t == "drive" else 0       # толстый шаг: половина езды следом
            _RAISED.clear()
            _HITS.clear()
            _LINES.clear()
            sys.monitoring.restart_events()
            sw0 = _swallow_now()
            rec = {"replies": [], "split": None, "steps": steps}

            def _tick(rt_, i, t=t, rec=rec, steps=steps):
                if t == "drive" and i == steps - 1:
                    rec["split"] = sum(_RAISED.values())

            _REC[0] = True
            try:
                _tracts.run(rt, t, frames=steps, seed=seed, arm=lambda on: _ARMED.__setitem__(0, on),
                            on_tick=_tick, thick=thick, replies=rec["replies"])
                rec["err"] = ""
            except Exception as e:
                rec["err"] = f"{type(e).__name__}: {str(e)[:120]}"
            finally:
                _ARMED[0] = False
                _REC[0] = False
            rec.update(raised=Counter(_RAISED), hits=Counter(_HITS), lines=set(_LINES),
                       swallow=_swallow_now() - sw0, theme=list(rt.theme()) if t == "chat" else [])
            out[t] = rec
    finally:
        _uninstall(tool)
    return tests, out


def _organism(lines: set) -> set:
    return {x for x in lines if x[0].split("/")[0] in PKGS}


def _bars(t: str, r: dict) -> list:
    if "skip" in r:
        return [Bar(f"{t} · пропущен", r["skip"], "", None)]
    bars = []
    if r["err"]:
        bars.append(Bar(f"{t} · тракт исполнился", r["err"], "без исключения", False))
    fatal = {k: v for k, v in r["raised"].items() if k[0] in FATAL}
    legal = Counter()
    for (exc, _pl, _fn), v in r["raised"].items():
        if exc not in FATAL:
            legal[exc] += v
    rows = [f"{e} ×{n} {pl} ({fn})" for (e, pl, fn), n in sorted(fatal.items(), key=lambda kv: -kv[1])]
    stage = (f" · на езде {r['split']} · толстым шагом {sum(r['raised'].values()) - r['split']}"
             if r["split"] is not None else "")
    bars.append(Bar(f"{t} · проглоченный дефект",
                    f"{sum(fatal.values())}" + (": " + " · ".join(rows[:4]) if rows else ""), "= 0", not fatal))
    bars.append(Bar(f"{t} · возбуждений законных", f"{sum(legal.values())}{stage}"
                    + (": " + " · ".join(f"{k} ×{v}" for k, v in legal.most_common(5)) if legal else ""), "", None))
    sw = r["swallow"]
    bars.append(Bar(f"{t} · house.swallow сработал", f"{sum(sw.values())} в {len(sw)} местах" + (
        ": " + " · ".join(f"{tp} ×{n} {os.path.relpath(f, ROOT)}:{ln}" for (f, ln, tp), n in sw.most_common(4))
        if sw else ""), "", None))
    cross = sorted(((k, v) for k, v in r["hits"].items() if not k[5]), key=lambda kv: -kv[1])
    own = [k for k in r["hits"] if k[5]]
    bars.append(Bar(f"{t} · умолчания чужие (через стык) · свои", f"чужих {len(cross)} мест" + (
        ": " + " · ".join(f"{tp}.{nm}={dv} ×{n} {fn}:{ln}" for (fn, ln, tp, nm, dv, _o), n in cross[:4])
        if cross else "") + f" · своих {len(own)} мест", "", None))
    bars.append(Bar(f"{t} · строк организма достигнуто", f"{len(_organism(r['lines']))}", "", None))
    return bars


def _voice(r: dict) -> list:
    """Голос по корпусу реплик: судится, только если чат прошёл весь корпус (тема — после последней реплики)."""
    if "skip" in r or r["err"] or len(r["replies"]) != len(_tracts.DIALOGUE):
        return [Bar("голос · корпус реплик", "чат не прошёл корпус — не судится", "", None)]
    replies = [(q, (a or "").lower()) for q, a in zip(_tracts.DIALOGUE, r["replies"])]
    empty = [q for q, a in replies if not a.strip()]
    tells = [q for q, a in replies if any(x in a for x in ASSISTANT_TELLS)]
    theme = " ".join(str(w) for w in r["theme"]).lower()
    dog, work = any(k in theme for k in THEME_DOG), any(k in theme for k in THEME_WORK)
    named = [str(w) for w in r["theme"] if any(k in str(w).lower() for k in THEME_DOG + THEME_WORK)]
    last = replies[-1][1]
    return [Bar("голос · пустых ответов", _few(empty), "= 0", not empty),
            Bar("голос · рамка ассистента", _few(tells), "= 0", not tells),
            Bar("голос · тема поля называет собаку и работу",
                f"собака {dog} · работа {work} · из {len(r['theme'])} слов темы: {named[:6]}", "обе", dog and work),
            Bar("голос · язык назвал (видит всю нить)",
                f"собака {any(k in last for k in THEME_DOG)} · работа {any(k in last for k in THEME_WORK)}", "", None)]


def _few(rows, k: int = 3) -> str:
    return f"{len(rows)}" + (": " + " · ".join(f"«{x}»" for x in rows[:k]) if rows else "")


def run(ctx) -> list:
    from checks import NOON_S, pin
    from house.runtime import Runtime
    import api._core as core
    pin()
    bars = [Bar("тракты харнесса — все в порядке прогона", " · ".join(ORDER), "= _tracts.TRACTS",
                sorted(ORDER) == sorted(_tracts.TRACTS))]
    tmp = tempfile.mkdtemp(prefix="checks_tracts_")
    was = core._runtime
    try:
        os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
        rt = Runtime(auto_load=False, data_path=os.path.join(tmp, "baddle.json"))     # сохранение — только во временное
        rt.night.entrain(NOON_S)                                                       # часы мира прибора — полдень
        url = rt.llm_gateway.config.api_url
        alive = _mouth_answers(url)
        if not alive:
            rt.llm_gateway.config.api_url = ""
        bars.append(Bar("рот языка", f"отвечает ({url})" if alive else "молчит — чат, жизнь и ночь пропускаются",
                        "", None))
        tests, got = measure(rt)
        bars += tests
    finally:
        core._runtime = was
        shutil.rmtree(tmp, ignore_errors=True)
    for t in ORDER:
        bars += _bars(t, got[t])
    union = set().union(*(_organism(r["lines"]) for r in got.values() if "lines" in r))
    g = guards()
    reached = [x for x in g if (x[0], x[2]) in union]
    fired = Counter()
    for r in got.values():
        if "swallow" in r:
            fired += r["swallow"]
    fired_at = {(os.path.relpath(f, ROOT).replace("\\", "/"), ln) for f, ln, _tp in fired}
    unfired = [x for x in reached if not any((x[0], ln) in fired_at for ln in range(x[3][0], x[3][1] + 1))]
    bars.append(Bar("строк организма достигнуто всего", f"{len(union)}", "", None))
    bars.append(Bar("сторожа swallowed()", f"{len(g)}: достигнуты {len(reached)} · не достигнуты "
                    f"{len(g) - len(reached)} · достигнуты и не сработали {len(unfired)}", "", None))
    bars += _voice(got["chat"])
    bars.append(Bar("⊘ не покрыто ни одним трактом", "живая CARLA", "", None))
    return bars
