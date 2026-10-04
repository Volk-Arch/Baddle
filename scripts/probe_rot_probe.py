"""probe_rot — ПРОБЫ, ССЫЛАЮЩИЕСЯ НА СНЕСЁННОЕ. Зеркало `wiring_probe`, только для приборов.

⊗⊗⊗⊗ ПОВОД. 08-16 снесены `_depth_segments` · `solve_field` · `march_field` · `MASS_COST` ·
`escape_dir`, 08-17 — `phi_image` и `beam_col`. Пробы, которые их зовут, падают НА СТАРТЕ, и вот чем
это хуже обычной поломки: **отсутствие пробы в зелёном наборе невидимо**. Она не краснеет — её просто
никто не гоняет, и дом считает, что вопрос закрыт, тогда как судья мёртв. Мерено: `gaze_grain_probe`
умирал на `_pv._depth_segments` и обнаружился только потому, что я тронул в нём другую строку.

## ЧЕМ ОТЛИЧАЕТСЯ ОТ ГРЕПА

⚠⚠ **УПОМИНАНИЕ В ДОКЕ НЕ ЕСТЬ ВЫЗОВ** — правило дома, и грепом его не соблюсти: половина
совпадений живёт в докстрингах «⊗ снесено 08-16», то есть в ЗАПИСЯХ О ЗАКРЫТОМ, которые обязаны там
стоять. Поэтому имена берутся из AST (только реальные обращения), а комментарии и строки не смотрятся.

## И СПИСОК СНЕСЁННОГО НЕ ПИШЕТСЯ РУКАМИ

⊙⊙ Он ВЫВОДИТСЯ: для каждого обращения `модуль.имя` спрашивается сам модуль (`hasattr`). Список,
записанный руками, устарел бы вместе с кодом — ровно тем же способом, каким устарели пробы.
⊙ Поэтому гейт переживает любой будущий снос и не требует, чтобы о нём помнили.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/probe_rot_probe.py
"""
import ast
import importlib
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

#: пакеты проекта — у чужих библиотек спрашивать нечего
_OURS = ("api", "house", "vision", "hearing", "body", "memory", "chem", "speech", "world")


def _project_module(name: str) -> bool:
    return name.split(".")[0] in _OURS


def _scan(path: str):
    """→ [(имя, модуль)] реальных обращений к отсутствующим атрибутам наших модулей."""
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    except SyntaxError as e:
        return [("<не разбирается>", f"строка {e.lineno}: {e.msg}")]
    alias: dict = {}          # локальное имя → модуль
    direct: list = []         # (модуль, имя) из `from X import y`
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if _project_module(a.name):
                    alias[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(n, ast.ImportFrom) and n.module and _project_module(n.module):
            for a in n.names:
                direct.append((n.module, a.name))
    # ⊗⊗⊗⊗ ДВА ЗАКОННЫХ СПОСОБА ОБРАЩАТЬСЯ К ТОМУ, ЧЕГО В МОДУЛЕ НЕТ, И БЕЗ НИХ ГЕЙТ КРИЧИТ ВОЛКА.
    # Поймано на себе: проба назвала `swallowed_probe` и `goal_clamp_probe`, которые ОБА исправны.
    #   ① проба САМА кладёт атрибут в модуль (`vid._swallow_selftest = …`, монкипатч зажима) —
    #      «нет в модуле» тут значит «ещё не положила», а не «зовёт снесённое»;
    #   ② проба СПРАШИВАЕТ наличие (`hasattr`) — это и есть проверка, а не обращение.
    # ⇒ обе формы вычитаются. Прибор, который не может ответить на свой вопрос, не судит ничего.
    _set = {n.attr for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del))}
    _asked = {n.args[1].value for n in ast.walk(tree)
              if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                  and n.func.id in ("hasattr", "getattr") and len(n.args) >= 2
                  and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str))}
    # ③ имя, СОБРАННОЕ В СТРОКЕ и установленное динамически (`exec` сгенерированного кода) —
    #    `swallowed_probe` так и ставит свой зажим-канарейку. Проба пишет его САМА.
    _lit = {c.value for c in ast.walk(tree)
            if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    _skip = _set | _asked | {nm for nm in (_set | _asked) if nm} | {
        w for lit in _lit for w in lit.replace("(", " ").replace(":", " ").split()}
    bad = []
    for mod, nm in direct:
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue          # ⊙ модуль не грузится — это ДРУГОЙ класс, и не этой пробы вопрос
        # ④ ПОДМОДУЛЬ У ПАКЕТА НЕ ЕСТЬ АТРИБУТ, ПОКА НЕ ИМПОРТИРОВАН — `hasattr(process, 'x')`
        #    лжёт про `from process import x`. Спрашивается ИМПОРТИРУЕМОСТЬ, а не атрибут.
        if not hasattr(m, nm) and nm not in _skip:
            try:
                importlib.import_module(f"{mod}.{nm}")
                continue
            except Exception:
                pass
            bad.append((nm, mod))
    # обращения вида `alias.attr` — только настоящие, из AST, а не из текста
    for n in ast.walk(tree):
        if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                and n.value.id in alias):
            mod = alias[n.value.id]
            try:
                m = importlib.import_module(mod)
            except Exception:
                continue
            if not hasattr(m, n.attr) and n.attr not in _skip:
                bad.append((n.attr, mod))
    return sorted(set(bad))


def main() -> int:
    rot = {}
    for fn in sorted(os.listdir(_HERE)):
        if not fn.endswith(".py") or fn == os.path.basename(__file__):
            continue
        b = _scan(os.path.join(_HERE, fn))
        if b:
            rot[fn] = b
    print()
    print(f"probe_rot · просмотрено проб: {len(os.listdir(_HERE))} · с мёртвыми ссылками: {len(rot)}")
    print()
    if not rot:
        print("⊙ НИ ОДНА ПРОБА НЕ ЗОВЁТ СНЕСЁННОГО.")
        return 0
    print("⊗ ЗОВУТ ТО, ЧЕГО НЕТ (падают НА СТАРТЕ, и это невидимо — они не краснеют, их не гоняют):")
    for fn, b in rot.items():
        print(f"    {fn:<38} {' · '.join(f'{m.split(chr(46))[-1]}.{n}' for n, m in b)}")
    print()
    print("⊗ **FAIL** — каждая такая проба есть СУДЬЯ, которого нет, при вопросе, который числится")
    print("  закрытым. Лечится либо переводом на живой орган, либо сносом вместе с её вопросом —")
    print("  но не молчанием: молчащий судья хуже отсутствующего.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
