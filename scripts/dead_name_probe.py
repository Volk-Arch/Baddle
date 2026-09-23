"""МЁРТВОЕ ПУБЛИЧНОЕ ИМЯ — функция/класс верхнего уровня, не упомянутые НИГДЕ вне своего файла.

⊙⊙⊙⊙ ГЛАВНОЕ, ЧТО НАДО ЗНАТЬ ОБ ЭТОМ ПРИБОРЕ: **он даёт КАНДИДАТОВ, а не вердикт.** У меры «этого
никто не использует» нет предела способам оказаться неверной: 08-11 из 14 «мёртвых методов»
ложными были СЕМЬ. Каждую находку проверять грепом ВРУЧНУЮ перед сносом.

## ⊗ ЧЕТЫРЕ ВИДА НЕВИДИМОГО ВЫЗЫВАТЕЛЯ (все пойманы на живом коде 08-11)

  1. **CALLBACK-ССЫЛКА** — `self.graph.embedder = self._embed_node_text`: имя без скобок. Спасло
     три живых метода (`_embed_node_text` · `_stamp_substrate_context` · `_record_llm_span`);
  2. **ТОЧКА ВХОДА ФРЕЙМВОРКА** — `@bp.route("/api/chat")`: имени `api_chat` в коде нет вовсе,
     зовёт Flask. Давала ~3400 ложных строк;
  3. **`from a.b import c`** — импорт МОДУЛЯ по имени (и относительные `from .x import Y`).
     Объявляла мёртвыми 17160 строк ЖИВОГО кода: все роуты и сами миксины `Runtime`;
  4. **КОРЕНЬ РЕПОЗИТОРИЯ ВНЕ СКАНА** — точка входа `run.py` лежит рядом с `.git`, а сканировались
     ПАКЕТЫ. Из-за этого «автотик не запускает никто», тогда как `run.py:44` его запускает.

⇒ Отсюда устройство: мера идёт ПО ИМЕНИ и по ТЕКСТУ всего репозитория (любое упоминание — импорт,
атрибут, строка, докстринг, HTML/JS), а точки входа под декоратором исключаются. Как `wiring_probe`:
нижняя граница, ложных срабатываний не даёт, ложные отрицания даёт охотно.

## ЧТО ЗНАЧАТ ДВА ДИАГНОЗА

  · **МЁРТВОЕ**            — не упомянуто нигде, включая `scripts/`. Кандидат на снос;
  · **ЗОВЁТ ТОЛЬКО ПРОБА** — живёт лишь в `scripts/`. ⚠ НЕ мусор: это класс C′ «орган ждёт
    ПОТРЕБИТЕЛЯ, а не ножа» (так `_place_address` — открытый пункт B1). ⚠ Но не ВСЯКИЙ: сосед
    `where_by_things` носил тот же диагноз и оказался просто мёртвым — потребителя он ждал от
    этажа, снесённого 08-27, а сам мерился монеткой (60% против контрольных 62%). Снесён 08-30.
    Зеркало правила `wiring_probe.probe_reads`: синтаксически жив, биологически мёртв.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/dead_name_probe.py
     DN_MIN=5 — не печатать имена короче N строк
"""
from __future__ import annotations

import ast
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

MIN_LINES = int(os.environ.get("DN_MIN", "3"))
# `scratchpad` — черновики вне дерева (git их не знает): связки на сотни мегабайт делали скан часовым, а черновой скрипт
#   держал бы мёртвое имя «живым» (09-23)
SKIP = {"__pycache__", "worktrees", ".venv", ".venv-carla10", ".git", "media", "data",
        "metadrive-src", "node_modules", ".claude", "Carla2", "scratchpad"}
PKGS = ("api", "core", "process", "memory", "utils", "sensors", "adapters", "radio")
#: декоратор, по которому имя зовёт ФРЕЙМВОРК, а не код
ENTRY_DECOS = {"route", "get", "post", "put", "delete", "patch", "websocket",
               "on_event", "fixture", "task", "command", "errorhandler", "before_request",
               "after_request", "teardown_request", "cli"}
#: ⊙ имена, которые ОБЯЗАНЫ быть живыми — канарейка ловит прибор раньше, чем он соврёт
CANARY = {"Runtime", "MainLoop", "Stream", "Substrate", "read_into_field"}   # ⊙ 08-28: тик зовётся Stream


def _is_entry(node) -> bool:
    for d in getattr(node, "decorator_list", []):
        f = d.func if isinstance(d, ast.Call) else d
        if isinstance(f, ast.Attribute) and f.attr in ENTRY_DECOS:
            return True
        if isinstance(f, ast.Name) and f.id in ENTRY_DECOS:
            return True
    return False


def declared_names() -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for pkg in PKGS:
        for dirpath, dirnames, names in os.walk(os.path.join(_ROOT, pkg)):
            dirnames[:] = [d for d in dirnames if d not in SKIP]
            for n in names:
                if not n.endswith(".py") or n == "__init__.py":
                    continue
                p = os.path.join(dirpath, n)
                rel = os.path.relpath(p, _ROOT).replace(os.sep, "/")
                try:
                    tree = ast.parse(open(p, encoding="utf-8").read())
                except (SyntaxError, UnicodeDecodeError, OSError):
                    continue
                # ⊗⊗⊗ ДВЕ СЛЕПОТЫ РАЗОМ, И ОБЕ НАШЛА НЕ ЭТА ПРОБА (08-30). Прибор брал только
                #   `tree.body` — МОДУЛЬНЫЙ уровень — и пропускал `_`-имена. Значит МЕТОДЫ не
                #   проверялись ВОВСЕ: `api/runtime_sensors` есть один класс, и все его сотни
                #   методов были невидимы целиком. Так `_place_by_things_step` (246 строк, ноль
                #   вызовов с 08-27, вместе с носителем места внутри) и публичный МЕТОД
                #   `where_by_things` пролежали мёртвыми, пока прибор печатал «мёртвых 0».
                # ⊙ Шума это не даёт: правило «упомянуто внутри своего модуля» само отпускает
                #   обычный метод (`self.foo()` стои́т в том же файле), и всплывает ровно тот,
                #   кого не зовут ниоткуда. `__dunder__` пропускаются — их зовёт рантайм.
                for x in ast.walk(tree):
                    if not isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    if _is_entry(x) or x.name.startswith("__"):
                        continue
                    out.setdefault(x.name, (rel, (x.end_lineno or x.lineno) - x.lineno + 1))
    return out


def repo_text() -> dict[str, str]:
    """ВЕСЬ репозиторий, включая КОРЕНЬ (`run.py` — точка входа) и не только `.py`."""
    out: dict[str, str] = {}
    for dirpath, dirnames, names in os.walk(_ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP]
        for n in names:
            if not n.endswith((".py", ".md", ".html", ".js", ".json", ".txt", ".cfg", ".toml")):
                continue
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, _ROOT).replace(os.sep, "/")
            try:
                out[rel] = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
    return out


def main() -> int:
    declared = declared_names()
    text = repo_text()
    if len(declared) < 100 or len(text) < 100:
        print(f"⚠ ПРИБОР ПУСТ: имён {len(declared)}, файлов {len(text)} — отказ разбора")
        return 1

    dead: list[tuple[str, str, int]] = []
    probe_only: list[tuple[str, str, int]] = []
    for name, (owner, loc) in declared.items():
        pat = re.compile(r"\b" + re.escape(name) + r"\b")
        users = [p for p, s in text.items() if p != owner and pat.search(s)]
        #: ⊗ ПЯТЫЙ ВИД НЕВИДИМОГО ВЫЗЫВАТЕЛЯ — ВНУТРИМОДУЛЬНЫЙ (08-11). Мера «упомянуто вне своего
        #: файла» объявила мёртвыми ШЕСТЬ из семи функций `hrv_metrics`, а их зовёт `calculate_hrv_
        #: metrics` СТРОКОЙ НИЖЕ в том же файле. Публичное имя, не экспортируемое наружу, — не труп.
        #: ⇒ своё тело тоже считается, кроме самой строки объявления.
        own = text.get(owner, "")
        inner = [ln for ln in own.splitlines()
                 if pat.search(ln) and not re.match(r"\s*(async\s+)?(def|class)\s+" + re.escape(name) + r"\b", ln)]
        #: ⊗⊗ ПРИБОР ОСЛЕП ОТ СОБСТВЕННОГО ОТЧЁТА (08-11). Записав семь имён класса C′ в
        #: `planning/roadmap.md`, я сделал их «использованными»: `.md` считался потребителем, и
        #: класс C′ обнулился на следующем же прогоне. **Упоминание в доке — не вызов.** Код и
        #: текст разделены: `.md` даёт отдельный диагноз, а не право считаться живым.
        code = [u for u in users if u.endswith((".py", ".js", ".html"))]
        if not code and not inner:
            dead.append((name, owner, loc))
        elif not code and inner:
            continue                      # живёт внутри своего модуля — законно
        elif code and all(u.startswith("scripts/") for u in code) and not inner:
            probe_only.append((name, owner, loc))

    bad = CANARY & ({d[0] for d in dead} | {d[0] for d in probe_only})
    if bad:
        print(f"⚠ ПРИБОР ВРЁТ — канарейки среди неиспользуемых: {sorted(bad)}")
        return 1

    print(f"имён просмотрено {len(declared)} · файлов репозитория {len(text)}")
    for tag, rows, note in (
        ("⊗ МЁРТВЫЕ — не упомянуты НИГДЕ (кандидаты на снос, ПРОВЕРИТЬ ГРЕПОМ)", dead, ""),
        ("⊙ ЗОВЁТ ТОЛЬКО ПРОБА — класс C′: ждёт потребителя, а НЕ ножа", probe_only,
         "снимать нельзя без отдельного вердикта"),
    ):
        shown = [r for r in rows if r[2] >= MIN_LINES]
        print(f"\n{tag}")
        print(f"  всего {len(rows)} · строк {sum(r[2] for r in rows)}"
              f"{' · ' + note if note else ''}")
        by_mod: dict[str, list] = {}
        for name, owner, loc in shown:
            by_mod.setdefault(owner, []).append((name, loc))
        for owner, items in sorted(by_mod.items(), key=lambda kv: -sum(i[1] for i in kv[1]))[:16]:
            names = " · ".join(n for n, _ in sorted(items, key=lambda i: -i[1]))
            print(f"    {owner:<38}{sum(i[1] for i in items):>5}  {names[:64]}")
    print("\n⊙ Прибор даёт КАНДИДАТОВ, а не вердикт: 08-11 из 14 «мёртвых» ложными были СЕМЬ.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
