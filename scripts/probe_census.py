"""probe_census — ПЕРЕПИСЬ ПРИБОРОВ: что каждый спрашивает, чем судит и НЕ УСТАРЕЛ ЛИ.

## ⊙⊙ ПОЧЕМУ ЭТО ПРИБОР, А НЕ ДОКУМЕНТ

В `scripts/` больше трёхсот файлов, канонического списка нет, и 08-11 это было названо прямо:
**прибор, о котором не знают, равен отсутствующему**. Но лечить это рукописным списком нельзя —
он соврёт первым: список имён и путей стареет быстрее всего (сегодня же `city_throttle_probe`
описывал в докстринге тракт, снесённый неделю назад).
⇒ `docs/probes.md` **ГЕНЕРИРУЕТСЯ ЭТИМ ФАЙЛОМ**. Врать ему нечем: он пере-считывается.

## ⊙⊙⊙⊙ ЧЕМ МЕРИТСЯ АКТУАЛЬНОСТЬ — величина названа до замера

Не «давно не трогали» (старый прибор может быть верен) и не «мало строк». Устаревание прибора
СЛУЧАЕТСЯ ДВУМЯ СПОСОБАМИ, и оба видны в тексте:

  ⊗ **МЁРТВАЯ ССЫЛКА** — проба читает имя, которого в дереве больше НЕТ. Она не падает: `getattr`
    с умолчанием ВЕРНЁТ ЧИСЛО, и проба честно отработает на выдуманном материале. Это тот самый
    класс, что держал машину трое суток;
  ⊗ **ДАРОВАЯ ГЛУБИНА** — ездовая проба подаёт `depth=world.depth` вместо `depth=None` ⊕ правого
    глаза. Весь закон темпа читает глубину, и мир подсказывает 384 м зрения там, где честная
    стереопара даёт ~19 м. Мерено 08-12: вердикт от этого ПЕРЕВОРАЧИВАЕТСЯ.

⊕ И третья колонка — не про устаревание, а про то, прибор ли это вообще: **есть ли БАР**. Проба
без пре-регистрированного «что считать провалом» есть мнение, а не гейт.

⚠ Мера ЗАНИЖАЕТ мёртвые ссылки: имя, собранное строкой или пришедшее через `**kwargs`, не видно.
«Мертво» — вывод, «живо» — нет.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/probe_census.py
     PC_WRITE=1 — перезаписать `docs/probes.md`
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

WRITE = os.environ.get("PC_WRITE", "") == "1"
ORGANISM = ("api", "core", "process", "memory", "utils", "sensors", "adapters", "radio")
SKIP = {"__pycache__", "worktrees", ".venv", ".venv-carla10", ".git", "media", "data",
        "metadrive-src", "node_modules", ".claude", "Carla2"}
#: ⊙ Имена, которые НЕ принадлежат субстрату: методы numpy/питона на чужих объектах. Без этого
#: списка прибор объявил бы мёртвым каждый `.mean()`, то есть произвёл бы дефект из своего незнания.
_FOREIGN = {"_asdict", "_fields", "_replace", "_make", "__dict__", "__class__", "__name__",
            "__doc__", "__file__", "_name_", "__enter__", "__exit__", "__len__", "__iter__"}
#: ⊗⊗ И ПОЛЯ `ast`: прибор, разбирающий дерево, читает `node.decorator_list` — это НЕ имя субстрата.
#: Без этого списка первая редакция объявила мёртвой ссылкой `dead_name_probe.decorator_list`,
#: то есть произвела дефект из собственного незнания чужой библиотеки.
_FOREIGN |= {"decorator_list", "_fields_", "col_offset", "end_lineno", "end_col_offset",
             "_precedence", "_source", "type_comment", "type_ignores", "_exit", "_getframe"}
#: ⊙ И приборы, говорящие с ЧУЖОЙ библиотекой (CARLA живёт в своём venv и в область скана не входит):
#: у них «имени нет в дереве» значит «имя не наше», а не «имя умерло».
_FOREIGN_SCRIPTS = ("carla_",)


def _walk(top):
    for root, dirs, names in os.walk(top):
        dirs[:] = [x for x in dirs if x not in SKIP]
        for n in names:
            if n.endswith(".py"):
                yield os.path.join(root, n)


def organism_names():
    """Всё, у чего в организме есть ИМЯ: атрибуты, функции, классы, модульные константы."""
    out = set()
    for topd in ORGANISM:
        d = os.path.join(_ROOT, topd)
        if not os.path.isdir(d):
            continue
        for path in _walk(d):
            try:
                tree = ast.parse(open(path, encoding="utf-8").read())
            except Exception:
                continue
            for n in ast.walk(tree):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out.add(n.name)
                elif isinstance(n, ast.Attribute):
                    out.add(n.attr)          # где-то читается или пишется — значит имя ЖИВО
                elif isinstance(n, ast.Name):
                    out.add(n.id)
                elif isinstance(n, ast.arg):
                    out.add(n.arg)
    return out


#: ⊙⊙ ПРОЗА ПРОБЫ СТАРЕЕТ РАНЬШЕ ЕЁ КОДА, и это класс, а не мелочь. `city_throttle_probe` описывал
#: тракт `min(throttle, 2·v_open − 1)`, снесённый за неделю до того, — и мёртвых ИМЁН у него не было
#: вовсе: снесённый механизм он считал сам, а называл только в докстринге. Тот же класс, что убил
#: ложный пункт роадмапа B10 (комментарий пережил своего потребителя).
#: ⚠ И ровно тут прибор легко производит дефект: проект НАМЕРЕННО называет снесённое, чтобы сказать
#: «этого больше нет». Поэтому строка с признанием (⊗ · снесён · снят · удал · removed · был)
#: ПРОПУСКАЕТСЯ — иначе честная эпитафия читалась бы как устаревание.
_EPITAPH = re.compile(r"⊗|снес|снят|удал|removed|убра|был[оа]?\b|прежн|устар|больше нет")
_IDENT = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)`")


def stale_prose(src: str, live: set) -> list:
    """Имена, названные в ПРОЗЕ пробы и отсутствующие в дереве — без эпитафий.

    ⊗⊗ ДВА КЛАССА ЛОЖНЫХ, ПОЙМАННЫЕ ПЕРВЫМ ЖЕ ПРОГОНОМ (100 из 327 — столько настоящих не бывает):
      · **имена других ПРОБ** — `scripts/` в область скана организма не входит по построению, и
        ссылка «см. `defaulted_probe`» читалась как мёртвая. Это НАВИГАЦИЯ, а не устаревание;
      · **ручки окружения** (`DF_TRACT`, `RP_WARM`) — строки в `os.environ`, а не имена кода.
        Настоящая константа организма в `live` и так лежит, значит ЗАГЛАВНОЕ имя вне `live` —
        почти наверняка ручка.
    ⇒ оба исключены, и это не подкрутка порога: прибор не должен звать дефектом то, чем сам живёт.
    """
    # ⊗⊗ И СМОТРЕТЬ НАДО ТОЛЬКО В ДОКСТРИНГ МОДУЛЯ — ЭТО РЕШИЛО ВЕСЬ ВОПРОС. Первая редакция брала
    # всю прозу и находила 59 проб, но почти все призраки сидели в комментариях ТЕЛА, где проба
    # записывает СВОИ НАХОДКИ: «нашли `_motor_vigor`, он мёртв, сняли». Это ИСТОРИЯ, и она обязана
    # пережить свой предмет — иначе прибор наказывает за память. Устарел ВОПРОС только тогда, когда
    # несуществующее названо там, где проба объявляет, ЧТО она спрашивает.
    body = src.split('"""')
    if len(body) < 3:
        return []
    out = set()
    for ln in body[1].splitlines():
        s = ln.strip()
        if _EPITAPH.search(s):
            continue
        for m in _IDENT.finditer(s):
            nm = m.group(1)
            head, tail = nm.split(".")[0], nm.split(".")[-1]
            if head in live or tail in live:
                continue
            if tail.upper() == tail and len(tail) > 2:
                continue                      # ручка окружения, а не имя кода
            out.add(nm)
    return sorted(out)


def probe_refs(tree):
    """Имена организма, которые проба ЧИТАЕТ: строки в `getattr` ⊕ приватные атрибуты.

    ⊗⊗ ЗА ВЫЧЕТОМ ТОГО, ЧТО ПРОБА ЗАВОДИТ САМА. Первая редакция объявила мёртвой ссылкой
    `wiring_probe._cls` (его собственный атрибут) и `defaulted_probe.missing_on_purpose` —
    а последнее есть КАНАРЕЙКА пробы, имя, которого не должно быть НАМЕРЕННО. Прибор, зовущий
    чужую канарейку дефектом, наказывает ровно ту дисциплину, ради которой построен.
    """
    refs, own = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            # ⊗ `not getattr(rt, "X", None)` УТВЕРЖДАЕТ ОТСУТСТВИЕ — это канарейка, а не устаревание.
            # `consequence_grounding_probe` так проверяет, что от учителя следствия не осталось
            # таймерных лесов, и ПРОХОДИТ именно потому, что имени нет. Прибор, зовущий это
            # дефектом, наказывает ровно ту дисциплину, ради которой построен (второй раз за день).
            for w in ast.walk(n.operand):
                if (isinstance(w, ast.Call) and isinstance(w.func, ast.Name)
                        and w.func.id == "getattr" and len(w.args) > 1
                        and isinstance(w.args[1], ast.Constant)):
                    own.add(w.args[1].value)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr":
            if len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                if n.args[1].value not in _FOREIGN:
                    refs.add((n.args[1].value, n.lineno))
        elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
            # ⊗ ЗАВЕДЁННОЕ ПРОБОЙ СЧИТАЕТСЯ СВОИМ НЕЗАВИСИМО ОТ ПОДЧЁРКИВАНИЯ. Первая редакция
            # смотрела только на `_`-имена, и `object_carrier_probe.last_err` — счётчик, который
            # проба сама вешает на свою же функцию, — попал в «мёртвые ссылки».
            own.add(n.attr)
        elif (isinstance(n, ast.Attribute) and n.attr.startswith("_")
                and n.attr not in _FOREIGN and not n.attr.startswith("__")):
            # ⊙ Дандер — протокол питона, а не имя субстрата, и ни один из них не может «умереть».
            refs.add((n.attr, n.lineno))
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            own.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            own.add(n.id)
    return {(r, ln) for r, ln in refs if r not in own}


def main():
    live = organism_names()
    # ⊙ Имена ПРОБ — тоже живые имена, просто не организма: ссылка «см. `defaulted_probe`» есть
    # навигация по приборам, и звать её устареванием значит наказывать за связность.
    # ⊙ Пробы зовут друг друга и ПОЛНЫМ именем, и коротким («см. `object_vitals`» вместо
    # `object_vitals_probe`) — оба суть навигация, а не устаревание.
    _stems = {n[:-3] for n in os.listdir(_HERE) if n.endswith(".py")}
    live |= _stems | {s[:-6] for s in _stems if s.endswith("_probe")} \
        | {s.rsplit("_", 1)[0] for s in _stems if "_" in s}
    # ⊙ И ещё три класса живых имён, которых нет в скане ПО ПОСТРОЕНИЮ. Прибор, не знающий их,
    # объявляет устаревшим `except`, `IndexError` и `eye_field` — то есть язык, стандартную
    # библиотеку и собственные МОДУЛИ проекта (скан собирает имена ВНУТРИ файлов, а не сами файлы).
    import builtins
    import keyword
    live |= set(dir(builtins)) | set(keyword.kwlist) | {"Try", "npy", "md", "json", "py"}
    for topd in ORGANISM:
        d = os.path.join(_ROOT, topd)
        if os.path.isdir(d):
            live.add(topd)
            for path in _walk(d):
                live.add(os.path.basename(path)[:-3])
    rows = []
    for name in sorted(os.listdir(_HERE)):
        if not name.endswith(".py") or name.startswith("_") or name == os.path.basename(__file__):
            continue
        path = os.path.join(_HERE, name)
        try:
            src = open(path, encoding="utf-8").read()
            tree = ast.parse(src)
        except Exception:
            continue
        doc = (ast.get_docstring(tree) or "").strip()
        head = doc.splitlines()[0] if doc else "— без докстринга —"
        head = re.sub(r"^" + re.escape(name[:-3]) + r"\s*[—-]\s*", "", head).strip()

        # ⊗⊗ КАНАРЕЙКА ЧУЖОЙ ПРОБЫ — не дефект, а ДИСЦИПЛИНА: `defaulted_probe` намеренно читает
        # `missing_on_purpose`, чтобы проверить СЕБЯ. Прибор, зовущий это устареванием, наказывает
        # ровно ту практику, ради которой построен ⇒ строка с признанием вслух пропускается.
        lines = src.splitlines()

        def _declared(ln):
            lo, hi = max(0, ln - 3), min(len(lines), ln + 1)
            return any(re.search(r"канарейк|canary|нарочно|on_purpose|САМОПРОВЕР", x)
                       for x in lines[lo:hi])

        if name.startswith(_FOREIGN_SCRIPTS):
            dead = []                        # говорит с чужой библиотекой — «не наше» ≠ «умерло»
        else:
            dead = sorted({r for r, ln in probe_refs(tree) if r not in live and not _declared(ln)})
        # ⊙ БАР: слово, которым проба объявляет ПРОВАЛ. Печать «PASS» без «FAIL» баром не считается —
        # гейт, который не умеет упасть, есть отчёт.
        has_bar = bool(re.search(r"FAIL|ПЛАНКА|планка|SystemExit\(1|ГЕЙТ", src))
        # ⊙ ХАРНЕСС. Ездовая — та, что КОРМИТ СУБСТРАТ, а не просто поднимает мир: `earned_depth_probe`
        # строит мир и сверяет два канала глубины напрямую, субстрат в этом не участвует, и вопрос
        # «на чём он мерит» к ней не относится. Честный харнесс = `depth=None` ⊕ правый глаз.
        drives = "feed_video_frame" in src and ("MetaDriveWorld(" in src or "CarlaWorld(" in src)
        earned = ("depth=None" in src and "render_right" in src)
        free_depth = drives and not earned
        ghosts = [] if name.startswith(_FOREIGN_SCRIPTS) else stale_prose(src, live)
        rows.append((name[:-3], head, has_bar, drives, free_depth, dead, ghosts))

    n = len(rows)
    n_bar = sum(1 for r in rows if r[2])
    drive_rows = [r for r in rows if r[3]]
    n_free = sum(1 for r in drive_rows if r[4])
    with_dead = [r for r in rows if r[5]]
    with_ghosts = [r for r in rows if r[6]]

    print("=" * 96)
    print(f"ПЕРЕПИСЬ ПРИБОРОВ — {n} скриптов в `scripts/`")
    print("=" * 96)
    print(f"  с БАРОМ (умеет упасть)                : {n_bar:>4} / {n}   ({n_bar / max(n,1):.0%})")
    print(f"  ездовых                                : {len(drive_rows):>4}")
    print(f"  ⊗ из них на ДАРОВОЙ ГЛУБИНЕ            : {n_free:>4} / {len(drive_rows)}"
          f"   ({n_free / max(len(drive_rows),1):.0%})")
    print(f"     ⊙ это ФАКТ, а не приговор: даровая глубина губит вывод там, где меряемое зависит от\n"
          f"       ЗАКОНА ТЕМПА (`v_sight` → `v_plan` → `v_open` → педаль). Кому она безразлична —\n"
          f"       безразлична; но сказать это может только автор вопроса, а не перепись.")
    print(f"  ⊗ с МЁРТВОЙ ССЫЛКОЙ (имени нет в дереве): {len(with_dead):>4} / {n}")
    print(f"  ⊗ ПРОЗА НАЗЫВАЕТ НЕСУЩЕСТВУЮЩЕЕ         : {len(with_ghosts):>4} / {n}"
          f"   ← вопрос пробы мог уехать вместе с трактом")

    print("\n  ⊗ МЁРТВЫЕ ССЫЛКИ — проба читает то, чего нет; `getattr` вернёт умолчание МОЛЧА:")
    for nm, _h, _b, _d, _f, dead, _g in sorted(with_dead, key=lambda r: -len(r[5]))[:30]:
        print(f"    {nm:<34} {', '.join(dead[:6])}{' …' if len(dead) > 6 else ''}")
    if len(with_dead) > 30:
        print(f"    … ещё {len(with_dead) - 30}")

    print("\n  ⊗ ПРОЗА НАЗЫВАЕТ НЕСУЩЕСТВУЮЩЕЕ — КАНДИДАТЫ: вопрос мог уехать вместе с трактом,")
    print("    а могло просто переехать имя. Вердикт даёт чтение, не счёт:")
    for row in sorted(with_ghosts, key=lambda r: -len(r[6]))[:24]:
        print(f"    {row[0]:<34} {', '.join(row[6][:5])}{' …' if len(row[6]) > 5 else ''}")
    if len(with_ghosts) > 24:
        print(f"    … ещё {len(with_ghosts) - 24}")

    print("\n  ⊗ ЕЗДОВЫЕ НА ДАРОВОЙ ГЛУБИНЕ (числа стоят на подсказке мира):")
    for nm, _h, _b, _d, f, _dd, _g in drive_rows:
        if f:
            print(f"    {nm}")

    if WRITE:
        out = [f"# Приборы проекта\n",
               f"> ⚠ **ФАЙЛ ГЕНЕРИРУЕТСЯ** — `scripts/probe_census.py PC_WRITE=1`. Руками не править:\n"
               f"> список имён стареет быстрее всего, а пере-считать его стоит секунду.\n",
               f"> Колонки: **бар** — умеет ли проба УПАСТЬ · **глубина** — ездовая проба на\n"
               f"> заработанной стереопаре (`✔`) или на даровой подсказке мира (`⊗`) ·\n"
               f"> **мёртвые ссылки** — читает имя, которого в дереве нет.\n",
               f"\n**{n}** скриптов · с баром **{n_bar}** · ездовых **{len(drive_rows)}**, "
               f"из них на даровой глубине **{n_free}** · с мёртвой ссылкой **{len(with_dead)}**\n",
               "\n| прибор | вопрос | бар | глубина | мёртвые ссылки |",
               "|---|---|---|---|---|"]
        for nm, head, bar, drives, free, dead, ghosts in rows:
            d = "⊗" if free else ("✔" if drives else "—")
            out.append(f"| `{nm}` | {head[:110].replace('|', '/')} | {'✔' if bar else '—'} | {d} "
                       f"| {', '.join(dead[:4]) if dead else '—'} |")
        p = os.path.join(_ROOT, "docs", "probes.md")
        open(p, "w", encoding="utf-8").write("\n".join(out) + "\n")
        print(f"\n  записано: docs/probes.md ({len(rows)} строк таблицы)")

    print(f"\n  ГЕЙТ: ездовых на даровой глубине {n_free} · проб с мёртвой ссылкой {len(with_dead)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
