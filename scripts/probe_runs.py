"""probe_runs — А ЗАПУСКАЕТСЯ ЛИ ПРОБА ВООБЩЕ.

## ⊙⊙⊙⊙ ПОЧЕМУ ЭТА МЕРА СИЛЬНЕЕ ВСЕХ ТЕКСТОВЫХ

`probe_census` научился видеть устаревание В ТЕКСТЕ: мёртвая ссылка · даровая глубина. Третий
текстовый сигнал («докстринг называет несуществующее») был построен, сужен пять раз и СНЯТ — точность
1 из 22. И всё это время рядом лежал прямой вопрос, которого никто не задавал.

`vigor_probe` падал с `float() ... not 'ActionLogEntry'` — то есть НЕ ЗАПУСКАЛСЯ ВОВСЕ, — и ни один
текстовый сигнал его не видел: мёртвых имён нет, проза свежая, глубина честная. Источник он читал
верный (`_vigor_hist`, исправлено 08-01), а ПОЛЕ записи — нет. Такое видно только прогоном.

## ⊙⊙ ВЕЛИЧИНА — НЕ «КОД ВОЗВРАТА», А ГДЕ ОБРЫВАЕТСЯ ТРАССИРОВКА

Ненулевой выход сам по себе НЕ значит поломку: половина проб — гейты, и красный гейт возвращает 1,
исполнив свою работу безупречно. Различает не код, а СОДЕРЖИМОЕ:

  ✔ РАБОТАЕТ        — отработала до конца;
  ⊗ СЛОМАНА         — трассировка обрывается в ЕЁ СОБСТВЕННОМ коде (`scripts/`). Это корпус, а не
                      прибор: она не меряет ничего, и ноль от неё ничего не значит;
  ⚠ ПАДАЕТ В ОРГАНИЗМЕ — трассировка уходит в `api/core/process/…`. Вердикт тут НЕ ПРО ПРОБУ: либо
                      она нашла настоящее, либо сломан субстрат. Читать глазами, оба исхода важны;
  ⊘ НЕ ОБЕСПЕЧЕНА   — ей не хватает мира: нет рта · нет CARLA (другой venv) · нет бандла. Это
                      честный отказ, а не устаревание;
  ⏱ НЕ УСПЕЛА       — не уложилась в бюджет. НЕ вердикт: длинная проба бывает исправной.

⚠ Мера ЗАНИЖАЕТ поломки: проба, глотающая своё исключение, отработает «успешно» и останется корпусом.
«Сломана» — вывод, «работает» — нет.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/probe_runs.py
     PR_TIMEOUT=60 · PR_ONLY=подстрока · PR_JOBS=4 (параллельно)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

TIMEOUT = int(os.environ.get("PR_TIMEOUT", "60"))
ONLY = os.environ.get("PR_ONLY", "")
JOBS = int(os.environ.get("PR_JOBS", "4"))
PY = os.path.join(_ROOT, ".venv", "Scripts", "python.exe")

#: ⊙ БЮДЖЕТЫ, ЧТОБЫ ПРОБА ПОКАЗАЛА СЕБЯ, А НЕ ОТРАБОТАЛА ЦЕЛИКОМ. Вопрос — «жив ли тракт пробы», и
#: на него отвечают первые кадры. Ручки взяты те, что пробы объявляют сами; кто их не знает, тот
#: пойдёт своим полным ходом и упрётся в бюджет времени (это отдельный класс, не поломка).
_BUDGET = {"DF_TICKS": "2", "RP_FRAMES": "6", "SC_FRAMES": "24", "SC_LIVE": "0",
           "CT_FRAMES": "24", "PC_WRITE": "", "PYTHONIOENCODING": "utf-8"}
#: ⊘ Чего может не хватать МИРУ, а не пробе. Узнаётся по её же словам или по чужому импорту.
_UNSUPPLIED = re.compile(
    r"РОТ НЕ ОБЪЯВЛЕН|ГРАФ ПУСТ|ЖДЁТ ОРГАНА|lms load|No module named 'carla'|No module named 'metadrive'"
    r"|ModuleNotFoundError: No module named '(?!api|core|process|adapters|memory|utils|sensors)"
    r"|EmbedderUnavailable|ХАРНЕСС РАЗОШЁЛСЯ|Connection refused|WinError 10061")
_ORGANISM = ("api" + os.sep, "core" + os.sep, "process" + os.sep, "adapters" + os.sep,
             "memory" + os.sep, "utils" + os.sep, "sensors" + os.sep, "radio" + os.sep)


def _classify(rc: int, err: str, timed_out: bool) -> tuple:
    if timed_out:
        return "⏱", "не успела"
    if "Traceback (most recent call last)" not in err:
        # ⊗⊗ СНАЧАЛА — ОШИБКА РАЗБОРА, И ОНА НЕ ДАЁТ ТРАССИРОВКИ. Питон печатает `SyntaxError` /
        # `IndentationError` главного файла БЕЗ слова `Traceback`, поэтому первая редакция звала
        # НЕРАЗБИРАЕМУЮ пробу «красным гейтом» — то есть ставила ей вердикт там, где она не
        # исполнилась ни на строку. Поймано на пяти пробах разом: снос мёртвого присвоения
        # осиротил их `__init__`, все пять перестали разбираться, и прибор этого НЕ УВИДЕЛ.
        if re.search(r"^(?:\w*(?:Syntax|Indentation|Tab)Error):", err, re.M):
            return "⊗", "СЛОМАНА"
        # ⊙ Трассировки нет — значит проба ЗАВЕРШИЛАСЬ САМА. Ненулевой код тут есть ВЕРДИКТ гейта
        # («планка не взята»), а не падение; путать их значило бы звать красный гейт поломкой.
        if _UNSUPPLIED.search(err):
            return "⊘", "не обеспечена"
        return ("✔", "работает") if rc == 0 else ("▲", "красный гейт")
    if _UNSUPPLIED.search(err):
        return "⊘", "не обеспечена"
    # ⊙⊙ ГДЕ ОБРЫВАЕТСЯ — ТАМ И ВИНОВАТЫЙ. Берём ПОСЛЕДНИЙ кадр трассировки: он и есть место падения.
    frames = re.findall(r'File "([^"]+)"', err)
    last = frames[-1] if frames else ""
    if any(seg in last for seg in _ORGANISM):
        return "⚠", "падает в организме"
    if _HERE in last or "scripts" + os.sep in last:
        return "⊗", "СЛОМАНА"
    return "⚠", "падает в организме"


def _run(path: str) -> tuple:
    env = dict(os.environ)
    env.update({k: v for k, v in _BUDGET.items() if v})
    timed = False
    try:
        p = subprocess.run([PY, path], cwd=_ROOT, env=env, timeout=TIMEOUT,
                           capture_output=True)
        rc, err = p.returncode, (p.stderr or b"").decode("utf-8", "replace")
        err += (p.stdout or b"").decode("utf-8", "replace")[-4000:]
    except subprocess.TimeoutExpired:
        rc, err, timed = -1, "", True
    mark, name = _classify(rc, err, timed)
    tail = ""
    if mark in ("⊗", "⚠"):
        # ⊙ Хвостом берётся строка ИСКЛЮЧЕНИЯ, а не последняя строка вывода: у говорливой пробы
        # хвост вывода — её собственная рамка, и причина падения в отчёт не попадала вовсе.
        m = re.findall(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Warning)\b.*)$",
                       err, re.M)
        if m:
            tail = m[-1].strip()[:110]
        else:
            lines = [x.strip() for x in err.splitlines() if x.strip()]
            tail = lines[-1][:110] if lines else ""
    return os.path.basename(path)[:-3], mark, name, tail


def _selftest() -> bool:
    """⊗⊗⊗⊗ БЕЗ ЭТОГО ОТВЕТ НИЧЕГО НЕ ЗНАЧИТ. Четыре подставных случая, вердикт по каждому известен
    заранее: падение в СВОЁМ коде · НЕРАЗБИРАЕМЫЙ файл · чистый ненулевой выход (красный гейт) ·
    чистый ноль. Прибор, путающий гейт с поломкой, объявит корпусами половину проекта.

    ⊗ Четвёртый случай добавлен по факту: ошибка разбора печатается БЕЗ слова `Traceback`, и первая
    редакция звала неразбираемую пробу «красным гейтом» — то есть ставила вердикт файлу, который не
    исполнился ни на строку. Канарейка на это и стои́т."""
    import tempfile
    cases = [("raise TypeError('canary')", "⊗"), ("def broken(:", "⊗"),
             ("raise SystemExit(1)", "▲"), ("pass", "✔")]
    ok = True
    for src, want in cases:
        with tempfile.NamedTemporaryFile("w", suffix="_canary.py", dir=_HERE,
                                         delete=False, encoding="utf-8") as fh:
            fh.write(src + "\n")
            p = fh.name
        try:
            got = _run(p)[1]
        finally:
            os.unlink(p)
        print(f"   {'✔' if got == want else '✘'} {src:<26} ждали «{want}», вышло «{got}»")
        ok &= got == want
    return ok


def main():
    names = sorted(n for n in os.listdir(_HERE)
                   if n.endswith(".py") and not n.startswith("_")
                   and n != os.path.basename(__file__) and (not ONLY or ONLY in n))
    print("⊗⊗ САМОПРОВЕРКА — гейт и поломка обязаны различаться:")
    if not _selftest():
        raise SystemExit("КАНАРЕЙКА УПАЛА — прибор не отличает красный гейт от падения")

    print(f"\nпрогон {len(names)} проб · бюджет {TIMEOUT} с · {JOBS} параллельно…", flush=True)
    with ThreadPoolExecutor(max_workers=JOBS) as ex:
        rows = list(ex.map(_run, (os.path.join(_HERE, n) for n in names)))

    order = ["⊗", "⚠", "⊘", "⏱", "▲", "✔"]
    from collections import Counter
    c = Counter(r[1] for r in rows)
    print("\n" + "=" * 92)
    print(f"ЗАПУСКАЕМОСТЬ — {len(rows)} проб")
    print("=" * 92)
    label = {"⊗": "СЛОМАНА (падает в своём коде)", "⚠": "падает в ОРГАНИЗМЕ",
             "⊘": "не обеспечена (мир, не проба)", "⏱": "не успела за бюджет",
             "▲": "красный гейт (это ВЕРДИКТ, не поломка)", "✔": "работает"}
    for m in order:
        print(f"  {m} {label[m]:<44} {c.get(m, 0):>4}")

    for m in ("⊗", "⚠"):
        sel = [r for r in rows if r[1] == m]
        if not sel:
            continue
        print(f"\n  {m} {label[m]} — {len(sel)}:")
        for nm, _m, _n, tail in sorted(sel):
            print(f"    {nm:<34} {tail}")

    print(f"\n  ⚠ Мера ЗАНИЖАЕТ: проба, ГЛОТАЮЩАЯ своё исключение, отработает «успешно» и останется\n"
          f"    корпусом. «Сломана» — вывод, «работает» — нет.")
    print(f"\n  ГЕЙТ: сломанных проб {c.get('⊗', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
