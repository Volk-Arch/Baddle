"""Общий каркас разовой проверки (`scripts/check.py`): секция — модуль этого пакета с `run(ctx) -> list[Bar]`.

Бар — один пункт: имя, что намерено, с чем сравнивается (бар назван до прогона), прошёл ли (None — печатается без бара).
Секция меряет организм СНАРУЖИ — его события, выходы и связку (закон 10-04: кода «только для проб» в организме нет)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")


@dataclass
class Bar:
    name: str                 # пункт: «мысль ⓐ идёт»
    got: str                  # что намерено, коротко: «9 шагов»
    want: str                 # бар: «≥ 8»
    ok: "bool | None"         # None — печатается, не судится


def mouth() -> bool:
    """Есть ли рот (piper): без него слова не звучат, и секции, которым нужен звук, честно пропускаются."""
    from speech.mouth import available
    return available()


def runtime(**kw):
    """Холодный дом без рта языка: проверке нужен организм, а не модель языка."""
    os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
    from house.runtime import Runtime
    rt = Runtime(auto_load=False, **kw)
    rt.llm_gateway.config.api_url = ""
    return rt


def table(section: str, bars: list) -> int:
    """Печать секции таблицей → сколько баров не прошло."""
    w = max([len(b.name) for b in bars] + [10])
    print(f"\n── {section} " + "─" * max(0, 100 - len(section)))
    bad = 0
    for b in bars:
        mark = "  ·  " if b.ok is None else ("PASS " if b.ok else "FAIL ")
        bad += b.ok is False
        print(f"  {mark} {b.name:<{w}}  {b.got}" + (f"   (бар {b.want})" if b.want else ""))
    return bad


def setup_path() -> None:
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
