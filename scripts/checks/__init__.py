"""Общий каркас разовой проверки (`scripts/check.py`): секция — модуль этого пакета с `run(ctx) -> list[Bar]`.

Бар — один пункт: имя, что намерено, с чем сравнивается (бар назван до прогона), прошёл ли (None — печатается без бара).
Секция меряет организм СНАРУЖИ — его события, выходы и связку (закон 10-04: кода «только для проб» в организме нет)."""
from __future__ import annotations

import contextlib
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


def runtime(seed: int = 42):
    """Холодный дом без рта языка: проверке нужен организм, а не модель языка. `seed` — особь: сид среды (проекции входа,
    флуктуация накачки, сердце, отолиты); дом рождается особью 42 — прибор родит другую, ручки у дома нет."""
    os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
    from house.runtime import Runtime
    from house.substrate import Substrate
    born = Substrate.__dict__["fresh"]
    Substrate.fresh = classmethod(lambda cls: born.__func__(cls, int(seed)))
    try:
        rt = Runtime(auto_load=False)
    finally:
        Substrate.fresh = born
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


def pin(seed: int | None = None) -> int:
    """Воспроизводимый заезд (только прибор — живьём шум настоящий): фиксирует недетерминизм вне субстрата. Точной
    становится разница веток на одном шумовом потоке, а не оценка: один сид остаётся одним сидом. → применённый сид.
    Импорты — внутри: судьи зовут `checks` прежде, чем корень репозитория ляжет в путь (`setup_path`)."""
    import numpy as np
    from house.swallow import swallowed

    s = int(os.environ.get("DRIVE_RNG", 12345) if seed is None else seed)
    np.random.seed(s)
    os.environ["BADDLE_DAY_S"] = str(12 * 3600)          # суточная волна рождается по часу стены — объявлен полдень
    os.environ["BADDLE_VOICE_NOISE"] = "0"               # piper шумит на каждое слово — рот без шума
    try:
        import torch
        torch.manual_seed(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False          # иначе алгоритм свёртки выбирается по таймингам
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        swallowed()
    return s


@contextlib.contextmanager
def pinned():
    """Ручки `pin` в окружении (час суток, шум рта) — только на время секции: после неё окружение, как было (ключа не
    было — снят). Сам не пинит: каждая часть зовёт `pin` там, где зовёт."""
    keys = ("BADDLE_DAY_S", "BADDLE_VOICE_NOISE")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def setup_path() -> None:
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
