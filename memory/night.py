"""Ночь — консолидация без языка: спад ям и рёбер веры (Tononi SHY), гиппокампа, мест и вещей (`Runtime.sleep`); зовут её
давление сна и суточная фаза тела (`Night.moment`, двухпроцессная модель — Borbély 1982)."""
from __future__ import annotations

import math
from typing import Any

REM_TARGET_HOUR = 3.0            # середина сна
REM_TRIGGER_HOUR_WINDOW = 1.5    # ±ч вокруг цели


def in_night(timewaves: Any, target_hour: float = REM_TARGET_HOUR,
             window_hours: float = REM_TRIGGER_HOUR_WINDOW) -> bool:
    """Суточная фаза тела стоит в ночном окне."""
    hour = (float(timewaves.phases()[0]) / (2 * math.pi)) * 24.0
    delta = min(abs(hour - target_hour), abs(hour - target_hour + 24.0), abs(hour - target_hour - 24.0))
    return delta <= window_hours


class Night:
    """Давление сна (Tononi SHY) — прирост массы хранилищ над массой пробуждения (`mass_waking`); суточная фаза открывает
    ночное окно, раз за окно."""

    def __init__(self):
        self.mass_waking = 0.0           # масса хранилищ при пробуждении
        self._slept = False              # спал в этом ночном окне

    def pressure(self, mass: float) -> float:
        """Прирост массы над пробуждением, доля; 0 до первого пробуждения (первую ночь зовут часы)."""
        m0 = float(self.mass_waking)
        return max(0.0, (float(mass) - m0) / m0) if m0 > 0.0 else 0.0

    def moment(self, mass: float, circadian: Any, held: bool) -> "float | None":
        """Миг сна: масса хранилищ `mass`, суточная фаза тела `circadian`; `held` — тело живёт мир или речь ещё звучит: сна нет
        (Saper, Scammell & Lu 2005). В ночном окне — раз за окно, если масса выросла с пробуждения; удвоенная — в любой час.
        → давление сна, доля; None — спать сейчас (после сна дом будит: `woke`)."""
        p = self.pressure(mass)
        if held:
            return p
        night = in_night(circadian)
        if not night:
            self._slept = False
        if not (p >= 1.0 or (float(mass) > float(self.mass_waking) and night and not self._slept)):
            return p
        self._slept = night
        return None

    def to_dict(self) -> dict:
        return {"mass_waking": float(self.mass_waking)}

    def wake(self, d: dict) -> None:
        """Масса пробуждения из связки; окно ночи — заново."""
        self.mass_waking = float(d["mass_waking"])

    def woke(self, mass: float) -> None:
        """Пробуждение: масса пробуждения — нынешняя, давление — ноль."""
        self.mass_waking = float(mass)
