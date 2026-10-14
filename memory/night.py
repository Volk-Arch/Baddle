"""Ночь — консолидация без языка: спад ям и рёбер веры (Tononi SHY), гиппокампа, мест и вещей (`Runtime.sleep`); зовут её
давление сна и сутки тела (`Night.moment`, двухпроцессная модель — Borbély 1982). Сутки — своя фаза тела (24 ч —
биологическая постоянная, не настройка); у часов мира при рождении и пробуждении, время меж сессиями не прожито."""
from __future__ import annotations

import datetime as _dt
import math
import os

DAY_S = 24 * 3600                # сутки, с
REM_TARGET_HOUR = 3.0            # середина сна
REM_TRIGGER_HOUR_WINDOW = 1.5    # ±ч вокруг цели


def _wall_day_s() -> float:
    """Час суток мира, с от полуночи, — или `BADDLE_DAY_S`, час, который объявляет закреплённый прогон."""
    day = os.environ.get("BADDLE_DAY_S")
    if day is not None:
        return float(day)
    now = _dt.datetime.now()
    return float(now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6)


class Night:
    """Давление сна (Tononi SHY) — прирост массы хранилищ над массой пробуждения (`mass_waking`); сутки тела открывают ночное
    окно, раз за окно."""

    def __init__(self):
        self.mass_waking = 0.0           # масса хранилищ при пробуждении
        self._slept = False              # спал в этом ночном окне
        self._day_s = _wall_day_s()      # сутки тела, с от полуночи

    def in_night(self) -> bool:
        """Сутки тела стоят в ночном окне."""
        hour = ((2 * math.pi * self._day_s / DAY_S) % (2 * math.pi)) / (2 * math.pi) * 24.0
        delta = min(abs(hour - REM_TARGET_HOUR), abs(hour - REM_TARGET_HOUR + 24.0), abs(hour - REM_TARGET_HOUR - 24.0))
        return delta <= REM_TRIGGER_HOUR_WINDOW

    def pressure(self, mass: float) -> float:
        """Прирост массы над пробуждением, доля; 0 до первого пробуждения (первую ночь зовут сутки)."""
        m0 = float(self.mass_waking)
        return max(0.0, (float(mass) - m0) / m0) if m0 > 0.0 else 0.0

    def moment(self, mass: float, held: bool, dt: float) -> "float | None":
        """Миг сна за `dt` с мира: масса хранилищ `mass`; `held` — двери кормят дом или речь ещё звучит: сна нет (Saper,
        Scammell & Lu 2005). В ночном окне — раз за окно, если масса выросла с пробуждения; удвоенная — в любой час; сутки
        идут. → давление сна, доля; None — спать сейчас (сон будит: `woke`)."""
        try:
            p = self.pressure(mass)
            if held:
                return p
            night = self.in_night()
            if not night:
                self._slept = False
            if not (p >= 1.0 or (float(mass) > float(self.mass_waking) and night and not self._slept)):
                return p
            self._slept = night
            return None
        finally:
            self._day_s += float(dt)

    def woke(self, mass: float) -> None:
        """Пробуждение: масса пробуждения — нынешняя, давление — ноль."""
        self.mass_waking = float(mass)

    def to_dict(self) -> dict:
        return {"mass_waking": float(self.mass_waking)}

    def wake(self, d: dict) -> None:
        """Масса пробуждения из связки; сутки — у часов мира, окно ночи — заново."""
        self.mass_waking = float(d["mass_waking"])
        self._day_s = _wall_day_s()
