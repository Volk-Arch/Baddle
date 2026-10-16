"""Ночь — консолидация без языка: среда понижает синапсы (Tononi SHY — за день синапсы потенцируются, сон их понижает;
`Runtime.sleep`, `BeliefCore._night`). Зовут её ДАВЛЕНИЕ СНА — прирост синаптической массы среды с пробуждения — и сутки тела
(двухпроцессная модель — Borbély 1982): в ночном окне — раз за окно, если масса выросла; удвоенная — в любой час. Сутки — фаза
дома (24 ч — биологическая постоянная); её ставит свет мира (`entrain`: запись или мир прибора объявляет свой час), у дома без
источника — часы стены."""
from __future__ import annotations

import datetime as _dt

DAY_S = 24 * 3600                # сутки, с
#: середина сна, ч, и полуширина ночного окна вокруг неё, ч
REM_TARGET_HOUR = 3.0
REM_TRIGGER_HOUR_WINDOW = 1.5
#: длина ночи, с — сон взрослого (Carskadon & Dement 2011)
SLEEP_S = 8 * 3600


def _wall_day_s() -> float:
    """Час стены, с от полуночи, — свет мира дома без источника."""
    now = _dt.datetime.now()
    return float(now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6)


class Night:
    """Давление сна (Tononi SHY) — прирост синаптической массы среды над массой пробуждения (`mass_waking`); сутки тела
    открывают ночное окно, раз за окно."""

    def __init__(self, day_s: "float | None" = None):
        self.mass_waking = 0.0           # синаптическая масса среды при пробуждении
        self._slept = False              # спал в этом ночном окне
        self.day_s = _wall_day_s() if day_s is None else float(day_s) % DAY_S

    def entrain(self, day_s: float) -> None:
        """Свет мира ставит фазу суток — час `day_s`, с от полуночи (захват ритма светом — Pittendrigh & Daan 1976)."""
        self.day_s = float(day_s) % DAY_S

    def in_night(self) -> bool:
        """Сутки тела стоят в ночном окне."""
        hour = self.day_s / 3600.0
        delta = min(abs(hour - REM_TARGET_HOUR), abs(hour - REM_TARGET_HOUR + 24.0), abs(hour - REM_TARGET_HOUR - 24.0))
        return delta <= REM_TRIGGER_HOUR_WINDOW

    def pressure(self, mass: float) -> float:
        """Прирост массы над пробуждением, доля; 0 до первого пробуждения (первую ночь зовут сутки)."""
        m0 = float(self.mass_waking)
        return max(0.0, (float(mass) - m0) / m0) if m0 > 0.0 else 0.0

    def moment(self, mass: float, held: bool, dt: float) -> "float | None":
        """Миг сна за `dt` с мира: синаптическая масса среды `mass`; `held` — двери кормят дом или речь ещё звучит: сна нет
        (Moruzzi & Magoun 1949; Saper, Scammell & Lu 2005). В ночном окне — раз за окно, если масса выросла с пробуждения;
        удвоенная — в любой час; сутки идут. → давление сна, доля; None — спать сейчас (сон будит: `woke`)."""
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
            self.day_s = (self.day_s + float(dt)) % DAY_S

    def woke(self, mass: float) -> None:
        """Пробуждение: масса пробуждения — нынешняя, давление — ноль."""
        self.mass_waking = float(mass)

    def to_dict(self) -> dict:
        return {"mass_waking": float(self.mass_waking)}

    def wake(self, d: dict) -> None:
        """Масса пробуждения из связки; сутки — у часов мира, окно ночи — заново."""
        self.mass_waking = float(d["mass_waking"])
