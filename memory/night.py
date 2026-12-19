"""Ночь — консолидация без языка: часы сна проходят по лестнице сосудов синапсов (за день синапсы потенцируются, сон их
перераспределяет — однократное выцветает, повторённое держится: Tononi & Cirelli 2014; Benna & Fusi 2016; `Runtime.sleep`,
`BeliefCore._age`). Зовут её ДАВЛЕНИЕ СНА — прирост синаптической массы среды с пробуждения — и сутки тела
(двухпроцессная модель — Borbély 1982): в ночном окне — раз за окно, если масса выросла; удвоенная — в любой час. Сутки — фаза
дома (24 ч — биологическая постоянная); её ставит свет мира (`entrain`: запись или мир прибора объявляет свой час), у дома без
источника — часы стены."""
from __future__ import annotations

import datetime as _dt

from memory.timewaves import BODY_RATES, DAY_S, PERIODS, phase, week_seconds

#: середина сна, ч, и полуширина ночного окна вокруг неё, ч
REM_TARGET_HOUR = 3.0
REM_TRIGGER_HOUR_WINDOW = 1.5
#: длина ночи, с — сон взрослого (Carskadon & Dement 2011)
SLEEP_S = 8 * 3600


def _wall_week_s() -> float:
    """Час стены, с от начала понедельника."""
    now = _dt.datetime.now()
    return float(now.weekday() * DAY_S + now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6)


class Night:
    """Давление сна (Tononi SHY) — прирост синаптической массы среды над массой пробуждения (`mass_waking`); сутки тела
    открывают ночное окно, раз за окно."""

    def __init__(self, day_s: "float | None" = None):
        self.mass_waking = 0.0           # синаптическая масса среды при пробуждении
        self._slept = False              # спал в этом ночном окне
        self.entrain(_wall_week_s() if day_s is None else day_s)

    def entrain(self, day_s: float) -> None:
        """Мир задаёт секунды от понедельника. Для одних суток началом служит полночь."""
        self.waves = phase(BODY_RATES, float(day_s) % PERIODS[0])

    @property
    def week_s(self) -> float:
        return week_seconds(self.waves)

    @property
    def day_s(self) -> float:
        return self.week_s % DAY_S

    def in_night(self) -> bool:
        """Сутки тела стоят в ночном окне."""
        return abs((self.day_s / 3600.0 - REM_TARGET_HOUR + 12.0) % 24.0 - 12.0) <= REM_TRIGGER_HOUR_WINDOW

    def pressure(self, mass: float) -> float:
        """Прирост массы над пробуждением, доля; 0 до первого пробуждения (первую ночь зовут сутки)."""
        m0 = float(self.mass_waking)
        return max(0.0, (float(mass) - m0) / m0) if m0 > 0.0 else 0.0

    def moment(self, mass: float, held: bool, dt: float) -> "float | None":
        """Миг сна за `dt` с мира: синаптическая масса среды `mass`; `held` — двери кормят дом или речь ещё звучит: сна нет
        (Moruzzi & Magoun 1949; Saper, Scammell & Lu 2005). В ночном окне — раз за окно, если масса выросла с пробуждения;
        удвоенная — в любой час; сутки идут. → давление сна, доля; None — спать сейчас (сон будит: `woke`)."""
        p, night = self.pressure(mass), self.in_night()
        self.waves *= phase(BODY_RATES, float(dt) % PERIODS[0])
        if held:
            return p
        self._slept &= night
        if not (p >= 1.0 or (float(mass) > float(self.mass_waking) and night and not self._slept)):
            return p
        self._slept = night
        return None

    def woke(self, mass: float) -> None:
        """Пробуждение: масса пробуждения — нынешняя, давление — ноль."""
        self.mass_waking = float(mass)

    def to_dict(self) -> dict:
        return {"wave_mass_waking": float(self.mass_waking)}

    def wake(self, d: dict, mass: float = 0.0) -> None:
        """Масса пробуждения из связки; сутки — у часов мира, окно ночи — заново."""
        # У прежних связок сумма шагов записи была в других единицах.
        self.woke(d.get("wave_mass_waking", mass))
