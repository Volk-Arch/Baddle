"""Мозжечок: чем тело живёт без боли и чем оно отвечает на свою тягу — прожитые статистики без констант.

НОРМЫ — что тело прожило без удара, по имени (`NORMS`), и ПРЕДЕЛ у всех один — девятый дециль прожитого, когда оно было
(`limit`): у предела тело живёт без боли, сверх — «слишком». Нормы — МИРА (09-24, Игорь: «учиться только ошибкой»): проживаются, пока тело везёт
мир (учитель, закон источника `foreign`), своя езда их только читает (`Wheel.live_frame`); а ошибка мира — УДАР — их ужимает
(`hurt`): что тело прожило перед ударом, то и «слишком». Пока прожито меньше MIN_LIVED образцов, норма молчит (None), и читатель
живёт без неё. Ответ тела на тягу — у мышц рук и ног (`process/muscle.Muscle`: руки — поворот каналов = g·руль·ход; ноги —
толчок отолитов = g·газ + порог).
"""
from __future__ import annotations

import numpy as np

from core.primitives import BODY_WINDOW_S, Lived
from process.muscle import MIN_LIVED, Muscle

WINDOW_S = BODY_WINDOW_S   # секунд мира истории — минуты тела (`core.primitives.BODY_WINDOW_S`)

#: НОРМЫ ТЕЛА — что тело прожило без удара, по имени: боковой бросок и продольный толчок отолитов (модуль, м/с²), набегание
#:   стоящего по ходу (1/с), поворот каналов (модуль, рад/с), поток сцены (1/с), настойчивость поля дуг, ход тела под газом (1/с)
NORMS = ("lat", "lon", "loom", "turn", "flow", "insist", "pace")


class Cerebellum:
    __slots__ = ("_norms", "_ceil", "hands", "feet", "_t")

    def __init__(self) -> None:
        self._norms = {k: Lived(WINDOW_S, MIN_LIVED) for k in NORMS}
        # где удар сказал «слишком» — тише всего, что тело прожило перед ним; предел не выше этого, даже когда прожитого ниже
        #   не осталось (live13y 09-30: удар о бордюр стёр норму набегания учителя — 12 ненулевых отсчётов из 3595, — предела не
        #   стало, и ноги 90 с не давали ни газа, ни тормоза)
        self._ceil = {k: float("inf") for k in NORMS}
        self.hands = Muscle(2)                        # руки: тяга — руль·ход, чувство — поворот каналов (`Wheel.live_frame`)
        self.feet = Muscle(1)                         # ноги: тяга — газ, чувство — продольный толчок отолитов (`Wheel._feel_feet`)
        self._t = 0.0                                   # часы органа — сумма dt тонких тиков (`tick`)

    def tick(self, dt: float) -> None:
        """Тонкий тик тела прожит: часы органа идут — до того, как этот тик прочувствован."""
        self._t += float(dt)

    def live(self, name: str, x: float, crashed: bool) -> None:
        """Норма `name` (`NORMS`) прожила величину `x` — без удара: удар — боль, а не норма; nan — не прожито."""
        if not crashed and x == x:
            self._norms[name].add(float(x), self._t)

    def hurt(self, tail: dict) -> None:
        """УДАР УЧИТ: `tail` — {норма: чем тело её прожило перед ударом, тише всего за то время, на которое оно ещё могло
        ответить}; всё прожитое не тише этого уходит из нормы — так было «слишком», и предел ужимается (как заряд значимого
        момента у мысли: удар метит хвост, а не сам миг)."""
        for name, x in tail.items():
            self._norms[name].forget_above(float(x))
            self._ceil[name] = min(self._ceil[name], float(x))

    def limit(self, name: str) -> "float | None":
        """ПРЕДЕЛ НОРМЫ — девятый дециль прожитого, КОГДА ОНО БЫЛО (ноль — чувства не было: у набегания того, что стоит в полосе
        самого тела, так почти каждый шаг — учитель в потоке машин прожил его 12 тиков из 3600, 09-29): у предела тело живёт без
        боли, сверх — «слишком» (ноги отпускают газ, поле настаивает в меру предела); None, пока норма не прожита MIN_LIVED тиков
        или чувства не было ни разу."""
        v = self._norms[name].values()
        if v.size < MIN_LIVED:
            return None
        v = v[v > 0.0]
        ceil = self._ceil[name]
        if not v.size:
            return ceil if np.isfinite(ceil) else None
        return min(float(np.percentile(v, 90)), ceil)

    def own_pace(self) -> "float | None":
        """Каким ходом тело «едет», 1/с — нижний дециль прожитого хода под газом: идёт своим ходом — не ниже; None, пока не
        прожито."""
        return self._norms["pace"].percentile(10)

    def load_excess(self, axis: str, raw: float) -> float:
        """Избыток нагрузки `raw` над типичной прожитой по оси (`lat` · `lon`) ∈ [0, 1] — дискомфорт этой грани
        (`Vestibular`); 0, пока нагрузка не прожита: тела, которого не чувствовал, не бывает «слишком»."""
        c = self._norms[axis].center()
        if c is None:
            return 0.0
        return float(min(1.0, max(0.0, (float(raw) - c) / max(c, 1e-6))))

    def load_lived(self) -> bool:
        """Прожита ли нагрузка хоть по одной оси — есть ли у тела с чем сравнивать."""
        return self._norms["lat"].lived or self._norms["lon"].lived

    # ── связка ──
    def to_dict(self) -> dict:
        return {**{k: self._norms[k].to_list() for k in NORMS}, "ceil": {k: self._ceil[k] for k in NORMS},
                "hands": self.hands.to_dict(), "feet": self.feet.to_dict(), "t": float(self._t)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        for k in NORMS:
            c._norms[k].restore(d[k])
        if "ceil" in d:                                # связка старше 09-30 потолков не несёт — ударов не было
            c._ceil.update({k: float(d["ceil"][k]) for k in NORMS})
        c.hands, c.feet = Muscle.from_dict(d["hands"]), Muscle.from_dict(d["feet"])
        c._t = float(d["t"])
        return c
