"""Мысль — чтение потока среды (`BeliefCore.live_to`): фокус — куда поток льётся сильнее всего, не из чувств; бой открывается
с первым фокусом, путь — смены фокуса по синапсам, бой оседает, когда продолжение сломалось — поток иссяк или фокус встал
туда, куда от прежнего синапса нет (среда активна и в тишине не иссякает, Игорь 10-08); сломавшее продолжение открывает
следующий бой."""
from __future__ import annotations


class Thought:
    """Бой мысли одного дома."""

    def __init__(self):
        self._bout: dict = {"open": False, "voiced": True, "path": [], "at": []}

    def moment(self, foci: list, bc, own_until: float) -> list:
        """Поток среды за отрезок (`foci` — [(с мира, фокус | None)], среда `bc` — чьи синапсы ведут) → осевшие бои по
        порядку: {path, at, seconds, voiced}. Бой, открытый, пока звучит своя фраза (до `own_until`, с мира), — её эхо и
        озвучен: копия идёт от акта речи, по его времени (Houde et al. 2002; Ford & Mathalon 2004)."""
        b, out = self._bout, []
        for t, key in foci:
            if key is not None and b["open"] and b["path"] and b["path"][-1] != key and not bc.follows(b["path"][-1], key):
                out.append(self._settle(t))
            if key is not None:
                if not b["open"]:
                    b.update(open=True, voiced=float(t) <= float(own_until), path=[], at=[])
                if not b["path"] or b["path"][-1] != key:
                    b["path"].append(key)
                    b["at"].append(round(float(t), 3))
                continue
            if b["open"]:
                out.append(self._settle(t))
        return out

    def _settle(self, t: float) -> dict:
        """Бой оседает → его путь, часы смен фокуса, сколько длился (с первого фокуса); озвучен — своё эхо или круг
        разговора ответил; одинокий перцепт — не мысль."""
        b = self._bout
        out = {"path": list(b["path"]), "at": list(b["at"]), "seconds": round(float(t) - b["at"][0], 3),
               "voiced": bool(b["voiced"]) or len(b["path"]) < 2}
        b.update(open=False)
        return out

    def answered(self) -> None:
        """Круг разговора ответил: голос идущего боя — его ответ."""
        self._bout["voiced"] = True
