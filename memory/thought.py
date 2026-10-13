"""Мысль — чтение потока среды (`BeliefCore.live_to`): фокус — куда поток льётся сильнее всего, не из чувств; бой открывается
с первым фокусом, путь — смены фокуса по синапсам, бой оседает, когда продолжение сломалось — поток иссяк или фокус встал
туда, куда от прежнего синапса нет (среда активна и в тишине не иссякает, Игорь 10-08); сломавшее продолжение открывает
следующий бой. План — места последнего боя, ходившего по местам; бой по вещи или слову его не стирает."""
from __future__ import annotations


class Thought:
    """Бой мысли и план одного дома."""

    def __init__(self):
        self._bout: dict = {"open": False, "voiced": True, "path": [], "at": [], "t0": 0.0, "id": 0}
        self.plan: list = []             # места последнего боя, ходившего по местам
        self._plan_id = -1

    def moment(self, foci: list, bc, addressed) -> list:
        """Поток среды за отрезок (`foci` — [(с мира, фокус | None)], среда `bc` — чьи синапсы ведут и свой ли голос был
        последним) → осевшие бои по порядку: {path, at, steps, seconds, voiced}; `addressed` — реплика, на которую отвечает
        круг разговора: одинокий перцепт, пока он отвечает, голосу боя не отдаётся."""
        b, out = self._bout, []
        for t, key in foci:
            if key is not None and b["open"] and b["path"] and b["path"][-1] != key and not bc.follows(b["path"][-1], key):
                out.append(self._settle(t, addressed))
            if key is not None:
                if not b["open"]:
                    b.update(open=True, voiced=bc.own_last(t), path=[], at=[], t0=float(t), id=b["id"] + 1)
                if not b["path"] or b["path"][-1] != key:
                    b["path"].append(key)
                    b["at"].append(round(float(t), 3))
                    if str(key).startswith("место:"):
                        if self._plan_id != b["id"]:
                            self.plan, self._plan_id = [], b["id"]
                        self.plan.append(key)
                continue
            if b["open"]:
                out.append(self._settle(t, addressed))
        return out

    def _settle(self, t: float, addressed) -> dict:
        """Бой оседает → его путь; озвучен — свой голос его открыл или круг разговора ответил; одинокий перцепт — не мысль."""
        b = self._bout
        out = {"path": list(b["path"]), "at": list(b["at"]), "steps": len(b["path"]), "seconds": round(float(t) - b["t0"], 3),
               "voiced": bool(b["voiced"]) or (len(b["path"]) < 2 and addressed is None)}
        b.update(open=False)
        return out

    def answered(self) -> None:
        """Круг разговора ответил: голос идущего боя — его ответ."""
        self._bout["voiced"] = True
