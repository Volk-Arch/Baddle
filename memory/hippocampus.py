"""Адреса фраз и очередь речевого повтора. Следы движения остаются в MK."""
from __future__ import annotations


class Hippocampus:
    """Адреса речевых эпизодов и очередь ночного закрепления."""

    def __init__(self):
        self._episodes: dict[str, None] = {}
        self._pending: dict[str, None] = {}

    def lay(self, whole: str) -> str:
        self._episodes[whole] = self._pending[whole] = None
        return whole

    def sentences(self, bc):
        """Живые эпизоды в порядке первой встречи."""
        return (k for k in self._episodes if k in bc)

    def replay_speech(self, bc, slept: float) -> int:
        """Однократно связать услышанные слова с целым перед переносом MA по лестнице."""
        if slept <= 0:
            return 0
        count = 0
        for key in self._pending:
            if key not in bc:
                continue
            r = bc._r(key)
            parts = bc.replay_echo(r)
            if not parts:
                continue
            cue = bc._cue(bc.Z[parts].sum(0))
            # В общий опыт входит лишь то, чего ещё нет в подсказке.
            delta = bc._residual(cue, bc.Z[r])
            bc._sense_write(association=bc._bond_write(None, cue, delta))
            # Ночная консолидация 2-го этажа правил (MR): суждение «субъект → свойство»
            # закрепляется по дистрибутивному контексту субъекта и переносится на весь класс.
            if len(parts) == 2 and parts[0] != parts[1]:
                subj, pred = bc._key_at[parts[0]], bc._key_at[parts[1]]
                if subj is not None and pred is not None:
                    bc.bind_rule([subj], pred, weight=0.5)
            count += 1
        self._pending.clear()
        return count

    def __contains__(self, whole) -> bool:
        return whole in self._episodes

    def __len__(self) -> int:
        return len(self._episodes)

    def clear(self) -> None:
        self._episodes.clear()
        self._pending.clear()

    def to_dict(self, alive) -> dict:
        return {"episodes": list(self.sentences(alive)),
                "pending": [k for k in self._pending if k in alive]}

    @classmethod
    def from_dict(cls, d: dict) -> "Hippocampus":
        inst = cls()
        inst._episodes = dict.fromkeys(d["episodes"])
        inst._pending = dict.fromkeys(d["pending"])
        return inst
