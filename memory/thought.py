"""Чтение свободных зажиганий среды по зёрнам.

Связанное зажигание продолжает путь, ведомое открывает новый, искра
может начать путь в тишине. Пока звучат его сборки, путь остаётся открыт.
"""
from __future__ import annotations

GOES, LED = 2, 3


class Thought:
    """Бой мысли одного дома: путь зажиганий и их часы."""

    def __init__(self):
        self.ignitions = self.episodes = 0
        self.reset()

    def reset(self):
        self._path: list = []
        self._at: list = []
        self._support = set()

    @property
    def active(self):
        return len(self._support)

    def moment(self, lit: list) -> list:
        """При чтении последовательности зажиганий само поле не нужно."""
        return [path for t, keys, *_ in lit if (path := self.grain(t, keys)) is not None]

    def grain(self, t, keys):
        self.ignitions += sum(c > 0 for _, c in keys)
        self._support.intersection_update(k for k, c in keys if c < 0)
        goes = [k for k, c in keys if c == GOES]
        led = [k for k, c in keys if c == LED]
        settled = None
        if self._path and not goes and (led or not self._support):
            settled = self._settle(t)
        keys = goes if self._path else (led or [k for k, c in keys if c > 0])
        self._support.update(keys)
        for k in keys:
            if not self._path or self._path[-1] != k:
                self._path.append(k)
                self._at.append(round(float(t), 3))
        return settled

    def _settle(self, t: float) -> dict:
        """Бой оседает → его путь, часы зажиганий, сколько длился (с первого)."""
        out = {"path": list(self._path), "at": list(self._at), "seconds": round(float(t) - self._at[0], 3)}
        if self._at[-1] > self._at[0]:
            self.episodes += 1
        self.reset()
        return out
