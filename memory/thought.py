"""Мысль — чтение потока среды (`BeliefCore.live_to`): фокус — ЗАЖИГАНИЕ, сборка, пересёкшая порог подавления в этом зерне
не входом мира (Dehaene & Changeux 2011), прочитанное трижды из одной накачки: ПРОДОЛЖАЕТ бой (подача пришла через прежние
зажигания сверх флуктуации), ВЕДОМО (подача сверх флуктуации, но не через зажигания последних ~2 с — держимое: вход мира,
тело, давняя мысль; внимание захвачено, продолжение сломалось — бой оседает, ведомое открывает свой; 10-21: в тишине у
большинства ведомых зёрен нет ни входа, ни тела), ИСКРА (открывает бой, лишь когда его нет). Ничто не продолжает
бой, пока держит нижний этаж (`TAU_S`), — бой оседает (среда активна и в тишине не иссякает, Игорь 10-08)."""
from __future__ import annotations

from memory.field import TAU_S

SPARK, GOES, LED = 1, 2, 3


class Thought:
    """Бой мысли одного дома: путь зажиганий и их часы."""

    def __init__(self):
        self._path: list = []
        self._at: list = []
        self._lit = 0.0                    # с мира, когда бой продолжился последним

    def moment(self, lit: list) -> list:
        """Зажигания среды за отрезок (`lit` — [(с мира, [(ключ, чтение)])]) → осевшие бои по порядку: {path, at,
        seconds}."""
        out = []
        for t, keys in lit:
            goes = [k for k, c in keys if c == GOES]
            led = [k for k, c in keys if c == LED]
            if self._path and ((led and not goes) or float(t) - self._lit >= TAU_S):
                out.append(self._settle(t))
            keys = (goes if self._path else []) or led or ([k for k, _c in keys] if not self._path else [])
            for k in keys:
                if not self._path or self._path[-1] != k:
                    self._path.append(k)
                    self._at.append(round(float(t), 3))
            if keys:
                self._lit = float(t)
        return out

    def _settle(self, t: float) -> dict:
        """Бой оседает → его путь, часы зажиганий, сколько длился (с первого)."""
        out = {"path": list(self._path), "at": list(self._at), "seconds": round(float(t) - self._at[0], 3)}
        self._path, self._at = [], []
        return out
