"""Мысль — чтение потока среды (`BeliefCore.live_to`): фокус — ЗАЖИГАНИЕ, сборка, пересёкшая порог подавления в этом зерне
не входом мира (Dehaene & Changeux 2011); бой открывает всякое зажигание и продолжают зажигания, чья подача пришла через
прежние сверх флуктуации (два чтения одной накачки — `BeliefCore._grain_law`); ничто не продолжает бой, пока держит нижний
этаж (`TAU_S`), — бой оседает, следующее зажигание открывает новый (среда активна и в тишине не иссякает, Игорь 10-08)."""
from __future__ import annotations

from memory.field import TAU_S


class Thought:
    """Бой мысли одного дома: путь зажиганий и их часы."""

    def __init__(self):
        self._path: list = []
        self._at: list = []
        self._lit = 0.0                    # с мира, когда бой продолжился последним

    def moment(self, lit: list) -> list:
        """Зажигания среды за отрезок (`lit` — [(с мира, [(ключ, продолжает ли)])]) → осевшие бои по порядку: {path, at,
        seconds}."""
        out = []
        for t, keys in lit:
            if self._path and float(t) - self._lit >= TAU_S:
                out.append(self._settle(t))
            keys = [k for k, going in keys if going or not self._path]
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
