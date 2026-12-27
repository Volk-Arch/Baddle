"""Взгляд вносит в среду периринальный код вида. Пока длится фиксация, одна строка
собирает изменение вида во времени. После затухания остаются связи кристалла.
Орган ведёт направления удерживаемых вещей, передаёт прогноз взгляду и читает имя.
"""
from __future__ import annotations

import numpy as np

from memory.field import THING
from memory.perirhinal import Familiarity


class ThingFloor:
    """«Что это» одного дома."""

    def __init__(self, rt):
        self.rt = rt
        self.cortex = Familiarity()        # периринальная кора: код вида против прожитого среднего
        self._fixating = False
        self._at: dict = {}                # держимая вещь → направление её последнего входа (рад, голова); едет с миром

    def prepare(self, view) -> None:
        """Проектор вида — вне замка ядра (строить дорого; под замком только читается)."""
        self.rt.substrate.belief_core.prepare(int(np.asarray(view).size))

    def moment(self, view, at, saccade: bool, shift_at) -> "str | None":
        """Миг вещи под замком ядра: держимые вещи едут с миром (`shift_at` стоячего поля); вид под глазом `view` (взгляд `at`
        — направление, рад) входит в среду на кадр: после саккады — начало входа, иначе тот же вход длится. Вида нет — входа
        нет. → вещь под глазом | None."""
        bc = self.rt.substrate.belief_core
        self._ride(shift_at)
        if view is None or not np.size(view) or np.ptp(view) == 0:
            self._fixating = False
            return None
        rt = self.rt
        continuing = self._fixating and not saccade and bc._driving(THING) is not None
        code = self.cortex.code(view, continuing=continuing, dt=rt._frame_dt)
        key = bc.input(THING, bc.project(code), rt._clock, rt._clock + rt._frame_dt, onset=not continuing, derived=True)
        self._fixating = True
        self._at[key] = (float(at[0]), float(at[1]))
        return key

    def _ride(self, shift_at) -> None:
        """Направления держимых вещей едут с миром — ходом стоячего поля, как всякая цель взгляда; что не держится, отпущено.
        Вещь, чей вход идёт, держится им, даже когда усталость сняла её присутствие (рот спрашивает её азимут)."""
        now = self.rt.substrate.belief_core.now()
        held = {k for k, _x in now.held()} | {now.driven(THING)}
        at = {k: v for k, v in self._directions(now).items() if k in held}
        if not at:
            self._at = {}
            return
        p = np.asarray(list(at.values()), dtype=float)
        p = p + np.asarray(shift_at(p), dtype=float).reshape(-1, 2)
        self._at = {k: (float(a), float(b)) for k, (a, b) in zip(at, p.tolist())}

    def _directions(self, now) -> dict:
        """Направления вещей ключами живых сборок: влившаяся — ключом той, в которую влилась (последнее — свежее)."""
        return {now.key(k): v for k, v in self._at.items() if now.key(k) is not None}

    def minded(self) -> bool:
        """Есть ли образ в мысли или ожидание от свободной волны. Зовущий держит `rt._core`."""
        bc = self.rt.substrate.belief_core
        return bc._forecast is not None or bc.orienting() or bc.now().minded(THING)

    def template(self, views, drive=None, *, spatial_power=None) -> np.ndarray:
        """Ток карты взгляда после резонанса с доступными видами. Фон коры не обучается."""
        views = np.asarray(views)
        current = np.ones(len(views)) if drive is None else np.array(drive, dtype=float)
        # Как под фовеей, пустое окно не имеет фазы. Иначе angle(0)
        # породил бы единичную волну, а вычитание фона — мнимый вид.
        valid = (current > 0.) & (np.ptp(views, axis=1) > 0.)
        if not valid.any():
            return current
        bc = self.rt.substrate.belief_core
        with self.rt._core:
            phases = bc.project_rows(self.cortex.codes(views[valid]))
            power = None if spatial_power is None else spatial_power[valid]
            current[valid] = bc.orient(phases, current[valid], spatial_power=power)
        return current

    def looking_at(self, law) -> "tuple[str | None, float | None, bool]":
        """Слово, азимут в радианах относительно тела и признак тождества.
        Имя приходит из MA. Если подтверждения тождества нет, слово указывает род.
        Когда глаз ни на чём, возвращаем (None, None, False).
        """
        import math
        now = self.rt.substrate.belief_core.now()
        key, at = now.driven(THING), self._directions(now)
        if key not in at:
            return None, None, False
        nm, _share, item = now.name_of(key)
        neck = float(law["neck"]) if law is not None and "neck" in law else 0.0
        return ((now.label(nm) if nm is not None else None), math.remainder(at[key][0] + neck, 2.0 * math.pi),
                bool(nm is not None and item))

    def to_dict(self) -> dict:
        """Кора вещи для связки (вещь — сборка среды; её сумма — в среде)."""
        return {"cortex": self.cortex.to_dict()}

    def wake(self, d: dict) -> None:
        """Кора вещи из связки."""
        self.cortex.restore(d["cortex"])
