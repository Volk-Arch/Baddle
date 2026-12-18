"""Этаж вещи — ВЕЩЬ ЕСТЬ ПРИСУТСТВИЕ В СРЕДЕ (Игорь 10-15: «удалить объектные файлы»). Каждый миг глаза вид под взглядом —
периринальный код (вид против прожитого среднего вида до него, проекцией среды) — входит в среду (`BeliefCore.input`) силой,
как слышимое слово (Miller 1993; Mongillo, Barak & Tsodyks 2008). Начало входа — после саккады или когда глаз ни на чём не был:
событие, вещь-ребёнок ближайшей известной; пока фиксация длится, вход тот же, сумма копит его виды в меру присутствия (инстар —
Földiák 1991; Li & DiCarlo 2008) и каждый миг объясняется снова — узнают, подержав и впитав (Игорь 10-22); законы тождества,
впитывания и имени — у среды. Код вида даёт кора (`memory/perirhinal`). Орган держит лишь, ГДЕ вещи: направление последнего
входа каждой, которое везёт стоячее поле, как всякую цель взгляда; мысль зовёт взгляд ШАБЛОНОМ (`template`; Desimone & Duncan
1995); рту — имя вещи под глазом (её самой — припоминанием, её рода — знакомостью) и её азимут (`looking_at`)."""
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
        if view is None or not bool(view.any()):
            self._fixating = False
            return None
        rt = self.rt
        continuing = self._fixating and not saccade and bc._driving(THING) is not None
        code = self.cortex.code(view, continuing=continuing, dt=rt._frame_dt)
        key = bc.input(THING, bc.project(code), rt._clock, rt._clock + rt._frame_dt, onset=not continuing)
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
        return bc.now().minded(THING) or bc.orienting()

    def template(self, views) -> np.ndarray:
        """ШАБЛОН ВНИМАНИЯ (Desimone & Duncan 1995; Treue & Martinez-Trujillo 1999): усиление ∈ [0, 1] каждого кандидата
        взгляда (`Gaze.next`) — его периринальный код (тот же закон вида, что у вещи под глазом, без учёбы) против вещей, что
        держит мысль (`BeliefCore.orient`), всех кандидатов разом. Под замком ядра (взгляд зовёт вне его). → (k,)."""
        bc = self.rt.substrate.belief_core
        with self.rt._core:
            return bc.orient(bc.project_rows(self.cortex.codes(views)))

    def looking_at(self, law) -> "tuple[str | None, float | None, bool]":
        """Рту → (слово, азимут, вещь ли): вещь, которую глаз ведёт сейчас, — её имя (`Now.name_of`: своё или того, что её
        объясняет, долей объяснения): пришло припоминанием — имя самой вещи («тот самый лес»), знакомостью — имя её рода
        («лес»); безымянное не выдумывается; глаз ни на чём — (None, None, False): и когда вход вещи кончился, её
        направление отпущено, а мысль снова подняла её (держит мысль, не глаз). Азимут — от ТЕЛА, рад (вправо +):
        направление последнего входа вещи (голова) ⊕ шея закона источника `law` (без шеи голова и есть тело) — величина, не
        слово стороны."""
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
