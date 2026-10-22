"""Этаж вещи — ВЕЩЬ ЕСТЬ ПРИСУТСТВИЕ В СРЕДЕ (Игорь 10-15: «удалить объектные файлы»). Каждый миг глаза вид под взглядом —
периринальный код (вид против прожитого среднего вида до него, проекцией среды) — ЗВУЧИТ популяции вещей силой, как слышимое
слово (Miller 1993; Mongillo, Barak & Tsodyks 2008). Начало входа — после саккады или когда глаз ни на чём не был — узнаётся
законом тождества среды (`BeliefCore.meet`) как ГРАДУИРОВАННЫЙ вход: фазовый код вида крут (тот же вид через круг далёк от
половины насыщения), и вещь узнают два свидетеля — отклик выше шанса среди N кодов популяции и контекст того, что держат входы
мира, из ряда вон (узнавание — сходство ⊕ контекст: Howard & Kahana 2002; Komorowski et al. 2009). Узнана — «та же вещь», и
взгляд, вернувшийся к ней, её захватывает; не узнал никто — временная вещь, помеченная: падает, если её не осмотрят снова и не
назовут (Frey & Morris 1997; Sligte et al. 2008; осмотр — возвраты глаза, Yarbus 1967). Пока фиксация длится, вход тот же:
сумма вещи копит его виды в меру присутствия (инстар — Földiák 1991; Li & DiCarlo 2008) — фиксацию интегрирует утечка среды,
не словарь. Код вида даёт кора (`memory/perirhinal`: вид против прожитого среднего). Вещь в месте — со-присутствие: со-удержание с клеткой места растёт в законе зерна, контекст — поток от места, не ворота (Gaffan 1994;
Komorowski et al. 2009). Имя — лексема, чьи формы пришли, пока вещь была последним событием (совместное внимание — Baldwin
1993; «что за чем» вещь → форма растёт само). Мысль зовёт взгляд ШАБЛОНОМ (`template`; Desimone & Duncan 1995); где вещь —
направление её последнего входа, которое везёт стоячее поле, как всякую цель взгляда."""
from __future__ import annotations

import numpy as np

from house.laws import HALF_SATURATED
from memory.field import THING
from memory.perirhinal import Familiarity


class ThingFloor:
    """«Что это» одного дома."""

    def __init__(self, rt):
        self.rt = rt
        self.cortex = Familiarity()        # периринальная кора: код вида против прожитого среднего
        self._at: dict = {}                # держимая вещь → направление её последнего входа (рад, голова); едет с миром
        self._held = None                  # вещь последнего входа — её впитанное объясняется, когда вход кончится

    def prepare(self, view) -> None:
        """Проектор вида — вне замка ядра (строить дорого; под замком только читается)."""
        self.rt.substrate.belief_core.prepare(int(np.asarray(view).size))

    def moment(self, view, at, saccade: bool, shift_at) -> "str | None":
        """Миг вещи под замком ядра: держимые вещи едут с миром (`shift_at` стоячего поля); вид под глазом `view` (взгляд `at`
        — направление, рад) звучит вещам: после саккады или когда глаз ни на чём не был — НАЧАЛО входа (`BeliefCore.meet`;
        знакомость вида — в его начале), иначе вход тот же и длится. Вида нет — входа нет. → вещь под глазом | None."""
        bc = self.rt.substrate.belief_core
        self._ride(shift_at)
        if view is None or not bool(view.any()):
            return None
        x = self.cortex.code(view)
        ph = bc.project(x)
        key = None if saccade else bc.driven(THING)
        if key is None:
            if self._held is not None and self._held in bc:
                bc.absorbed(self._held)                   # вход кончился: впитанное объясняется
            key = bc.meet(THING, ph, basin=None)          # вид — градуированный вход: узнаёт он с контекстом
        self._held = key
        self.rt.sense([(key, ph)])
        self._at[key] = (float(at[0]), float(at[1]))
        return key

    def _ride(self, shift_at) -> None:
        """Направления держимых вещей едут с миром — ходом стоячего поля, как всякая цель взгляда; что не держится, отпущено.
        Вещь, чей вход идёт, держится им, даже когда усталость сняла её присутствие (рот спрашивает её азимут)."""
        bc = self.rt.substrate.belief_core
        held = {k for k, _x in bc.window()} | {bc.driven(THING)}
        keep = [k for k in self._at if k in held]
        if not keep:
            self._at = {}
            return
        p = np.asarray([self._at[k] for k in keep], dtype=float)
        p = p + np.asarray(shift_at(p), dtype=float).reshape(-1, 2)
        self._at = {k: (float(a), float(b)) for k, (a, b) in zip(keep, p.tolist())}

    def minded(self) -> bool:
        """Держит ли мысль вещь (не вход мира — `BeliefCore._inside`). Зовущий держит `rt._core`."""
        return bool(self.rt.substrate.belief_core._inside(THING).numel())

    def template(self, views) -> np.ndarray:
        """ШАБЛОН ВНИМАНИЯ (Desimone & Duncan 1995; Treue & Martinez-Trujillo 1999): усиление ∈ [0, 1] каждого кандидата
        взгляда (`Gaze.next`) — его периринальный код (вид кандидата — тот же закон вида, что у вещи под глазом, `view_at`, —
        против прожитого среднего, без учёбы) против вещей, что держит мысль (`BeliefCore.tuned`), всех кандидатов разом
        (усиление по признаку ложится на карту целиком). Под замком ядра (взгляд зовёт вне его). → (k,)."""
        bc = self.rt.substrate.belief_core
        with self.rt._core:
            return bc.tuned(THING, bc.project_rows(self.cortex.codes(views)))

    def thing_word(self, key) -> "tuple[str | None, float]":
        """Имя вещи `key` — лексема, чьи формы появлялись, пока вещь держалась (`lexeme_after`: «что за чем» вещь → форма растёт
        в среде само), P(имя | вещь) среди слов; ½ — сходимость на один аттрактор: доля выше половины. → (ключ имени | None,
        доля)."""
        bc = self.rt.substrate.belief_core
        name, share = bc.lexeme_after(key)
        if not share > HALF_SATURATED and bc.identity(key) != str(key):
            name, share = bc.lexeme_after(bc.identity(key))       # своего имени нет — имя того, чем узнана впитанным
        return (name if share > HALF_SATURATED else None), float(share)

    def name(self, form: str, wave) -> "str | None":
        """СОВМЕСТНОЕ ВНИМАНИЕ (Baldwin 1993; Yu & Smith 2007): слово учителя одним словом реплики (`form`, его волна `wave`)
        звучит, пока глаз ведёт вещь (`driven`): «что за чем» вещь → форма растёт в среде само, названная вещь захвачена; форма
        ложится в имя вещи, у безымянной — в имя, членом которого она уже была (`lexeme_of`), иначе в новое — один звук имён
        не сливает (новое слово с общими фонемами слило бы чужие имена: `check names` ⓐ 9…7 → 7…2 из 12). Зовущий держит `rt._core`. → ключ имени | None — глаз ни на чём."""
        bc = self.rt.substrate.belief_core
        key = bc.driven(THING)
        if key is None:
            return None
        bc.capture(key)
        return bc.lexeme_learn(self.thing_word(key)[0] or bc.lexeme_of(form), form, wave)

    def looking_at(self, law) -> "tuple[str | None, float | None]":
        """Рту → (слово, азимут): вещь, которую глаз ведёт сейчас, — её имя, если поток вещи течёт к нему (`thing_word`;
        узнана она согласием двух свидетелей — вида и контекста, `BeliefCore.recall`); безымянное не выдумывается; глаз ни на
        чём — (None, None). Азимут — от ТЕЛА, рад (вправо +): направление последнего
        входа вещи (голова) ⊕ шея закона источника `law` (без шеи голова и есть тело) — величина, не слово стороны."""
        import math
        bc = self.rt.substrate.belief_core
        key = bc.driven(THING)
        if key is None:
            return None, None
        nm = self.thing_word(key)[0]
        neck = float(law["neck"]) if law is not None and "neck" in law else 0.0
        return ((bc.label(nm) if nm is not None else None),
                math.remainder(self._at[key][0] + neck, 2.0 * math.pi))

    def to_dict(self) -> dict:
        """Кора вещи для связки (вещь — сборка среды; её сумма — в среде)."""
        return {"cortex": self.cortex.to_dict()}

    def wake(self, d: dict) -> None:
        """Кора вещи из связки."""
        self.cortex.restore(d["cortex"])
