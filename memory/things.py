"""Этаж вещи — ВЕЩЬ ЕСТЬ ПРИСУТСТВИЕ В СРЕДЕ (Игорь 10-15: «удалить объектные файлы»). Каждый миг глаза вид под взглядом —
периринальный код (вид против прожитого среднего вида до него, проекцией среды) — ЗВУЧИТ популяции вещей силой, как слышимое
слово (Miller 1993; Mongillo, Barak & Tsodyks 2008). Начало входа — после саккады или когда глаз ни на чём не был — узнаётся
законом тождества среды (`BeliefCore.meet`): узнана — «та же вещь», и взгляд, вернувшийся к ней, её захватывает; не узнал
никто — временная вещь, помеченная: падает, если её не осмотрят снова и не назовут (Frey & Morris 1997; Sligte et al. 2008;
осмотр — возвраты глаза, Yarbus 1967). Пока фиксация длится, вход тот же: сумма вещи копит его виды в меру присутствия (инстар
— Földiák 1991; Li & DiCarlo 2008) — фиксацию интегрирует утечка среды, не словарь. Рядом — ЗНАКОМОСТЬ вида (`memory/
perirhinal`): «похожее видел», градуированная, без ворот; имя звучит, когда она и припоминание согласны (cb1621bb). Вещь в
месте — со-присутствие: со-удержание с клеткой места растёт в законе зерна, контекст — поток от места, не ворота (Gaffan 1994;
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
        self.cortex = Familiarity()        # периринальная кора: код вида и его знакомость
        self._at: dict = {}                # держимая вещь → направление её последнего входа (рад, голова); едет с миром
        self._fam = 0.0                    # знакомость вида в начале нынешнего входа

    def prepare(self, view) -> None:
        """Проектор вида — вне замка ядра (строить дорого; под замком только читается)."""
        self.rt.substrate.belief_core.prepare(int(view.numel()) if hasattr(view, "numel") else int(np.asarray(view).size))

    def moment(self, view, at, saccade: bool, shift_at, when: float) -> "str | None":
        """Миг вещи под замком ядра: держимые вещи едут с миром (`shift_at` стоячего поля); вид под глазом `view` (взгляд `at`
        — направление, рад) звучит вещам: после саккады или когда глаз ни на чём не был — НАЧАЛО входа (`BeliefCore.meet`;
        знакомость вида — в его начале), иначе вход тот же и длится; кора проживает вид в час мира `when`. Вида нет — входа
        нет. → вещь под глазом | None."""
        bc = self.rt.substrate.belief_core
        self._ride(shift_at)
        if view is None or not bool(view.any()):
            return None
        x = self.cortex.code(view)
        ph = bc.project(x)
        fam = self.cortex.live(x, when)
        key = None if saccade else bc.driven(THING)
        if key is None:
            self._fam = fam
            key = bc.meet(THING, ph)
        self.rt.sense([(key, ph)])
        self._at[key] = (float(at[0]), float(at[1]))
        return key

    def _ride(self, shift_at) -> None:
        """Направления держимых вещей едут с миром — ходом стоячего поля, как всякая цель взгляда; что не держится, отпущено."""
        held = {k for k, _x in self.rt.substrate.belief_core.window()}
        keep = [k for k in self._at if k in held]
        if not keep:
            self._at = {}
            return
        p = np.asarray([self._at[k] for k in keep], dtype=float)
        p = p + np.asarray(shift_at(p), dtype=float).reshape(-1, 2)
        self._at = {k: (float(a), float(b)) for k, (a, b) in zip(keep, p.tolist())}

    def pulls(self) -> list:
        """Что держит мысль среди вещей — взгляду, пока коллитикулус не спрашивает шаблон (`template`): вещь, которую держит
        поток, а не вход мира (имя, место, мысль), там, куда смотрел её последний вход, силой присутствия. Раз на миг, после
        памяти мига (зовущий держит `rt._core`). → [(x, y рад, сила 0…1)]."""
        return [(*self._at[k], s) for k, s in self.rt.substrate.belief_core.minded(THING) if k in self._at]

    def template(self, views) -> np.ndarray:
        """ШАБЛОН ВНИМАНИЯ (Desimone & Duncan 1995; Treue & Martinez-Trujillo 1999): усиление ∈ [0, 1] каждого кандидата
        взгляда — резонанс его периринального кода (вид кандидата — того же рода, что вид под глазом, — против прожитого
        среднего, без учёбы) с вещами, что держит мысль (`BeliefCore.tuned`). Мысль ничего не держит — нули. Зовущий держит
        `rt._core`. → (k,)."""
        bc = self.rt.substrate.belief_core
        return bc.tuned(THING, [bc.project(self.cortex.code(v, learn=False)) for v in views])

    def thing_word(self, key) -> "tuple[str | None, float]":
        """Имя вещи `key` — лексема, чьи формы появлялись, пока вещь держалась (`lexeme_after`: «что за чем» вещь → форма растёт
        в среде само), P(имя | вещь) среди слов; ½ — сходимость на один аттрактор: доля выше половины. → (ключ имени | None,
        доля)."""
        name, share = self.rt.substrate.belief_core.lexeme_after(key)
        return (name if share > HALF_SATURATED else None), float(share)

    def name(self, form: str, wave) -> "str | None":
        """СОВМЕСТНОЕ ВНИМАНИЕ (Baldwin 1993; Yu & Smith 2007): слово учителя одним словом реплики (`form`, его волна `wave`)
        звучит, пока глаз ведёт вещь (`driven`): «что за чем» вещь → форма растёт в среде само, названная вещь захвачена; форма
        ложится в имя вещи, у безымянной — в имя своего звука (`lexeme_of`: форма узнана звуком), иначе в новое — один звук
        имён не сливает. Зовущий держит `rt._core`. → ключ имени | None — глаз ни на чём."""
        bc = self.rt.substrate.belief_core
        key = bc.driven(THING)
        if key is None:
            return None
        bc.capture(key)
        return bc.lexeme_learn(self.thing_word(key)[0] or bc.lexeme_of(form), form, wave)

    def looking_at(self, law) -> "tuple[str | None, str | None]":
        """Рту → (слово, сторона): вещь, которую глаз ведёт сейчас, — её имя, если поток вещи течёт к нему (`thing_word`) и
        знакомость её вида в начале входа выше половины (два свидетеля согласны: «похожее видел» ⊕ «это она» — cb1621bb);
        безымянное не выдумывается; глаз ни на чём — (None, None). Сторона — от тела по шее закона источника `law`."""
        bc = self.rt.substrate.belief_core
        key = bc.driven(THING)
        if key is None:
            return None, None
        nm = self.thing_word(key)[0]
        return (bc.label(nm) if nm is not None and self._fam > HALF_SATURATED else None), self._side(key, law)

    def _side(self, key: str, law) -> "str | None":
        """Сторона вещи от ТЕЛА: направление её последнего входа (голова, вправо +) ⊕ шея закона источника (без шеи голова и
        есть тело) → «прямо» · «справа» · «слева» · «сзади»."""
        import math
        from vision.eye import EYE_RANGE_DEG
        az = math.remainder(self._at[key][0] + (float(law["neck"]) if law is not None and "neck" in law else 0.0),
                            2.0 * math.pi)
        # «прямо» — в пределах хода глаза без шеи
        if abs(az) <= math.radians(EYE_RANGE_DEG):
            return "прямо"
        if abs(az) > 0.5 * math.pi:
            return "сзади"
        return "справа" if az > 0.0 else "слева"

    def to_dict(self) -> dict:
        """Кора вещи для связки (вещь — сборка среды; её сумма — в среде)."""
        return {"cortex": self.cortex.to_dict()}

    def wake(self, d: dict) -> None:
        """Кора вещи из связки."""
        self.cortex.restore(d["cortex"])
