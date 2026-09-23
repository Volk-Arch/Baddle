"""Мозжечок: ожидаемое чувство собственного акта против прожитого, на прожитых статистиках без констант.

Чем тело отвечает на тягу каждой своей мышцы (усиление на своём лаге) — у самой мышцы (`process/muscle.Muscle`; руки —
`hands`: поворот = g·руль·скорость на лаге τ, читатель берёт руль = κ/g; ноги — `feet`: толчок отолитов = g·газ; шея — `neck`,
`tilt` и `nod`: поворот, наклон к плечу и кивок головы на туловище); боковой бросок и торможение — пределы педали.
Пишет тонкий путь каждый тик; пока прожито меньше MIN_LIVED образцов, орган молчит (None), и читатель живёт без него.
См. `docs/eye.md` §9.
"""
from __future__ import annotations

from core.primitives import Lived
from process.muscle import MIN_LIVED, Assoc, Muscle

WINDOW_S = 180.0        # секунд мира истории — три минуты: свойства тела живут минутами, живьём и на записи одинаково


class Cerebellum:
    __slots__ = ("_lat", "_lon", "_loom", "_flow", "_pull", "_pace", "_eye", "hands", "feet", "neck", "tilt", "nod", "lane",
                 "_t")

    def __init__(self) -> None:
        # прожитая нагрузка тела по осям, без удара — ОДНА статистика на ось: вестибуляр читает из неё избыток
        #   (дискомфорт), педаль — прожитые пределы (p90)
        self._lat = Lived(WINDOW_S, MIN_LIVED)       # |g_lat| — ведёт вбок
        self._lon = Lived(WINDOW_S, MIN_LIVED)       # |g_lon| — вдавливает и бросает вперёд
        self._loom = Lived(WINDOW_S, MIN_LIVED)      # набегание по ходу, 1/с, без удара — норма ног (`Wheel._feet`)
        self._flow = Lived(WINDOW_S, MIN_LIVED)      # поток сцены, 1/с (ход глаза / обычная дальность видимого), без удара — норма ног
        self._pull = Lived(WINDOW_S, MIN_LIVED)      # тяга рук (сильнейшая из двух), 1/м, без удара — норма рук (`Wheel._hands`)
        self._pace = Lived(WINDOW_S, MIN_LIVED)      # ход тела под газом, м/с, без удара — каким ходом тело живёт
        self._eye = Lived(WINDOW_S, MIN_LIVED)       # |отклонение глаза в голове|, рад, без удара — привычный диапазон глаза (`Wheel._neck`)
        self.hands = Muscle(2)                        # руки: тяга — руль·скорость, чувство — поворот каналов (`Wheel.live_frame`)
        self.feet = Muscle(1)                         # ноги: тяга — газ, чувство — продольный толчок отолитов (`Wheel._feel_feet`)
        self.neck = Muscle(2)                         # шея: тяга — её команда, чувство — поворот головы на теле, рад/с (`Wheel.live_frame`)
        self.tilt = Muscle(2)                         # наклон головы к плечу: тяга — её команда, чувство — наклон на теле, рад/с
        self.nod = Muscle(2)                          # кивок головы: тяга — её команда, чувство — кивок на теле, рад/с (подбородок вниз — плюс)
        self.lane = Assoc()                          # полоса — связь, не мышца: «ближняя земля взгляда → куда ближний путь уходит от оси тела» (`Vision._expect_bend`)
        self._t = 0.0                                   # часы органа — сумма dt тонких тиков (`tick`)

    def tick(self, dt: float) -> None:
        """Тонкий тик тела прожит: часы органа идут — до того, как этот тик прочувствован (`feel_load`, `learn_turn`)."""
        self._t += float(dt)

    # ── нагрузка: боковой бросок ⊕ торможение ──
    def feel_load(self, g_lat: float, g_lon: float, crashed: bool) -> None:
        """Прожитая нагрузка без удара: |боковой бросок| — предел намеренной дуги и грань «ведёт вбок»; |продольная| —
        грань «вдавливает» и предел толчка, сверх которого нога отпускает газ."""
        if crashed:
            return
        self._lat.add(abs(float(g_lat)), self._t)
        self._lon.add(abs(float(g_lon)), self._t)

    def feel_loom(self, lam: float, crashed: bool) -> None:
        """Прожитое набегание по ходу (обратное время до касания стоящего впереди), без удара: пока тело везут, это норма
        учителя; своя безударная езда её продолжает."""
        if not crashed:
            self._loom.add(float(lam), self._t)

    def feel_flow(self, flow: float, crashed: bool) -> None:
        """Прожитый поток сцены без удара: каким потоком тело живёт — пчела держит поток, не скорость."""
        if not crashed and flow == flow:
            self._flow.add(float(flow), self._t)

    def flow_limit(self) -> "float | None":
        """При каком потоке сцены тело обычно живёт без удара, 1/с — девятый дециль: ниже него нога жмёт газ, у него
        отпускает; None, пока не прожито."""
        return self._flow.percentile(90)

    def feel_pull(self, pull: float, crashed: bool) -> None:
        """Прожитая тяга рук без удара: стоящее у края полосы, мимо которого хороший водитель едет не сворачивая."""
        if not crashed:
            self._pull.add(float(pull), self._t)

    def pull_limit(self) -> "float | None":
        """Какой тягой руки обычно живут без удара, 1/м — девятый дециль: сверх него стоящее в полосе берёт руль; None,
        пока не прожито."""
        return self._pull.percentile(90)

    def feel_pace(self, v: float, gas: float, crashed: bool) -> None:
        """Ход тела под газом, без удара."""
        if not crashed and gas > 0.0 and v == v:
            self._pace.add(float(v), self._t)

    def feel_eye(self, off: float, crashed: bool) -> None:
        """Прожитое отклонение держимого взгляда от оси головы, без удара."""
        if not crashed:
            self._eye.add(abs(float(off)), self._t)

    def eye_range(self) -> "float | None":
        """Привычный диапазон глаза в голове, рад — девятый дециль прожитого отклонения: в нём глаз смотрит сам (у человека
        диапазон «одним глазом» у каждого свой, привычный), и в нём же тонкий глаз взглядывает в сторону на уроках посула
        (`Vision._expect_bend`); None, пока не прожито."""
        return self._eye.percentile(90)

    def hands_horizon(self, dt: float) -> float:
        """Горизонт рук, секунд: колесо руки доворачивают не быстрее `1/(e·лаг)` (`Wheel._motor_emit`), а петля вокруг этой
        петли — «вид → посул → колесо → поворот тела» — гасит отклонение ещё в e раз медленнее: `e·e·лаг`, и лаг не короче
        самого тика. На этом горизонте вид сулит рукам поворот (`Vision._expect_bend`) — не на горизонте ног (время до
        касания): средний поворот за 27 м, приложенный как дуга СЕЙЧАС, заворачивает тело в угол за 27 м до входа."""
        import math
        return math.e * math.e * max(float(self.hands.lag), float(dt), 1e-3)

    def own_pace(self) -> "float | None":
        """Каким ходом тело «едет», м/с — нижний дециль прожитого хода под газом; None, пока не прожито."""
        return self._pace.percentile(10)

    def pace_typical(self) -> "float | None":
        return self._pace.center()

    def pace_time(self) -> "float | None":
        """За сколько секунд тело само меняет свой ход, с: обычный ход под газом на обычный продольный толчок (центр хода /
        девятый дециль толчка). Быстрее тело своего хода не меняет — что в чтении глаза меняется быстрее и не толкнуло
        тело, то не его ход (`Vision.world_step`); None, пока ход и толчок не прожиты."""
        v, push = self.pace_typical(), self.push_limit()
        if v is None or push is None or not push > 0.0:
            return None
        return float(v) / float(push)

    def loom_limit(self) -> "float | None":
        """Как близко по времени к стоящему впереди тело обычно живёт без удара, 1/с — девятый дециль прожитого
        набегания: ниже него нога жмёт газ, у него отпускает; None, пока не прожито (тело, которого не возили, само
        не едет)."""
        return self._loom.percentile(90)

    def load_excess(self, axis: str, raw: float) -> float:
        """Избыток нагрузки `raw` над типичной прожитой по оси (`lat` · `lon`) ∈ [0, 1] — дискомфорт этой грани
        (`Vestibular`); 0, пока нагрузка не прожита: тела, которого не чувствовал, не бывает «слишком»."""
        c = (self._lat if axis == "lat" else self._lon).center()
        if c is None:
            return 0.0
        return float(min(1.0, max(0.0, (float(raw) - c) / max(c, 1e-6))))

    def load_lived(self) -> bool:
        """Прожита ли нагрузка хоть по одной оси — есть ли у тела с чем сравнивать."""
        return self._lat.lived or self._lon.lived

    def lateral_limit(self) -> "float | None":
        """Каким боковым броском тело ЖИВЁТ, КОГДА ОН ЕСТЬ, м/с² — среднее броска, взвешенное самим броском (Σg²/Σg по
        прожитому без удара): прямые с броском около нуля в него почти не входят, изгибы входят целиком, и порога «изгиб ли
        это» не нужно. Так мерится удобный бросок водителя — у учителя кольца 2.0 м/с², 0.2 g, классический порог комфорта; им
        живут ноги: дуга впереди сулит больше — газ уходит ДО изгиба (правило гонщика). None, пока не прожито. ⊗ Девятый
        дециль ПО ВРЕМЕНИ (1.39 на кольце — медиана броска учителя в его же изгибах: зависит от доли прямых на маршруте, руки
        упирались в предел, тело уходило наружу — живьём 09-20); ⊗ 99-й перцентиль — верхний край прожитого (4.26): угол кольца
        даёт ~1.9, и ноги его не видели никогда — «ноги, читающие путь на своём горизонте, инертны» (живьём 09-22)."""
        if not self._lat.lived:
            return None
        g = self._lat.values()
        return float((g * g).sum() / max(float(g.sum()), 1e-9))

    def push_limit(self) -> "float | None":
        """Каким продольным толчком (разгон и торможение) тело обычно живёт без удара, м/с² — девятый дециль: сверх
        него нога отпускает газ; None, пока не прожито."""
        return self._lon.percentile(90)

    # ── связка ──
    def to_dict(self) -> dict:
        return {"lat": self._lat.to_list(), "lon": self._lon.to_list(),
                "loom": self._loom.to_list(), "flow": self._flow.to_list(), "pull": self._pull.to_list(),
                "pace": self._pace.to_list(), "eye": self._eye.to_list(),
                "hands": self.hands.to_dict(), "feet": self.feet.to_dict(), "neck": self.neck.to_dict(),
                "tilt": self.tilt.to_dict(), "nod": self.nod.to_dict(), "lane": self.lane.to_dict(),
                "t": float(self._t)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        c._lat.restore(d["lat"])
        c._lon.restore(d["lon"])
        c._loom.restore(d["loom"])
        c._flow.restore(d["flow"])
        c._pull.restore(d["pull"])
        c._pace.restore(d["pace"])
        c._eye.restore(d["eye"])
        c.hands, c.feet, c.neck = Muscle.from_dict(d["hands"]), Muscle.from_dict(d["feet"]), Muscle.from_dict(d["neck"])
        c.tilt, c.nod = Muscle.from_dict(d["tilt"]), Muscle.from_dict(d["nod"])
        c.lane = Assoc.from_dict(d["lane"])
        c._t = float(d["t"])
        return c
