"""Мозжечок: ожидаемое чувство собственного акта против прожитого, на прожитых статистиках без констант.

Чем тело отвечает на тягу каждой своей мышцы (усиление на своём лаге) — у самой мышцы (`process/muscle.Muscle`; руки —
`hands`: поворот = g·руль·скорость на лаге τ, читатель берёт руль = κ/g); боковой бросок и торможение — пределы педали.
Пишет тонкий путь каждый тик; пока прожито меньше MIN_LIVED образцов, орган молчит (None), и читатель живёт без него.
См. `docs/eye.md` §9.
"""
from __future__ import annotations

from core.primitives import Lived
from process.muscle import MIN_LIVED, Muscle

WINDOW_S = 180.0        # секунд мира истории — три минуты: свойства тела живут минутами, живьём и на записи одинаково


class Cerebellum:
    __slots__ = ("_lat", "_lon", "_loom", "_flow", "_pull", "_pace", "_push", "hands", "_t")

    def __init__(self) -> None:
        # прожитая нагрузка тела по осям, без удара — ОДНА статистика на ось: вестибуляр читает из неё избыток
        #   (дискомфорт), педаль — прожитые пределы (p90)
        self._lat = Lived(WINDOW_S, MIN_LIVED)       # |g_lat| — ведёт вбок
        self._lon = Lived(WINDOW_S, MIN_LIVED)       # |g_lon| — вдавливает и бросает вперёд
        self._loom = Lived(WINDOW_S, MIN_LIVED)      # набегание по ходу, 1/с, без удара — норма ног (`Wheel._feet`)
        self._flow = Lived(WINDOW_S, MIN_LIVED)      # поток сцены, 1/с (ход глаза / обычная дальность видимого), без удара — норма ног
        self._pull = Lived(WINDOW_S, MIN_LIVED)      # тяга рук (сильнейшая из двух), 1/м, без удара — норма рук (`Wheel._hands`)
        self._pace = Lived(WINDOW_S, MIN_LIVED)      # ход тела под газом, м/с, без удара — каким ходом тело живёт
        self._push = Lived(WINDOW_S, MIN_LIVED)      # чем тело отвечает газу на малом ходу: толчок отолитов на единицу газа
        self.hands = Muscle()                        # руки: тяга — руль·скорость, чувство — поворот каналов (`Wheel.live_frame`)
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

    def feel_push(self, gas: float, g_lon: float, crashed: bool) -> None:
        """Чем тело отвечает газу на ходу ниже своего: толчок отолитов на единицу газа. Живёт из ответов — зовущий не
        кормит его, пока тело в долгу (упор ответа не учит)."""
        if not crashed and gas > 0.0:
            self._push.add(float(g_lon) / float(gas), self._t)

    def own_pace(self) -> "float | None":
        """Каким ходом тело «едет», м/с — нижний дециль прожитого хода под газом; None, пока не прожито."""
        return self._pace.percentile(10)

    def pushed(self, gas: float) -> "float | None":
        """Ускорение, которое газ обычно даёт телу на малом ходу, м/с² (типичный прожитый ответ); None, пока не прожито."""
        a = self._push.center()
        return None if a is None else a * float(gas)

    def pace_typical(self) -> "float | None":
        return self._pace.center()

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
        """На каком боковом броске тело обычно ездит без удара — предел педали, м/с²; None, пока не прожито.
        Девятый дециль, не максимум: один всплеск держал бы педаль на полном ходу."""
        return self._lat.percentile(90)

    def push_limit(self) -> "float | None":
        """Каким продольным толчком (разгон и торможение) тело обычно живёт без удара, м/с² — девятый дециль: сверх
        него нога отпускает газ; None, пока не прожито."""
        return self._lon.percentile(90)

    # ── связка ──
    def to_dict(self) -> dict:
        return {"lat": self._lat.to_list(), "lon": self._lon.to_list(),
                "loom": self._loom.to_list(), "flow": self._flow.to_list(), "pull": self._pull.to_list(),
                "pace": self._pace.to_list(),
                "push": self._push.to_list(),
                "hands": self.hands.to_dict(), "t": float(self._t)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        c._lat.restore(d["lat"])
        c._lon.restore(d["lon"])
        c._loom.restore(d["loom"])
        c._flow.restore(d["flow"])
        c._pull.restore(d["pull"])
        c._pace.restore(d["pace"])                   # писались в связку и не читались обратно: тело после загрузки
        c._push.restore(d["push"])                   #   забывало свой ход и ответ газу
        c.hands = Muscle.from_dict(d["hands"])
        c._t = float(d["t"])
        return c
