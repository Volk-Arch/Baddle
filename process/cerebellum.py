"""Мозжечок: ожидаемое чувство собственного акта против прожитого, на прожитых статистиках без констант.

Руль — поворот = g·руль·скорость на лаге τ (читатель берёт
руль = κ/g); боковой бросок и торможение — пределы педали. Пишет тонкий путь каждый тик; пока прожито меньше
MIN_LIVED образцов, орган молчит (None), и читатель живёт без него. См. `docs/eye.md` §9.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from core.primitives import Lived, vertex

MIN_LIVED = 30          # образцов, прежде чем статистика считается прожитой (та же мера, что у нормы шага места)
WINDOW_S = 180.0        # секунд мира истории — три минуты: свойства тела живут минутами, живьём и на записи одинаково
TAU_S = 180.0           # память руля, с мира — те же три минуты: пара старее забывается плавно, а не выпадает из окна
LAGS = np.arange(0.0, 0.91, 0.06)   # на каких лагах поворот может отвечать рулю, с
# анатомия зернистого слоя (как у мозжечка и грибовидного тела: редкое случайное расширение входа): сколько зернистых
#   клеток, со скольких клеток вида собирает каждая, сколько из них активны разом (k победителей)
_GRANULE, _FAN, _ACTIVE = 20000, 6, 50


class Cerebellum:
    __slots__ = ("_lat", "_lon", "_loom", "_flow", "_pull", "_side", "_per_rad", "_gran", "_ltd", "_views", "_known", "_whole", "_pace", "_push", "_cmd", "_at", "_w", "_o", "_oo", "_c", "_cc", "_co",
                 "lag", "_gain", "_t")

    def __init__(self) -> None:
        # прожитая нагрузка тела по осям, без удара — ОДНА статистика на ось: вестибуляр читает из неё избыток
        #   (дискомфорт), педаль — прожитые пределы (p90)
        self._lat = Lived(WINDOW_S, MIN_LIVED)       # |g_lat| — ведёт вбок
        self._lon = Lived(WINDOW_S, MIN_LIVED)       # |g_lon| — вдавливает и бросает вперёд
        self._loom = Lived(WINDOW_S, MIN_LIVED)      # набегание по ходу, 1/с, без удара — норма ног (`Wheel._feet`)
        self._flow = Lived(WINDOW_S, MIN_LIVED)      # поток сцены, 1/с (ход глаза / обычная дальность видимого), без удара — норма ног
        self._pull = Lived(WINDOW_S, MIN_LIVED)      # тяга рук (сильнейшая из двух), 1/м, без удара — норма рук (`Wheel._hands`)
        self._side = Lived(WINDOW_S, MIN_LIVED)      # |сигнал знакомости сторон| езды без боли — норма рук (`Wheel._road`)
        self._per_rad = Lived(WINDOW_S, MIN_LIVED)   # сколько сигнала сторон даёт радиан поворота головы — калибровка воображаемыми поворотами
        self._gran = None                            # зернистый слой: из каких клеток вида собирает каждая зернистая клетка
        self._ltd = None                             # две памяти (левая · правая): веса зернистых клеток, ослабленные прожитым
        self._views = 0                              # сколько видов прожито памятью сторон
        self._known = 0.0                            # насколько вид этого кадра знаком лучшей из двух памятей, 0…1 (`side`)
        self._whole = None                           # где вид есть при ЛЮБОМ воображаемом повороте — только там он кодируется
        self._pace = Lived(WINDOW_S, MIN_LIVED)      # ход тела под газом, м/с, без удара — каким ходом тело живёт
        self._push = Lived(WINDOW_S, MIN_LIVED)      # чем тело отвечает газу на малом ходу: толчок отолитов на единицу газа
        self._cmd: deque = deque()                   # (время, руль·скорость) принятых пар — на длину самого долгого лага
        self._at = None                              # время последней принятой пары: суммы забывают временем мира
        # бегущие суммы с забыванием за TAU_S: вес, поворот, его квадрат; по лагам — команда, её квадрат и произведение
        self._w = self._o = self._oo = 0.0
        self._c, self._cc, self._co = np.zeros(LAGS.size), np.zeros(LAGS.size), np.zeros(LAGS.size)
        self.lag = 0.0                                  # τ: через сколько секунд поворот отвечает рулю (прожито, не объявлено)
        self._gain = None                               # g: поворот = g·руль·скорость на лаге τ; None, пока не прожито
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

    def _granule(self, view) -> np.ndarray:
        """Вид (раскладка поверхностей поля, `nan` — клетка не читана) → какие зернистые клетки активны: каналы
        нормированы своим размахом этого кадра (делительная нормировка), ON и OFF порознь, каждая зернистая клетка
        складывает свои `_FAN` случайных входов, активны `_ACTIVE` сильнейших."""
        x = np.asarray(view, dtype=np.float32)
        if self._whole is not None and self._whole.shape == x.shape:
            # воображаемый вид и настоящий — одного рода: у повёрнутого полем вида край пуст (и зона цвета сдвинута), у
            #   настоящего — нет; память, учившаяся на «полосах», живьём давала сигнал обратного знака (r −0.53)
            x = np.where(self._whole, x, np.nan)
        rms = np.sqrt(np.nanmean(x * x, axis=(0, 1)))
        x = np.nan_to_num(x / np.maximum(rms, 1e-9), nan=0.0).ravel()
        code = np.concatenate([np.maximum(x, 0.0), np.maximum(-x, 0.0)])
        if self._gran is None:
            self._gran = np.random.default_rng(0).integers(0, code.size, size=(_GRANULE, _FAN))
        return np.argpartition(code[self._gran].sum(axis=1), -_ACTIVE)[-_ACTIVE:]

    def live_view(self, pairs) -> None:
        """Кадр езды без боли прожит памятью сторон: вид, каким он был бы при голове, повёрнутой ВЛЕВО от дороги,
        ослабляет веса своих зернистых клеток в левой памяти, повёрнутой вправо — в правой (`pairs` — [(угол,
        влево, вправо), …] по воображаемым углам; поворачивает вид само поле). Учитель не ошибается — ошибку тело воображает.
        Память — веса фиксированного размера, видов она не хранит: узнаёт, а вспомнить не может."""
        if self._ltd is None:
            self._ltd = np.ones((2, _GRANULE), dtype=bool)
        from core.suppression_posterior import HALF_SATURATED
        self._whole = np.all([np.isfinite(v) for _q, left, right in pairs for v in (left, right)], axis=0)
        contrast, slopes = float(self._ltd.mean()), []
        # память пишет только НОВОЕ: вид, знакомый хоть одной из памятей больше чем наполовину, не переписывается —
        #   своя нога, уходя с курса, переучивала память под свою ошибку за секунду, и сигнал гас
        fresh = self._views < MIN_LIVED or self._known < HALF_SATURATED
        for q, left, right in pairs:
            al, ar = self._granule(left), self._granule(right)
            if self._views >= MIN_LIVED and contrast > 0.0:
                # прежде чем воображаемый вид проживётся, памяти спрошены, что они на него говорят: сигнал, который даёт
                #   поворот головы на ИЗВЕСТНЫЙ угол q, — калибровка рук без констант
                said = ((self._ltd[1][al].mean() - self._ltd[0][al].mean())
                        - (self._ltd[1][ar].mean() - self._ltd[0][ar].mean())) / contrast
                slopes.append(float(said) / (2.0 * float(q)))
            if fresh:
                self._ltd[0][al] = False
                self._ltd[1][ar] = False
        if slopes:
            self._per_rad.add(float(np.median(slopes)), self._t)
        self._views += int(fresh)

    def side(self, view) -> "float | None":
        """Сигнал сторон ∈ [−1, 1], вправо — плюс: новизна вида для правой памяти минус для левой, долей контраста
        памяти (непрожитое минус прожитое). Плюс — вид знаком ЛЕВОЙ памяти: голова повёрнута влево от дороги, рукам —
        вправо. None, пока память не прожита."""
        if self._ltd is None or self._views < MIN_LIVED:
            return None
        a = self._granule(view)
        contrast = float(self._ltd.mean())                       # доля ещё не ослабленных весов — потолок новизны
        if not contrast > 0.0:
            return None
        left, right = float(self._ltd[0][a].mean()), float(self._ltd[1][a].mean())
        self._known = float(np.clip(1.0 - min(left, right) / contrast, 0.0, 1.0))
        return float(np.clip((right - left) / contrast, -1.0, 1.0))

    def feel_side(self, side: float) -> None:
        """Прожитый |сигнал сторон| езды без боли — его шум на пути хорошего водителя."""
        self._side.add(abs(float(side)), self._t)

    def side_usual(self) -> "float | None":
        return self._side.center()

    def side_per_rad(self) -> "float | None":
        """Сколько сигнала сторон даёт радиан поворота головы от дороги (прожито воображаемыми поворотами); None, пока
        не прожито или память сторон не различает."""
        g = self._per_rad.center()
        return g if g is not None and g > 0.0 else None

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

    # ── руль ──
    def learn_turn(self, steer: float, v: float, yaw_rate: float, crashed: bool) -> None:
        """Пара (время, руль·скорость, прожитый поворот); `steer` — применённый руль (под автопилотом — руки
        водителя). Пара входит в бегущие суммы с забыванием за TAU_S секунд мира: на каждом лаге 0…0.9 с — связь
        команды с поворотом; лаг τ — вершина корреляции по лагам, если она выступает над кривой (mean + σ), усиление
        g — МНК на τ. Читается на каждой паре: ни истории пар, ни расписания подгонки. Часы — `tick` этого тика.
        Берётся всякая безударная пара: связь руля с поворотом нелинейна (малый руль почти не поворачивает), и усиление,
        выученное без поворотов, занижено (⊗ гейт согласия поля и каналов — `planning/rejected.md`)."""
        x = float(steer) * float(v)
        if crashed or v != v:
            return                                   # без скорости пары нет
        t, obs = self._t, float(yaw_rate)
        self._cmd.append((t, x))
        while len(self._cmd) > 1 and self._cmd[1][0] <= t - LAGS[-1]:
            self._cmd.popleft()                      # одна команда не новее самого долгого лага — края интерполяции
        h = np.asarray(self._cmd, dtype=float)
        c = np.interp(t - LAGS, h[:, 0], h[:, 1])     # что командовали за каждый лаг до этого поворота
        a = 0.0 if self._at is None else math.exp(-(t - self._at) / TAU_S)
        self._at = t
        self._w = a * self._w + 1.0
        self._o = a * self._o + obs
        self._oo = a * self._oo + obs * obs
        self._c = a * self._c + c
        self._cc = a * self._cc + c * c
        self._co = a * self._co + c * obs
        self._read_turn()

    def _read_turn(self) -> None:
        """Лаг и усиление руля из бегущих сумм — корреляция команды с поворотом на каждом лаге."""
        w = self._w
        if w < MIN_LIVED:
            return
        vc = self._cc / w - (self._c / w) ** 2
        vo = self._oo / w - (self._o / w) ** 2
        if float(vc[0]) < 1e-6 or vo < 1e-6:
            return                                      # прямая без руля: опознавать нечего
        cors = np.abs(self._co / w - (self._c / w) * (self._o / w)) / np.sqrt(np.maximum(vc, 1e-18) * vo)
        tau, peak, _j = vertex(LAGS, cors)              # вершина ландшафта лагов — тот же примитив, что у хода тела
        if not np.isfinite(peak) or peak < float(cors.mean()) + float(cors.std()):
            return                                      # пик не выступает над кривой — лаг не прожит
        cc = float(np.interp(tau, LAGS, self._cc))
        if cc <= 1e-9:
            return
        self.lag = float(tau)
        self._gain = float(np.interp(tau, LAGS, self._co)) / cc

    def turn_gain(self) -> "float | None":
        return self._gain

    def steer_for(self, kappa: float, fallback: float) -> float:
        """Руль под нужную кривизну пути κ: нужный поворот κ·v, руль = κ·v / (g·v) = κ/g — от скорости не зависит; единица тела,
        выученная на своих актах; пока усиления нет — `fallback` (геометрическая единица зовущего). БЕЗ зажима: слагаемые
        руля складываются кривизнами и зажимаются раз, у выдачи (`Wheel._motor_emit`) — два зажатых по отдельности
        слагаемых гасили друг друга в прямой руль."""
        g = self.turn_gain()
        if g is None or abs(g) < 1e-6:
            return float(fallback)
        return float(kappa) / g


    # ── связка ──
    def to_dict(self) -> dict:
        return {"lat": self._lat.to_list(), "lon": self._lon.to_list(),
                "loom": self._loom.to_list(), "flow": self._flow.to_list(), "pull": self._pull.to_list(),
                "pace": self._pace.to_list(),
                "side": self._side.to_list(), "per_rad": self._per_rad.to_list(), "views": int(self._views),
                # память сторон — биты (вес зернистой клетки ослаблен или нет); зернистый слой — анатомия, не память
                "ltd": None if self._ltd is None else [np.packbits(m).tobytes().hex() for m in self._ltd],
                "push": self._push.to_list(),
                "cmd": [[float(a), float(b)] for a, b in self._cmd], "at": self._at,
                "sums": {"w": self._w, "o": self._o, "oo": self._oo,
                         "c": self._c.tolist(), "cc": self._cc.tolist(), "co": self._co.tolist()},
                "lag": float(self.lag), "gain": self._gain, "t": float(self._t)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        c._lat.restore(d["lat"])
        c._lon.restore(d["lon"])
        c._loom.restore(d["loom"])
        c._flow.restore(d["flow"])
        c._pull.restore(d["pull"])
        c._side.restore(d["side"])
        c._per_rad.restore(d["per_rad"])
        c._views = int(d["views"])
        if d["ltd"] is not None:
            c._ltd = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:_GRANULE].astype(bool)
                               for h in d["ltd"]])
        c._pace.restore(d["pace"])
        c._push.restore(d["push"])
        for a, b in d["cmd"]:
            c._cmd.append((float(a), float(b)))
        c._at = None if d["at"] is None else float(d["at"])
        s = d["sums"]
        c._w, c._o, c._oo = float(s["w"]), float(s["o"]), float(s["oo"])
        c._c, c._cc, c._co = (np.asarray(s[k], dtype=float) for k in ("c", "cc", "co"))
        c.lag, c._gain, c._t = float(d["lag"]), (None if d["gain"] is None else float(d["gain"])), float(d["t"])
        return c
