"""Cerebellum — ОЖИДАЕМОЕ ЧУВСТВО СОБСТВЕННОГО АКТА против прожитого, три прожитые статистики, ни одной константы.

⊙ ЧТО ЭТО (09-15, Игорь: «мозжечок не надо строить?» — теперь есть и писатель, и читатель). Мозжечок не хранит карту и
не решает, куда ехать; он знает, КАК тело отвечает на свой акт, и мерит невязку между ожиданием и прожитым:
  · СКОРОСТЬ — между двумя чтениями стоячего поля тело интегрирует отолиты (`Body.v += g_lon·dt`, `stream.py`): это его
    ожидание своей скорости. Ход, прочитанный глазом, — притязание. Их невязка имеет прожитую ширину (дрожание тела на
    ходу без удара, девятый дециль); притязание за этой шириной — ложь глаза (наплыв стены читался как 16 м/с при
    отолитах в нуле, пятый живой прогон 09-15), и скорость остаётся за отолитами. Так же ядра мозжечка сводят
    вестибуляр с потоком и объявляют конфликт, когда они расходятся сильнее привычного.
  · РУЛЬ — поворот тела на свой руль: ожидаемая скорость курса = g·руль·скорость НА ЛАГЕ τ (руль отвечает не сразу:
    τ — кросс-корреляция команды с поворотом, пик над разбросом кривой; взято у старого мозжечка 2a9da82a, у которого лаг
    был, а входа не было), g — наименьшие квадраты по сдвинутым на τ парах (применённый руль, поворот вестибуляра); под автопилотом
    пары дают руки водителя ⊕ тот же поворот — пассажир учит машину, глядя на руки и чувствуя поворот. Читатель — руль:
    нужная кривизна пути κ → руль = κ/g вместо геометрической единицы «полный руль — радиус в высоту глаза»; невязка
    «ждал поворот X — мир дал Y» — «мир не слушается» (занос, упор), читается агентностью.
  · БОКОВОЙ БРОСОК — на каком боковом броске тело обычно ездит без удара (девятый дециль последних 36 с): предел педали
    — скорость, при которой κ·v² не выше прожитого. Не максимум: один всплеск 8.5 м/с² на круге автопилота держал
    педаль на полном ходу весь прогон (пятый прогон).
⊗ Прежний мозжечок (снесён 09-14) предсказывал ощущение по `Body.pub`, которого никто не писал с 08-28; этот пишется
  тонким путём каждый тик (применённый акт ⊕ вестибуляр из закона источника) и читается телом, рулём и педалью.
⊙ Статистика — по своей истории (deque на 36 с тонких тиков); пока прожито меньше `MIN_LIVED` образцов, орган
  молчит (`None`), и читатель живёт без него: скорость — от глаза, руль — геометрической единицей, педаль — полхода.
"""
from __future__ import annotations

from collections import deque

import numpy as np

MIN_LIVED = 30          # образцов, прежде чем статистика считается прожитой (та же мера, что у нормы шага места)
WINDOW = 600            # тонких тиков истории — 36 с при 60 мс


class Cerebellum:
    __slots__ = ("_v_resid", "_lat", "_turn", "_turn_resid", "eye_refused", "turn_resid", "lag", "_gain", "_t")

    def __init__(self) -> None:
        self._v_resid: deque = deque(maxlen=WINDOW)     # |глаз − отолиты| по скорости, прожито без удара
        self._lat: deque = deque(maxlen=WINDOW)         # |g_lat| без удара
        self._turn: deque = deque(maxlen=WINDOW)        # (время, руль·скорость, поворот) без удара — пары для усиления и лага
        self._turn_resid: deque = deque(maxlen=WINDOW)  # |ждал − прожил| поворота — ширина ответа руля
        self.eye_refused = 0                            # прибор: сколько притязаний глаза отолиты отвергли
        self.turn_resid = 0.0                           # последняя невязка поворота: ждал − прожил, рад/с
        self.lag = 0.0                                  # τ: через сколько секунд поворот отвечает рулю (прожито, не объявлено)
        self._gain = None                               # g: поворот = g·руль·скорость на лаге τ; None, пока не прожито
        self._t = 0.0                                   # часы органа — сумма dt тонких тиков

    # ── скорость ──
    def speed(self, v_oto: float, v_eye: float, crashed: bool) -> float:
        """Скорость тела после чтения глаза: притязание глаза принимается, если его невязка с отолитами в прожитой
        ширине (девятый дециль без удара); иначе — отолиты. Пока ширина не прожита — глаз (ему нечего противопоставить)."""
        if v_oto != v_oto:
            return float(v_eye)                  # у тела нет ожидания (рождение, сон): притязание глаза и есть скорость — векция
        resid = abs(float(v_eye) - float(v_oto))
        if not crashed:
            self._v_resid.append(resid)          # в историю входит ВСЯ прожитая невязка, принятая и нет: ширина, знающая
        if len(self._v_resid) >= MIN_LIVED:      #   лишь принятое, сужалась храповиком (смоук: 312 отказов из 470 на записи)
            from core.phase_memory import adaptive_resonance_threshold
            width = adaptive_resonance_threshold(np.asarray(self._v_resid, dtype=float), sigma_k=2.0 * 1.4826,
                                                 min_samples=MIN_LIVED, robust=True)   # медиана + 2σ по MAD — как норма шага места
            if resid > width:
                self.eye_refused += 1
                return float(v_oto)
        return float(v_eye)

    # ── боковой бросок ──
    def feel_lateral(self, g_lat: float, crashed: bool) -> None:
        if not crashed:
            self._lat.append(abs(float(g_lat)))

    def lateral_limit(self) -> "float | None":
        """На каком боковом броске тело обычно ездит без удара — предел педали (м/с²); None, пока не прожито."""
        if len(self._lat) < MIN_LIVED:
            return None
        return float(np.percentile(np.asarray(self._lat, dtype=float), 90))

    # ── руль ──
    def learn_turn(self, steer: float, v: float, yaw_rate: float, dt: float, crashed: bool) -> None:
        """Пара (время, руль·скорость, прожитый поворот). Лаг и усиление подгоняются каждые MIN_LIVED пар по окну:
        τ — кросс-корреляция команды с поворотом по лагам 0…0.9 с, пик принимается, если выступает над разбросом самой
        кривой (mean + σ — правило старого мозжечка, 2a9da82a); g — наименьшие квадраты по парам, сдвинутым на τ."""
        self._t += float(dt)
        x = float(steer) * float(v)
        if crashed or v != v:
            return                                   # без скорости пары нет
        self._turn.append((self._t, x, float(yaw_rate)))
        if self._gain is not None and abs(x) > 1e-3:
            self.turn_resid = self.expect_turn() - float(yaw_rate)
            self._turn_resid.append(abs(self.turn_resid))
        if len(self._turn) >= MIN_LIVED and len(self._turn) % MIN_LIVED == 0:
            self._fit()

    def _fit(self) -> None:
        a = np.asarray(self._turn, dtype=float)
        tt, cmd, obs = a[:, 0], a[:, 1], a[:, 2]
        if float(cmd.std()) < 1e-3 or float(obs.std()) < 1e-3:
            return                                      # прямая без руля: опознавать нечего
        lags = np.arange(0.0, 0.91, 0.06)
        cors = np.nan_to_num(np.array([abs(float(np.corrcoef(np.interp(tt - L, tt, cmd), obs)[0, 1])) for L in lags]))
        j = int(np.argmax(cors))
        if not np.isfinite(cors[j]) or cors[j] < float(cors.mean()) + float(cors.std()):
            return                                      # пик не выступает над кривой — лаг не прожит
        tau = float(lags[j])
        if 0 < j < len(lags) - 1:                       # параболическое уточнение между лагами
            d = (cors[j - 1] - cors[j + 1]) / (2.0 * (cors[j - 1] - 2.0 * cors[j] + cors[j + 1]) + 1e-9)
            tau += float(np.clip(d, -1.0, 1.0)) * 0.06
        c_at = np.interp(tt - tau, tt, cmd)             # что командовали за τ до прожитого поворота
        den = float((c_at ** 2).sum())
        if den <= 1e-9:
            return
        self.lag = tau
        self._gain = float((c_at * obs).sum() / den)

    def expect_turn(self) -> float:
        """Ожидаемый поворот сейчас: g · (руль·скорость) на τ раньше."""
        if self._gain is None or len(self._turn) < 2:
            return 0.0
        a = np.asarray(self._turn, dtype=float)
        return float(self._gain) * float(np.interp(self._t - self.lag, a[:, 0], a[:, 1]))

    def turn_gain(self) -> "float | None":
        return self._gain

    def turn_answered(self) -> "float | None":
        """Насколько мир ответил на руль ∈ [−1, 1]: 1 — невязка нулевая, 0 — на ширине прожитого, ниже — «не слушается»;
        None, пока ширина не прожита. Читает агентность руля (тот же вход, что ответ педали)."""
        if self._gain is None or len(self._turn_resid) < MIN_LIVED:
            return None
        width = float(np.percentile(np.asarray(self._turn_resid, dtype=float), 90))
        if width <= 1e-9:
            return 1.0
        return float(np.clip(1.0 - abs(self.turn_resid) / width, -1.0, 1.0))

    def steer_for(self, kappa: float, fallback: float) -> float:
        """Руль под нужную кривизну пути κ: нужный поворот κ·v, руль = κ·v / (g·v) = κ/g — от скорости не зависит; единица тела,
        выученная на своих актах; пока усиления нет — `fallback` (геометрическая единица зовущего)."""
        g = self.turn_gain()
        if g is None or abs(g) < 1e-6:
            return float(fallback)
        return float(np.clip(float(kappa) / g, -1.0, 1.0))

    # ── связка ──
    def to_dict(self) -> dict:
        return {"v_resid": [float(x) for x in self._v_resid], "lat": [float(x) for x in self._lat],
                "turn": [[float(a), float(b), float(c)] for a, b, c in self._turn],
                "turn_resid": [float(x) for x in self._turn_resid],
                "lag": float(self.lag), "gain": self._gain, "t": float(self._t)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        for x in d["v_resid"]:
            c._v_resid.append(float(x))
        for x in d["lat"]:
            c._lat.append(float(x))
        for a, b, y in d["turn"]:
            c._turn.append((float(a), float(b), float(y)))
        for x in d["turn_resid"]:
            c._turn_resid.append(float(x))
        c.lag, c._gain, c._t = float(d["lag"]), (None if d["gain"] is None else float(d["gain"])), float(d["t"])
        return c
