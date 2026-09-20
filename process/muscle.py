"""Мышца: одно движение тела — закон один на все (руки сегодня; шея, суставы — завтра тем же объявлением).

Сверху мышце приходит не команда, а ПРЕДСКАЗАНИЕ того, что тело должно почувствовать (у рук — кривизна пути); мышца
тянет так, чтобы оно сбылось: `тяга = нужное чувство / прожитое усиление`. Чем тело отвечает на её тягу — усиление на
своём лаге — ПРОЖИТО, не объявлено: всякая безударная пара «тяга → прочувствованное» входит в бегущие суммы с
забыванием за `TAU_S` секунд мира; лаг — вершина корреляции по лагам, если она выступает над кривой (mean + σ),
усиление — МНК на этом лаге. Лаг и есть место мышцы в цепи движений: быстрая действует первой, медленная гасит её
отклонение от покоя (`Wheel`). ГРАНИЦУ мышца чувствует сама: как быстро менялось то, что она даёт телу почувствовать, пока
жилось без боли (`_rate`, девятый дециль) — быстрее этого свою ПРОИЗВОЛЬНУЮ тягу она не меняет (`ease`); рефлекс этой
границей не связан. ЧЕГО ЖДАТЬ, мышце говорит вид: связь «контекст → что тело потом почувствовало» живётся дельта-правилом
(`teach` · `expect`: так учится лазающее волокно мозжечка — ни матриц, ни истории кадров); пока тело везут, её учит
учитель, на своей езде — собственные поправки тела (ошибка между прочувствованным и ожидавшимся и есть то, что добавил
рефлекс; Kawato: feedback-error learning). Пока прожито меньше `MIN_LIVED` пар, мышца о себе не знает (`gain()` — None),
и зовущий даёт геометрическую единицу тела.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from core.primitives import Lived, vertex

MIN_LIVED = 30                       # пар, прежде чем ответ считается прожитым (та же мера, что у прожитых статистик тела)
TAU_S = 180.0                        # память мышцы, с мира — три минуты: пара старее забывается плавно, а не выпадает из окна
LAGS = np.arange(0.0, 0.91, 0.06)    # на каких лагах тело может отвечать тяге, с


class Muscle:
    __slots__ = ("_cmd", "_at", "_w", "_o", "_oo", "_c", "_cc", "_co", "lag", "_gain", "_rate", "_felt", "_want", "_ctx_w", "_ctx_n")

    def __init__(self) -> None:
        self._cmd: deque = deque()                   # (время, тяга) принятых пар — на длину самого долгого лага
        self._at = None                              # время последней принятой пары: суммы забывают временем мира
        # бегущие суммы с забыванием за TAU_S: вес, чувство, его квадрат; по лагам — тяга, её квадрат и произведение
        self._w = self._o = self._oo = 0.0
        self._c, self._cc, self._co = np.zeros(LAGS.size), np.zeros(LAGS.size), np.zeros(LAGS.size)
        self.lag = 0.0                               # τ: через сколько секунд тело отвечает тяге (прожито, не объявлено)
        self._gain = None                            # g: чувство = g·тяга на лаге τ; None, пока не прожито
        self._rate = Lived(TAU_S, MIN_LIVED)         # как быстро менялось прочувствованное, без боли, в секунду — граница мышцы
        self._felt = None                            # (часы, чувство) прошлой пары — из разности рождается скорость перемены
        self._want = None                            # (часы, нужное чувство) прошлой произвольной тяги (`ease`)
        self._ctx_w = None                           # прожитая связь «контекст → прочувствованное»: веса по входам контекста
        self._ctx_n = 0                              # сколько раз она правилась

    def feel(self, pull: float, felt: float, t: float, pain: bool) -> None:
        """Прожитая пара: `pull` — тяга в той единице, в которой ответ линеен (у рук — руль·скорость), `felt` — что тело
        почувствовало (у рук — поворот каналов), `t` — часы тела. Берётся всякая безударная пара: связь нелинейна (малая
        тяга почти не отвечает), и усиление, выученное без больших тяг, занижено (⊗ гейт согласия поля и каналов —
        `planning/rejected.md`). Читается на каждой паре: ни истории пар, ни расписания подгонки."""
        x, obs, t = float(pull), float(felt), float(t)
        if pain or x != x:
            self._felt = None
            return                                   # без тяги пары нет; удар пару не даёт
        if self._cmd and t - self._cmd[-1][0] > float(LAGS[-1]):
            self._cmd.clear()                        # пары шли не подряд (мышцу не кормили): через разрыв тягу не интерполируют
            self._felt = None
        if self._felt is not None and t > self._felt[0]:
            self._rate.add(abs(obs - self._felt[1]) / (t - self._felt[0]), t)
        self._felt = (t, obs)
        self._cmd.append((t, x))
        while len(self._cmd) > 1 and self._cmd[1][0] <= t - LAGS[-1]:
            self._cmd.popleft()                      # одна тяга не новее самого долгого лага — края интерполяции
        h = np.asarray(self._cmd, dtype=float)
        c = np.interp(t - LAGS, h[:, 0], h[:, 1])    # чем тянули за каждый лаг до этого чувства
        a = 0.0 if self._at is None else math.exp(-(t - self._at) / TAU_S)
        self._at = t
        self._w = a * self._w + 1.0
        self._o = a * self._o + obs
        self._oo = a * self._oo + obs * obs
        self._c = a * self._c + c
        self._cc = a * self._cc + c * c
        self._co = a * self._co + c * obs
        self._read()

    def _read(self) -> None:
        """Лаг и усиление из бегущих сумм — корреляция тяги с чувством на каждом лаге."""
        w = self._w
        if w < MIN_LIVED:
            return
        vc = self._cc / w - (self._c / w) ** 2
        vo = self._oo / w - (self._o / w) ** 2
        if float(vc[0]) < 1e-6 or vo < 1e-6:
            return                                   # покой без тяги: опознавать нечего
        cors = np.abs(self._co / w - (self._c / w) * (self._o / w)) / np.sqrt(np.maximum(vc, 1e-18) * vo)
        tau, peak, _j = vertex(LAGS, cors)           # вершина ландшафта лагов — тот же примитив, что у хода тела
        if not np.isfinite(peak) or peak < float(cors.mean()) + float(cors.std()):
            return                                   # пик не выступает над кривой — лаг не прожит
        cc = float(np.interp(tau, LAGS, self._cc))
        if cc <= 1e-9:
            return
        self.lag = float(tau)
        self._gain = float(np.interp(tau, LAGS, self._co)) / cc

    def gain(self) -> "float | None":
        return self._gain

    def teach(self, ctx, felt: float, share: float) -> None:
        """Прожито: при контексте `ctx` тело потом почувствовало `felt`. Дельта-правило — связь правится на долю
        `share` ошибки между прочувствованным и тем, что контекст предсказывал; шаг нормирован силой самого контекста."""
        x = np.asarray(ctx, dtype=np.float64)
        if self._ctx_w is None or self._ctx_w.size != x.size:
            self._ctx_w, self._ctx_n = np.zeros(x.size), 0
        n2 = float(x @ x)
        if n2 > 1e-12 and felt == felt:
            self._ctx_w += float(share) * (float(felt) - float(self._ctx_w @ x)) * x / n2
            self._ctx_n += 1

    def expect(self, ctx) -> "float | None":
        """Что тело почувствует по этому контексту; None, пока связь не прожита."""
        if self._ctx_w is None or self._ctx_n < MIN_LIVED:
            return None
        x = np.asarray(ctx, dtype=np.float64)
        return float(self._ctx_w @ x) if x.size == self._ctx_w.size else None

    def ease(self, wanted: float, per: float, t: float) -> float:
        """Произвольная тяга меняется не быстрее, чем тело жило без боли: `wanted` — нужное чувство на единицу `per` (у
        рук — кривизна, `per` — ход: вместе они поворот каналов), `t` — часы тела. → `wanted`, подведённое к прошлому
        нужному не дальше прожитой скорости перемены. Границы нет (не прожита, тело стоит) — как спрошено."""
        w, t = float(wanted), float(t)
        lim = self._rate.percentile(90)
        if lim is not None and per == per and per > 0.0 and self._want is not None and t > self._want[0]:
            room = lim * (t - self._want[0]) / float(per)
            w = min(max(w, self._want[1] - room), self._want[1] + room)
        self._want = (t, w)
        return w

    def pull(self, wanted: float, fallback: float) -> float:
        """Тяга под нужное чувство: `wanted / g`; пока усиления нет — `fallback` (геометрическая единица зовущего). БЕЗ
        зажима: слагаемые складываются в единице чувства и зажимаются раз, у выдачи — два зажатых по отдельности
        слагаемых гасили друг друга в ноль."""
        g = self._gain
        if g is None or abs(g) < 1e-6:
            return float(fallback)
        return float(wanted) / g

    # ── связка ──
    def to_dict(self) -> dict:
        return {"cmd": [[float(a), float(b)] for a, b in self._cmd], "at": self._at,
                "sums": {"w": self._w, "o": self._o, "oo": self._oo,
                         "c": self._c.tolist(), "cc": self._cc.tolist(), "co": self._co.tolist()},
                "lag": float(self.lag), "gain": self._gain, "rate": self._rate.to_list(),
                "ctx_w": None if self._ctx_w is None else [float(a) for a in self._ctx_w], "ctx_n": int(self._ctx_n)}

    @classmethod
    def from_dict(cls, d: dict) -> "Muscle":
        m = cls()
        for a, b in d["cmd"]:
            m._cmd.append((float(a), float(b)))
        m._at = None if d["at"] is None else float(d["at"])
        s = d["sums"]
        m._w, m._o, m._oo = float(s["w"]), float(s["o"]), float(s["oo"])
        m._c, m._cc, m._co = (np.asarray(s[k], dtype=float) for k in ("c", "cc", "co"))
        m.lag, m._gain = float(d["lag"]), (None if d["gain"] is None else float(d["gain"]))
        m._rate.restore(d["rate"])
        m._ctx_w = None if d["ctx_w"] is None else np.asarray(d["ctx_w"], dtype=np.float64)
        m._ctx_n = int(d["ctx_n"])
        return m
