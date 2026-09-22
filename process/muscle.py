"""Мышца: одно движение тела — закон один на все (руки сегодня; шея, суставы — завтра тем же объявлением).

Сверху мышце приходит не команда, а ПРЕДСКАЗАНИЕ того, что тело должно почувствовать (у рук — кривизна пути); мышца
тянет так, чтобы оно сбылось: `тяга = нужное чувство / прожитое усиление`. Чем тело отвечает на её тягу — усиление на
своём лаге — ПРОЖИТО, не объявлено: всякая безударная пара «тяга → прочувствованное» входит в бегущие суммы с
забыванием за `TAU_S` секунд мира; лаг — вершина корреляции по лагам, если она выступает над кривой (mean + σ),
усиление — МНК на этом лаге. Лаг и есть место мышцы в цепи движений: быстрая действует первой, медленная гасит её
отклонение от покоя (`Wheel`). ЧЕГО ЖДАТЬ, мышце говорит вид: связь «контекст → что тело потом почувствовало» живётся дельта-правилом
(`teach` · `expect`: так учится лазающее волокно мозжечка — ни матриц, ни истории кадров; РАЗМЕР посула мышца сверяет с
прожитым: отношение прочувствованного к обещанному по всем прожитым парам — малый шаг правила в широком контексте учит знак
раньше величины, живьём 09-20 посул был верен знаком и втрое мал); пока тело везут, её учит
учитель, на своей езде — собственные поправки тела (ошибка между прочувствованным и ожидавшимся и есть то, что добавил
рефлекс; Kawato: feedback-error learning). Пока прожито меньше `MIN_LIVED` пар, мышца о себе не знает (`gain()` — None),
и зовущий даёт геометрическую единицу тела.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from core.primitives import vertex

MIN_LIVED = 30                       # пар, прежде чем ответ считается прожитым (та же мера, что у прожитых статистик тела)
TAU_S = 180.0                        # память мышцы, с мира — три минуты: пара старее забывается плавно, а не выпадает из окна
LAGS = np.arange(0.0, 0.91, 0.06)    # на каких лагах тело может отвечать тяге, с


class Muscle:
    __slots__ = ("_cmd", "_at", "_w", "_o", "_oo", "_c", "_cc", "_co", "lag", "_gain", "_ctx_w", "_ctx_n", "_said2", "_said_felt", "debt")

    def __init__(self) -> None:
        self._cmd: deque = deque()                   # (время, тяга) принятых пар — на длину самого долгого лага
        self._at = None                              # время последней принятой пары: суммы забывают временем мира
        # бегущие суммы с забыванием за TAU_S: вес, чувство, его квадрат; по лагам — тяга, её квадрат и произведение
        self._w = self._o = self._oo = 0.0
        self._c, self._cc, self._co = np.zeros(LAGS.size), np.zeros(LAGS.size), np.zeros(LAGS.size)
        self.lag = 0.0                               # τ: через сколько секунд тело отвечает тяге (прожито, не объявлено)
        self._gain = None                            # g: чувство = g·тяга на лаге τ; None, пока не прожито
        self._ctx_w = None                           # прожитая связь «контекст → прочувствованное»: веса по входам контекста
        self._ctx_n = 0                              # сколько раз она правилась
        self._said2 = self._said_felt = 0.0          # прожитые суммы «обещанное²» и «обещанное × прочувствованное» — размер посула
        self.debt = 0.0                              # ДОЛГ АКТА: что тяга должна была дать телу и не дала, в единице ∫чувства (`owe`)

    def feel(self, pull: float, felt: float, t: float, pain: bool) -> None:
        """Прожитая пара: `pull` — тяга в той единице, в которой ответ линеен (у рук — руль·скорость), `felt` — что тело
        почувствовало (у рук — поворот каналов), `t` — часы тела. Берётся всякая безударная пара: связь нелинейна (малая
        тяга почти не отвечает), и усиление, выученное без больших тяг, занижено (⊗ гейт согласия поля и каналов —
        `planning/rejected.md`). Читается на каждой паре: ни истории пар, ни расписания подгонки."""
        x, obs, t = float(pull), float(felt), float(t)
        if pain or x != x:
            return                                   # без тяги пары нет; удар пару не даёт
        if self._cmd and t - self._cmd[-1][0] > float(LAGS[-1]):
            self._cmd.clear()                        # пары шли не подряд (мышцу не кормили): через разрыв тягу не интерполируют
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

    def owe(self, pull: float, felt: float, dt: float) -> float:
        """ДОЛГ АКТА — «тяну, а тело не отвечает» (Игорь 09-21: «упёрся — не газуй дальше, попробуй другое»; у рыбы
        несбывшийся акт копят астроциты, и они же его гасят — Mu et al. 2019; у зверя порог ухода держит поясная кора).
        Чего тяга должна была дать по прожитому усилению и чего тело вдоль неё НЕ дочувствовало, копится — односторонне:
        тело, которое отвечает, долг отдаёт само. Единица — интеграл чувства (у ног м/с, у рук и шеи рад). Порог — не
        здесь: его знает потребитель, в прожитой мере того же рода. Пока усиление не прожито — или прожито НЕ В СТОРОНУ
        тяги (не положительно: пары пока говорят, что тяга даёт обратное), — долга нет: иначе он копился бы от самого
        ответа тела (09-22: молодое усиление ног −0.12 из ноги учителя — всякая своя нога пятилась со старта)."""
        g = self._gain
        if g is not None and g > 0.0:
            want = g * float(pull)
            self.debt = max(0.0, self.debt + (abs(want) - math.copysign(1.0, want) * float(felt)) * float(dt))
        return self.debt

    def forgive(self) -> None:
        """Акт удался (или мышца отдана чужим рукам) — долга нет."""
        self.debt = 0.0

    def teach(self, ctx, felt: float, share: float) -> None:
        """Прожито: при контексте `ctx` тело потом почувствовало `felt`. Дельта-правило — связь правится на долю
        `share` ошибки между прочувствованным и тем, что контекст предсказывал; шаг нормирован силой самого контекста."""
        x = np.asarray(ctx, dtype=np.float64)
        if self._ctx_w is None or self._ctx_w.size != x.size:
            self._ctx_w, self._ctx_n = np.zeros(x.size), 0
        n2 = float(x @ x)
        if n2 > 1e-12 and felt == felt:
            said = float(self._ctx_w @ x)                    # что связь обещала ДО того, как этот путь её поправил
            self._said2 += said * said
            self._said_felt += said * float(felt)
            self._ctx_w += float(share) * (float(felt) - said) * x / n2
            self._ctx_n += 1

    def expect(self, ctx) -> "float | None":
        """Что тело почувствует по этому контексту; None, пока связь не прожита."""
        if self._ctx_w is None or self._ctx_n < MIN_LIVED or not self._said_felt > 0.0:
            return None                              # связь не прожита — или обещанное ещё не сходилось с прочувствованным
        x = np.asarray(ctx, dtype=np.float64)
        if x.size != self._ctx_w.size:
            return None
        return float(self._ctx_w @ x) * self._said_felt / self._said2   # посул в прожитом размере

    def pull(self, wanted: float, fallback: float) -> float:
        """Тяга под нужное чувство: `wanted / g`; пока усиления нет или оно прожито не в сторону тяги (не положительно —
        тянуть по нему значило бы тянуть наоборот) — `fallback` (геометрическая единица зовущего). БЕЗ зажима: слагаемые
        складываются в единице чувства и зажимаются раз, у выдачи — два зажатых по отдельности слагаемых гасили друг друга
        в ноль."""
        g = self._gain
        if g is None or not g > 1e-6:
            return float(fallback)
        return float(wanted) / g

    # ── связка ──
    def to_dict(self) -> dict:
        return {"cmd": [[float(a), float(b)] for a, b in self._cmd], "at": self._at,
                "sums": {"w": self._w, "o": self._o, "oo": self._oo,
                         "c": self._c.tolist(), "cc": self._cc.tolist(), "co": self._co.tolist()},
                "lag": float(self.lag), "gain": self._gain,
                "ctx_w": None if self._ctx_w is None else [float(a) for a in self._ctx_w], "ctx_n": int(self._ctx_n),
                "said": [float(self._said2), float(self._said_felt)]}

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
        m._ctx_w = None if d["ctx_w"] is None else np.asarray(d["ctx_w"], dtype=np.float64)
        m._ctx_n = int(d["ctx_n"])
        m._said2, m._said_felt = float(d["said"][0]), float(d["said"][1])
        return m
