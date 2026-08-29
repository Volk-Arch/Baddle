"""ВНУТРЕННИЙ ГЛАЗ — стоячее ретинотопное поле, в котором образ КОПИТСЯ фиксациями.

⭐⭐⭐⭐⭐ ЗАЧЕМ ОН ЕСТЬ. Глаз меряет 4400 комплексных мод за фиксацию, а до субстрата доходили 24
числа — и те не фазы, а энергии, переодетые в углы (`slot_phases` начинается с `a = np.abs(z)`).
Дальше эти 24 входили в поле из ШЕСТИДЕСЯТИ ЧЕТЫРЁХ осцилляторов, где живут заодно речь, вера,
тело и моторика. Образу негде было лежать: срез в 183 раза, а за ним понятийное поле, а не карта.
У зверя ровно наоборот — сетчатка → V1 РАСШИРЯЕТ, и образ живёт в ретинотопной карте, к понятиям
сходясь много позже.

⊙⊙⊙⊙ ТРИ ЗАКОНА, И НИ ОДИН НЕ ЕСТЬ НОВАЯ МАТЕМАТИКА:

  АДРЕС ЕСТЬ АКТ. Глаз меряет в направлениях ОТ ВЗГЛЯДА; поле держит их в направлениях ТЕЛА:
    `body = gaze + ecc·(cos α, sin α)`. Тогда «объект есть то, что не меняется, когда меняюсь я»
    становится тождеством адреса, а не отдельным механизмом. Разметка взята У ГЛАЗА (`ecc_of`,
    `_alpha`) — второй правды о теле не заводится.

  ТОЛКАЕТ НЕОБЪЯСНЁННОЕ, А НЕ ВХОД. Та же физика, что у `belief_core.track`: поле СТОИ́Т, а
    двигает его ОСТАТОК — доля измерения, которой поле ещё не держит. Клетка, где поле уже право,
    не шевелится; клетка, где мир стал другим, уезжает целиком. Гистерезис тут ФИЗИКА, а не
    правило: ни бара, ни постоянной. Первый взгляд пишет полностью, потому что пустому полю
    остаток равен единице ТОЖДЕСТВЕННО.

  СВЕДЕ́НИЕ КАНДИДАТОВ ЕСТЬ СОПЕРНИЧЕСТВО. Наружу поле отдаёт СУММУ ФАЗОРОВ (`superpose` из
    примитивов дома), а не сумму модулей: согласные клетки складываются, несогласные гасят друг
    друга, и усиление выходит КОГЕРЕНТНОСТЬЮ — настоящей мерой «насколько тут одно и то же», а не
    энергией. Сумма модулей фазу убивает по построению, и мерено, что через неё дальность не
    проходит (r = +0.058).

⚠ ЧЕГО ЗДЕСЬ НЕТ И ЧТО НАДО НАЗЫВАТЬ ПРЯМО: поле держит направления ТЕЛА, а тело ЕДЕТ. Пока
кузов не двигался, адрес верен; при движении мир уезжает по полю, и это ровно перенос (роадмап ⑨),
которого тут нет. Забвения по времени тоже нет — и не заводится постоянной: устаревшее вытесняется
тем же остатком, как только клетка снова окажется под взглядом.
"""
from __future__ import annotations

import numpy as np

from adapters.eye import ORIENTS, SECTORS, TWO_PI, _BAND_EDGES, default_eye


class InnerEye:
    """Ретинотопное поле в направлениях ТЕЛА. Клетки те же, что у глаза; центр — ось тела."""

    __slots__ = ("eye", "V", "hue", "n", "_ecc", "_alpha", "_ext", "_width", "_addr")

    def __init__(self, eye=None):
        self.eye = eye if eye is not None else default_eye()
        r, sp = self.eye.rings, self.eye.spokes
        self.V = np.zeros((r, sp, ORIENTS), dtype=np.complex64)     # моды, которые поле держит
        self.hue = np.zeros((r, sp), dtype=np.complex64)            # оппонентность тех же клеток
        self.n = np.zeros((r, sp), dtype=np.int32)                  # сколько фиксаций сюда писало
        self._ecc = np.asarray(self.eye.ecc_of(), dtype=float)      # эксцентриситеты колец — у ТЕЛА
        self._alpha = np.asarray(self.eye._alpha, dtype=float)      # азимуты спиц — у ТЕЛА
        self._ext = float(self._ecc[-1])
        edge = np.asarray(self.eye._ang[1], dtype=float)            # границы колец — у ТЕЛА
        self._width = np.diff(edge)                                 # (RINGS,) рад — ширина кольца
        self._addr: dict = {}

    # ── адрес ────────────────────────────────────────────────────────────────
    def _address(self, gaze) -> tuple:
        """КУДА В ПОЛЕ ЛОЖИТСЯ КАЖДАЯ КЛЕТКА СЕТЧАТКИ при данном взгляде — и НАСКОЛЬКО МИМО.

        ⊙ Сложение углов взято У САМОГО ГЛАЗА: `_grid` складывает `gaze` с оффсетом клетки в той же
        касательной плоскости. Своей второй геометрии здесь не заводится — иначе поле и глаз
        разошлись бы ровно в том, ради чего поле есть.
        ⊙ Промах нужен потому, что клетка поля крупнее клетки сетчатки: измерение попадает НЕ В
          ЦЕНТР, и несущую надо перенести — ровно как это делает `_gather` внутри глаза."""
        key = (round(float(gaze[0]), 6), round(float(gaze[1]), 6))
        got = self._addr.get(key)
        if got is not None:
            return got
        ex, al = self._ecc, self._alpha
        bx = float(gaze[0]) + ex[:, None] * np.cos(al)[None, :]
        by = float(gaze[1]) + ex[:, None] * np.sin(al)[None, :]
        ecc_b = np.hypot(bx, by)
        ang_b = np.arctan2(by, bx) % TWO_PI
        ring = np.abs(ecc_b[:, :, None] - ex[None, None, :]).argmin(axis=2)
        d = np.abs(((ang_b[:, :, None] - al[None, None, :] + np.pi) % TWO_PI) - np.pi)
        spoke = d.argmin(axis=2)
        inside = ecc_b <= self._ext
        cx = ex[ring] * np.cos(al[spoke])                  # центр НАЗНАЧЕННОЙ клетки поля
        cy = ex[ring] * np.sin(al[spoke])
        off = np.stack([bx - cx, by - cy], axis=-1)        # промах измерения мимо центра, рад
        out = (ring, spoke, inside, off)
        if len(self._addr) < 256:
            self._addr[key] = out
        return out

    def _offsets(self, gaze) -> np.ndarray:
        return self._address(gaze)[3]

    # ── письмо ───────────────────────────────────────────────────────────────
    def write(self, sight) -> dict:
        """ФИКСАЦИЯ КЛАДЁТ СВОИ МОДЫ ТУДА, КУДА СМОТРЕЛА. Двигает ОСТАТОК, а не вход.

        Возвращает то, чем эта запись судится: сколько клеток тронуто, сколько из них НОВЫХ и
        каков был средний остаток (мера «сколько мир сказал сверх того, что поле уже держало»)."""
        z = np.asarray(sight.z)
        seen = np.asarray(sight.seen, dtype=bool)
        ring, spoke, inside, _off = self._address(sight.gaze)
        take = seen & inside
        if not take.any():
            return {"cells": 0, "fresh": 0, "residual": 0.0, "collapse": 0.0}
        rr, ss = ring[take], spoke[take]
        # ⊗⊗⊗⊗ МНОГО КЛЕТОК СЕТЧАТКИ ПОПАДАЮТ В ОДНУ КЛЕТКУ ПОЛЯ, И ЭТО НЕ КРАЙНИЙ СЛУЧАЙ, А
        # ПРАВИЛО. Взгляд в сторону кладёт свою ПЛОТНУЮ фовею туда, где у поля разметка тела
        # грубая: одна фиксация в 11° сводила 484 измерения в 137 клеток. Первая редакция
        # толкала их `np.add.at`'ом ПООЧЕРЁДНО, каждое от ОДНОГО И ТОГО ЖЕ старого значения, —
        # то есть клетка получала СУММУ двадцати пушей и улетала в разы. Мерено: ранг с эталоном
        # в фовеальной полосе падал до 0.00 при +0.9998 у прямого взгляда.
        # ⊙ Верно — СУПЕРПОЗИЦИЯ: много измерений одного направления суть одно измерение, взятое
        #   суммой ФАЗОРОВ (согласные складываются, несогласные гасятся), и толчок делается ОДИН.
        # ⚠⚠ НО СКЛАДЫВАТЬ НАДО В ОДНОЙ ТОЧКЕ, А НЕ В РАЗНЫХ. У соседних клеток НЕСУЩАЯ ФАЗА
        # разная — она говорит, где штрих стои́т ВНУТРИ рецептивного поля, — и плоская сумма
        # фазоров их гасит: мерено, ранг с эталоном в полосе окрестности 0.435 → 0.295.
        # ⊙ Глаз уже умеет верно: в `_gather` ядро стои́т в целом отсчёте, а НЕСУЩАЯ переносится
        #   в истинный центр клетки — `resp *= exp(i·k·(δx·cosθ + δy·sinθ))`, плоская волна.
        #   Здесь то же самое и по той же формуле, только δ есть угловой промах измерения мимо
        #   центра клетки ПОЛЯ, а `k` берётся у ширины кольца поля: `π / w`.
        d_ang = self._offsets(sight.gaze)[take]                 # (N, 2) рад — промах мимо центра
        w = np.maximum(self._width[ring[take]], 1e-9)           # ширина кольца ПОЛЯ, рад
        ramp = (np.pi / w)[:, None] * (d_ang[:, 0:1] * np.cos(self.eye._theta)[None, :]
                                       + d_ang[:, 1:2] * np.sin(self.eye._theta)[None, :])
        zt = (z[take] * np.exp(1j * ramp)).astype(np.complex64)
        acc = np.zeros_like(self.V)
        cnt = np.zeros(self.V.shape[:2], dtype=np.int32)
        np.add.at(acc, (rr, ss), zt)
        np.add.at(cnt, (rr, ss), 1)
        hit = cnt > 0
        meas = acc[hit] / cnt[hit][:, None]
        held = self.V[hit]
        # ⊙ ОСТАТОК — доля измерения, которой поле ещё не держит. У пустой клетки он ЕДИНИЦА по
        #   построению (|held| = 0), поэтому первый взгляд пишет целиком и без особого случая.
        num = np.abs(meas - held).sum(axis=1)
        den = np.abs(meas).sum(axis=1) + np.abs(held).sum(axis=1) + 1e-12
        mu = np.clip(num / den, 0.0, 1.0)[:, None]
        fresh = int((self.n[hit] == 0).sum())
        self.V[hit] = (held + mu * (meas - held)).astype(np.complex64)
        if getattr(sight, "hue", None) is not None:
            hacc = np.zeros(self.V.shape[:2], dtype=np.complex64)
            np.add.at(hacc, (rr, ss), np.asarray(sight.hue)[take].astype(np.complex64))
            hmeas = hacc[hit] / cnt[hit]
            self.hue[hit] = (self.hue[hit] + mu[:, 0] * (hmeas - self.hue[hit])).astype(np.complex64)
        self.n[hit] += 1
        return {"cells": int(hit.sum()), "fresh": fresh, "residual": float(mu.mean()),
                "collapse": float(int(take.sum()) / max(int(hit.sum()), 1))}

    # ── чтения ───────────────────────────────────────────────────────────────
    @property
    def written(self) -> np.ndarray:
        """(RINGS, SPOKES) bool — клетки, в которые хоть одна фиксация написала."""
        return self.n > 0

    @property
    def coverage(self) -> float:
        """Доля поля тела, которую образ уже держит. Это и есть «сколько я вижу внутренним глазом»."""
        return float(self.written.mean())

    def slot(self) -> tuple:
        """(BANDS×SECTORS,) фаза ⊕ КОГЕРЕНТНОСТЬ — СУПЕРПОЗИЦИЯ поля по полосе × сектору азимута.

        ⊙ Сумма ФАЗОРОВ, а не модулей: `angle(Σ z)` есть примитив дома, и он же есть оседание —
        согласные клетки складываются, несогласные гасятся. Усиление тогда не энергия, а
        КОГЕРЕНТНОСТЬ `|Σz| / Σ|z|`: «насколько тут одно и то же», величина безразмерная и с
        собственным смыслом. Прежний слот отдавал энергию ДВАЖДЫ — и фазой, и усилением (обе
        монотонны по одной сумме модулей)."""
        sec_of = (np.arange(self.V.shape[1]) * SECTORS) // self.V.shape[1]
        ph, co = [], []
        for a, b in zip(_BAND_EDGES[:-1], _BAND_EDGES[1:]):
            for c in range(SECTORS):
                v = self.V[a:b, sec_of == c]
                tot = complex(v.sum())
                mag = float(np.abs(v).sum())
                ph.append(np.angle(tot) % TWO_PI if mag > 1e-12 else 0.0)
                co.append(abs(tot) / mag if mag > 1e-12 else 0.0)
        return np.asarray(ph), np.asarray(co)

    def reset(self) -> None:
        self.V[...] = 0
        self.hue[...] = 0
        self.n[...] = 0
