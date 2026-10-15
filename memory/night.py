"""СОН — СОСТОЯНИЕ дома, флип-флоп взаимного торможения сна и бодрствования (Saper, Chou & Scammell 2001; Phillips &
Robinson 2007) в сокращённой форме двухпроцессной модели (Daan, Beersma & Borbély 1984): дом засыпает, когда давление S
дошло до верхнего порога H(h), и просыпается, когда оно упало до нижнего L(h); H и L — одна суточная волна со сдвигом
(гистерезис флип-флопа). Вход мира тянет сторону бодрствования (восходящая ретикулярная система — Moruzzi & Magoun 1949):
полный вход — весь размах давления, кормленный миром дом не засыпает, спящий просыпается. Давление — чтение среды
(`BeliefCore.pressure`, SHY): во сне его снимает масштабирование среды, потому что двери закрыты и учить нечему. Сутки —
фаза дома (24 ч — биологическая постоянная); её ставит свет мира (`entrain`), у дома без источника — часы стены."""
from __future__ import annotations

import datetime as _dt
import math

DAY_S = 24 * 3600                # сутки, с
#: пороги давления, доля: средние верхний и нижний и размах их суточной волны — Daan, Beersma & Borbély 1984 (0.67 · 0.17 ·
#:   0.12 в единице S, 0…1), названы биологией до замера
H0, L0, C_AMP = 0.67, 0.17, 0.12
#: час, когда суточная волна порогов ниже всего, — середина сна (минимум температуры тела под утро — Czeisler et al. 1980)
NADIR_H = 3.0


def _wall_day_s() -> float:
    """Час стены, с от полуночи, — свет мира дома без источника."""
    now = _dt.datetime.now()
    return float(now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6)


class Night:
    """Сон одного дома: сторона флип-флопа (`asleep`) и фаза суток (`day_s`, с от полуночи)."""

    def __init__(self, day_s: "float | None" = None):
        self.asleep = False
        self.day_s = _wall_day_s() if day_s is None else float(day_s) % DAY_S

    def entrain(self, day_s: float) -> None:
        """Свет мира ставит фазу суток — час `day_s`, с от полуночи: запись или мир прибора объявляет свои часы (захват
        ритма светом — Pittendrigh & Daan 1976)."""
        self.day_s = float(day_s) % DAY_S

    def moment(self, S: float, aroused: float, dt: float) -> bool:
        """Миг флип-флопа за `dt` с мира: давление `S` против порогов часа, поднятых входом мира `aroused` (доля полного);
        сутки идут. → спит ли дом."""
        c = -math.cos(2.0 * math.pi * (self.day_s / 3600.0 - NADIR_H) / 24.0)
        H, L = H0 + C_AMP * c + aroused, L0 + C_AMP * c + aroused
        self.asleep = S > L if self.asleep else S >= H
        self.day_s = (self.day_s + float(dt)) % DAY_S
        return self.asleep

    def impose(self, span_s: float) -> None:
        """Мир навязал ночь `span_s` с: дом спит, сутки ушли вперёд."""
        self.asleep = True
        self.day_s = (self.day_s + float(span_s)) % DAY_S
