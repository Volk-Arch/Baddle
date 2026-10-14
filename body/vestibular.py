"""Своё тело — вестибулярный: отолиты (утрикулус) чувствуют удельную силу, которой глаз не видит (закон источника): вбок —
руль, вдоль — педаль. Ощущение входит в среду мысли волной тела (`BeliefCore.afferent`, как удар сердца) силой по своему
весу: центр — прожитая медиана оси (привыкает), прирост постоянен — избыток на тяжесть (у регулярных волокон отолита центр
адаптируется, усиление нет — Fernández & Goldberg 1976). Избыток в квант среды (вес/√n) — сила сердца; в свой вес — весь
размах среды. Внимание к долгой нагрузке пульсирует — среда устаёт держать и ловит снова (Kucyi, Salomons & Davis 2013).
Слова — по тому, что среда держит."""
from __future__ import annotations

import numpy as np

from house.laws import BODY_WINDOW_S, Lived

#: оси отолита: ключ ощущения ← удельная сила закона источника
AXES = (("тело:бок", "g_lat"), ("тело:толчок", "g_lon"))


class Vestibular:
    # что тело делает, не переживание
    _BODY_WORDS = {
        "тело:бок": "меня ведёт вбок",
        "тело:толчок": "меня вдавливает в сиденье и бросает вперёд",
    }

    def __init__(self, seed: int, n: int):
        """Волны ощущений — свои, по сиду среды (`seed`, `n` фаз; у сердца — `seed + 1`)."""
        rng = np.random.default_rng(int(seed) + 2)
        self.phases = {key: rng.uniform(0.0, 2.0 * np.pi, int(n)) for key, _ax in AXES}
        self._root_n = float(np.sqrt(int(n)))
        self._load = {key: Lived(BODY_WINDOW_S) for key, _ax in AXES}   # обычная нагрузка по оси, м/с²

    def moment(self, law, t: float) -> list:
        """Удельная сила такта на часах тела `t`: по оси — избыток над медианой прожитого (до входа этого такта) в весе тела
        (`law["gravity"]`). → [(ключ, волна, сила ∈ (0, √n])]; не прожито или не выше обычного — ключа нет."""
        out = []
        for key, ax in AXES:
            g, lived = abs(float(law[ax])), self._load[key]
            c = lived.center()
            if c is not None and g > c:
                out.append((key, self.phases[key], min(self._root_n, self._root_n * (g - c) / float(law["gravity"]))))
            lived.add(g, t)
        return out

    def words(self, held) -> list:
        """«Каково мне телом» — слова ощущений, что среда держит (`held` — держимые ключи, громкий первым); ничего не держит —
        строки нет: без своего канала язык выдумает ощущение."""
        return [self._BODY_WORDS[k] for k in held if k in self._BODY_WORDS]

    def to_dict(self) -> dict:
        """Прожитая нагрузка по осям — возрастом моментов."""
        return {key: self._load[key].to_list() for key, _ax in AXES}

    def wake(self, d: dict) -> None:
        for key, _ax in AXES:
            self._load[key].restore(d[key])
