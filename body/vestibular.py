"""Своё тело — вестибулярный: отолиты (утрикулус) чувствуют удельную силу, которой глаз не видит (закон источника): вбок —
руль, вдоль — педаль. Ощущение входит в среду мысли волной тела (`BeliefCore.afferent`, как удар сердца) силой по своему
весу: центр — прожитая медиана оси (привыкает), прирост постоянен — избыток на тяжесть (у регулярных волокон отолита центр
адаптируется, усиление нет — Fernández & Goldberg 1976). Избыток в квант среды (вес/√n) — сила сердца; в свой вес — весь
размах среды. Внимание к долгой нагрузке пульсирует — среда устаёт держать и ловит снова (Kucyi, Salomons & Davis 2013).
Вертикаль (саккулус) чувствует отклонение от тяжести тем же законом; толчок снизу в свой вес — боль: бар абсолютный, не
привыкает (порог ноцицептора сенсибилизируется, не привыкает — Burgess & Perl 1967; Woolf & Ma 2007), и идёт к обучающемуся
мимо мысли (парабрахиальный путь — Han et al. 2015). Слова — по тому, что среда держит."""
from __future__ import annotations

import numpy as np

from house.laws import BODY_WINDOW_S, Lived

#: оси отолита — ключи ощущений: утрикулус (бок, толчок), саккулус (снизу — отклонение от тяжести)
AXES = ("тело:бок", "тело:толчок", "тело:снизу")


def _loads(law) -> dict:
    """Удельная сила закона источника по осям, м/с²; вертикали нет в законе — оси нет."""
    out = {"тело:бок": abs(float(law["g_lat"])), "тело:толчок": abs(float(law["g_lon"]))}
    if "g_vert" in law:
        out["тело:снизу"] = abs(float(law["g_vert"]) - float(law["gravity"]))
    return out


class Vestibular:
    # что тело делает, не переживание
    _BODY_WORDS = {
        "тело:бок": "меня ведёт вбок",
        "тело:толчок": "меня вдавливает в сиденье и бросает вперёд",
        "тело:снизу": "тряхнуло снизу",
    }

    def __init__(self, seed: int, n: int):
        """Волны ощущений — свои, по сиду среды (`seed`, `n` фаз; у сердца — `seed + 1`)."""
        rng = np.random.default_rng(int(seed) + 2)
        self.phases = {key: rng.uniform(0.0, 2.0 * np.pi, int(n)) for key in AXES}
        self._root_n = float(np.sqrt(int(n)))
        self._load = {key: Lived(BODY_WINDOW_S) for key in AXES}         # обычная нагрузка по оси, м/с²

    def moment(self, law, t: float) -> tuple:
        """Удельная сила такта на часах тела `t` (начало такта; часы лишь старят окно): по оси — избыток над медианой прожитого (до входа этого такта) в весе тела
        (`law["gravity"]`). → ([(ключ, волна, сила ∈ (0, √n])] — не прожито или не выше обычного — ключа нет; боль снизу —
        толчок снизу не меньше своего веса)."""
        G = float(law["gravity"])
        felt, loads = [], _loads(law)
        for key, g in loads.items():
            lived = self._load[key]
            c = lived.center()
            if c is not None and g > c:
                felt.append((key, self.phases[key], min(self._root_n, self._root_n * (g - c) / G)))
            lived.add(g, t)
        return felt, "тело:снизу" in loads and loads["тело:снизу"] >= G

    def words(self, held) -> list:
        """«Каково мне телом» — слова ощущений, что среда держит (`held` — держимые ключи, громкий первым); ничего не держит —
        строки нет: без своего канала язык выдумает ощущение."""
        return [self._BODY_WORDS[k] for k in held if k in self._BODY_WORDS]

    def to_dict(self) -> dict:
        """Прожитая нагрузка по осям — возрастом моментов."""
        return {key: self._load[key].to_list() for key in AXES}

    def wake(self, d: dict) -> None:
        for key in AXES:
            self._load[key].restore(d[key])
