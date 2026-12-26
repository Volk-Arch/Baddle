"""Своё тело — вестибулярный: отолиты (утрикулус) чувствуют удельную силу, которой глаз не видит (закон источника): вбок —
руль, вдоль — педаль. Ощущение входит в среду мысли волной тела (`BeliefCore.afferent`, как удар сердца) силой в своём
весе — в вес тела (тяжесть) весь размах среды (√n); привыкания у отолита своего нет (Fernández & Goldberg 1976): долгую
нагрузку предсказывает сама среда — тяга есть сила за вычетом того, что поле уже держит (Rao & Ballard 1999); начало
нагрузки ловит внимание (Yantis & Jonides 1984), к долгой оно возвращается флуктуацией у её пола (Kucyi, Salomons & Davis
2013). Вертикаль (саккулус) чувствует отклонение от
тяжести тем же законом; толчок снизу в свой вес — боль: бар абсолютный, не привыкает (порог ноцицептора сенсибилизируется,
не привыкает — Burgess & Perl 1967; Woolf & Ma 2007), и идёт к обучающемуся мимо мысли (парабрахиальный путь — Han et al.
2015). Рту — сборки оси, что среда держит, адресом своего чувства (`Runtime.held`), не фразой."""
from __future__ import annotations

import numpy as np

#: оси отолита — ключи ощущений: утрикулус (бок, толчок), саккулус (снизу — отклонение от тяжести)
AXES = ("тело:бок", "тело:толчок", "тело:снизу")
_OPPOSITE = {key: key + ".-1" for key in AXES[:2]}
PLANAR_AXES = AXES[:2] + tuple(_OPPOSITE.values())


def _loads(law) -> dict:
    """Удельная сила закона источника по осям, м/с²; вертикали нет в законе — оси нет."""
    out = {"тело:бок": float(law["g_lat"]), "тело:толчок": float(law["g_lon"])}
    if "g_vert" in law:
        out["тело:снизу"] = abs(float(law["g_vert"]) - float(law["gravity"]))
    return out


class Vestibular:
    def __init__(self, seed: int, n: int):
        """Волны ощущений — свои, по сиду среды (`seed`, `n` фаз; у сердца — `seed + 1`)."""
        rng = np.random.default_rng(int(seed) + 2)
        # Сохраняем порядок трёх прежних фаз при чтении старой памяти.
        self.phases = {key: rng.uniform(0.0, 2.0 * np.pi, int(n)) for key in (*AXES, *_OPPOSITE.values())}
        self._root_n = float(np.sqrt(int(n)))

    def moment(self, law) -> tuple:
        """Удельная сила такта: по оси — в весе тела (`law["gravity"]`). → ([(ключ, волна, сила ∈ (0, √n])] — без нагрузки
        ключа нет; боль снизу — толчок снизу не меньше своего веса)."""
        G = float(law["gravity"])
        loads = _loads(law)
        felt = []
        for key, g in loads.items():
            if g:
                pole = _OPPOSITE[key] if g < 0.0 else key
                felt.append((pole, self.phases[pole], self._root_n * min(1., abs(g) / G)))
        return felt, "тело:снизу" in loads and loads["тело:снизу"] >= G

