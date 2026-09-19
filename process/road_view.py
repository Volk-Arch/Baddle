"""Дорога как вид — чувство курса без памяти места (`rt.road`): куда идёт улица относительно оси тела, читается из
ПОВЕРХНОСТЕЙ стоячего поля (`InnerEye.S`: яркость ⊕ цвет клетки), и руки гасят его.

Дорога — то, по чему я проехал без боли. Прожитое безболезненной езды — раскладка поверхностей по клеткам: среднее
вида ⊕ разброс его зеркально-НЕЧЁТНОЙ части (лево минус право). Улица в среднем зеркальна, и нечётная часть вида есть
то, насколько голова повёрнута от её оси (⊕ своя полоса — она и сидит в прожитом среднем). Чувство — поворот головы,
при котором нечётная часть нынешнего вида совпадает с нечётной частью прожитого среднего, ПОВЁРНУТОГО на тот же угол
сбором самого поля:

    δ̂ = argmin_d  Σ_i (o_i − odd(T_d s̄)_i)² / σ²_i  /  Σ_i 1/σ²_i

`T_d` — перенос раскладки поворотом головы (`InnerEye._gather_at`: веса четырёх соседей без несущей), зеркало — тот
же сбор по зеркальным направлениям (спиц нечётное число, перестановкой клеток зеркало не берётся); клетка голосует
точностью `1/σ²` прожитого разброса своей нечётной части. Популяция кандидатов густо у нуля ⊕ оседание вершины — как ход
тела (`InnerEye.advance`). Выученных весов, учителя и памяти места нет; рад — по построению (наклон против истинного
поворота ≈ 1, `scripts/road_view_probe.py`).
"""
from __future__ import annotations

import math

import numpy as np

from adapters.inner_eye import _LAND_N, _LAND_TOL
from core.primitives import settle_vertex
from process.cerebellum import MIN_LIVED, TAU_S


class RoadView:
    """Прожитая раскладка дороги (бегущие суммы с забыванием за `TAU_S` мира, весом пройденного пути) ⊕ чтение курса."""

    __slots__ = ("_w", "_m", "_ow", "_o1", "_o2", "n", "_at", "_sig", "_mirror", "_turns")

    def __init__(self) -> None:
        self._w = self._m = self._ow = self._o1 = self._o2 = None    # суммы по клеткам: вес · вид · вес нечётной · она · её квадрат
        self.n = 0                                                    # прожито кадров езды без боли
        self._at = None                                               # время мира последнего прожитого кадра
        self._sig = None                                              # чьей геометрией построены карты сбора
        self._mirror = None
        self._turns: dict = {}

    # ── геометрия: зеркало и поворот головы — сбором самого поля ────────────────────────
    def _maps(self, field) -> None:
        if field._sig is not self._sig:                               # сменился источник — карты сбора несут его σ
            self._sig, self._turns = field._sig, {}
            ex, al = field._ecc[:, None], field._alpha[None, :]
            self._mirror = self._map(field, -ex * np.cos(al), ex * np.sin(al))

    @staticmethod
    def _map(field, sx, sy) -> tuple:
        ring, spoke, rw = field._gather_at(sx, sy, field._width[:, None])
        return ring, spoke, np.abs(rw[..., :1])

    @staticmethod
    def _gathered(s, m) -> np.ndarray:
        """Раскладка, собранная картой `m`: нечитанный сосед (`nan`) не голосует; без опоры клетка — `nan`."""
        ring, spoke, w = m
        nb = s[ring, spoke]
        ok = np.isfinite(nb)
        sup = (w * ok).sum(axis=2)
        return np.where(sup > 1e-6, (w * np.where(ok, nb, 0.0)).sum(axis=2) / np.maximum(sup, 1e-6), np.nan)

    def _turned(self, field, s, d: float, keep: bool) -> np.ndarray:
        """Раскладка после поворота головы на `d` вправо (содержимое едет влево)."""
        key = round(float(d), 6)
        m = self._turns.get(key)
        if m is None:
            ex, al = field._ecc[:, None], field._alpha[None, :]
            m = self._map(field, ex * np.cos(al) + float(d), ex * np.sin(al))
            if keep:                                                  # карты узлов популяции живут, дочитанные оседанием — нет
                self._turns[key] = m
        return self._gathered(s, m)

    def _odd(self, s) -> np.ndarray:
        return 0.5 * (s - self._gathered(s, self._mirror))

    # ── прожитое ────────────────────────────────────────────────────────────────────────
    def live(self, field, s, moved: float, at: float, crashed: bool) -> None:
        """Кадр езды прожит без боли: раскладка `s` (`nan` — клетка не читана) входит в прожитое весом пройденного за
        кадр пути — стоянка дорогу не учит, удар её не учит."""
        if crashed or not moved > 0.0 or field._sig is None:
            return
        self._maps(field)
        if self._w is None:
            self._w, self._m, self._ow, self._o1, self._o2 = (np.zeros(s.shape, dtype=np.float64) for _ in range(5))
        keep = 1.0 if self._at is None else math.exp(-max(0.0, float(at) - self._at) / TAU_S)
        self._at = float(at)
        o = self._odd(s)
        ok, oko = np.isfinite(s), np.isfinite(o)
        w = float(moved)
        self._w = self._w * keep + w * ok
        self._m = self._m * keep + w * np.where(ok, s, 0.0)
        self._ow = self._ow * keep + w * oko
        self._o1 = self._o1 * keep + w * np.where(oko, o, 0.0)
        self._o2 = self._o2 * keep + w * np.where(oko, o * o, 0.0)
        self.n += 1

    # ── чтение ──────────────────────────────────────────────────────────────────────────
    def heading(self, field, s) -> "float | None":
        """Насколько голова повёрнута вправо от оси улицы, рад; None — дорога ещё не прожита (`MIN_LIVED` кадров)."""
        if self.n < MIN_LIVED or field._sig is None:
            return None
        self._maps(field)
        mean = np.where(self._w > 0.0, self._m / np.maximum(self._w, 1e-12), np.nan)
        e1 = self._o1 / np.maximum(self._ow, 1e-12)
        var = self._o2 / np.maximum(self._ow, 1e-12) - e1 * e1
        prec = np.where((self._ow > 0.0) & (var > 1e-9), 1.0 / np.maximum(var, 1e-9), 0.0)
        o = self._odd(s)

        def land(cands, keep=False):
            out = np.zeros(len(cands))
            for j, d in enumerate(cands):
                diff = o - self._odd(self._turned(field, mean, float(d), keep))
                ok = np.isfinite(diff)
                p = np.where(ok, prec, 0.0)
                out[j] = -float((p * np.where(ok, diff, 0.0) ** 2).sum() / max(float(p.sum()), 1e-12))
            return out

        q = float(field._width[-1]) * np.linspace(0.0, 1.0, _LAND_N + 1) ** 2     # охват — ширина внешнего кольца
        grid = np.concatenate((-q[:0:-1], q))
        return float(settle_vertex(land, grid, land(grid, keep=True), _LAND_TOL))

    # ── связка ──────────────────────────────────────────────────────────────────────────
    def to_dict(self) -> "dict | None":
        if self._w is None:
            return None
        return {"n": int(self.n), "at": self._at,
                **{k: getattr(self, "_" + k).astype(np.float32).tolist() for k in ("w", "m", "ow", "o1", "o2")}}

    @classmethod
    def from_dict(cls, d: dict) -> "RoadView":
        r = cls()
        r.n, r._at = int(d["n"]), (None if d["at"] is None else float(d["at"]))
        for k in ("w", "m", "ow", "o1", "o2"):
            setattr(r, "_" + k, np.asarray(d[k], dtype=np.float64))
        return r
