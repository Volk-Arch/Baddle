"""Золотой 10D квазикристалл Z[τ]¹⁰ (4 толстых + 6 тонких осей) — единая физическая среда памяти (`memory/core`, `memory/field`).

CrystalBody перечисляет события того же сечения потоком. Конус строится в 3+1.

Формула мира (cut-and-project над полем Q(τ), τ = (1 + √5)/2, τ′ = −1/τ):
    координаты события — числа a + bτ; тень — a + bτ′; событие есть ⟺ |тень| ≤ r.

Единый кристалл без развилок (`N_UNITS = 16 384`, `K_BONDS = 96` → 1 572 864 кристаллических связей на 10D решётке):
  - `lattice(n)` → кэшированная геометрия 10D кристалла `(nbr, w_hop, step, hop)` на устройстве среды;
  - память «раньше» (`ME`), со-удержания (`MA`) и со-возбуждения (`MK`) живёт в локальных комплексных связях
    кристалла `(LADDER, n, k)`, без единой `M × M` синаптической матрицы!
"""
from __future__ import annotations

import math
import os
import threading
from bisect import bisect_left
from collections import deque
from heapq import heappop, heappush
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree, distance
from scipy.special import jv

from memory.timewaves import phase

TAU = (1.0 + 5.0 ** 0.5) / 2.0               # золотое сечение
_TAU_ = -1.0 / TAU                           # сопряжение Галуа τ′ = −1/τ
_S5 = 5.0 ** 0.5
_ST, _SI = math.sqrt(TAU), math.sqrt(-_TAU_)

#: единый размер кристалла 10D Z[τ]¹⁰ и число локальных кристаллических связей на узел
#: (16 384 × 96 = 1 572 864 локальных 10D связей — оптимум ёмкости, скорости реального времени и VRAM рядом с qwen3-8b!)
N_UNITS = 16384
K_BONDS = 96
#: скорость фазовой дисперсии быстрого поля `H` (рад/с)
OMEGA_RAD_S = 3.0

_LATTICE_CACHE: dict = {}


def clock(n):
    """Золотая временная ось. По одному a+bτ в полосе |a+bτ′| ≤ ½ для каждого b."""
    shadow = np.arange(n) * _TAU_
    return phase(2 * np.pi * (shadow - np.rint(shadow))).astype(np.complex64)


def numbers(lo: float, hi: float, rlo: float, rhi: float) -> tuple[np.ndarray, np.ndarray]:
    """Все c = a + bτ ∈ [lo, hi] с тенью c′ = a + bτ′ ∈ [rlo, rhi] → (c, c′)."""
    C, Cp = [], []
    for b in range(math.floor((lo - rhi) / _S5) - 1, math.ceil((hi - rlo) / _S5) + 2):
        alo = max(math.ceil(lo - b * TAU), math.ceil(rlo - b * _TAU_))
        ahi = min(math.floor(hi - b * TAU), math.floor(rhi - b * _TAU_))
        if ahi < alo:
            continue
        a = np.arange(alo, ahi + 1, dtype=float)
        C.append(a + b * TAU)
        Cp.append(a + b * _TAU_)
    if not C:
        return np.empty(0), np.empty(0)
    return np.concatenate(C), np.concatenate(Cp)


def crystal(box, r: float, shift=None, shadow=False):
    """Точки золотого квазикристалла в `box` = [(lo, hi), …] с тенью в шаре радиуса `r`. С `shadow=True` возвращает и тень."""
    (tl, th), *space = box
    s = [0.0] * len(box) if shift is None else list(shift)
    c, cp = numbers(tl / _ST, th / _ST, (s[0] - r) / _SI, (s[0] + r) / _SI)
    axes = [(c * _ST, cp * _SI)]
    for k, (lo, hi) in enumerate(space, 1):
        axes.append(numbers(lo, hi, s[k] - r, s[k] + r))
    P = np.zeros((1, len(box)))
    S, W = np.zeros_like(P), np.zeros(1)
    for k, (c, star) in enumerate(axes):
        P, S = (np.repeat(a, len(c), 0) for a in (P, S))
        W = np.repeat(W, len(c))
        P[:, k] = np.tile(c, len(P) // len(c))
        S[:, k] = np.tile(star, len(S) // len(c))
        W += (S[:, k] - s[k]) ** 2
        keep = W <= r * r
        P, S, W = P[keep], S[keep], W[keep]
    order = P[:, 0].argsort(kind="stable")
    return (P[order], S[order]) if shadow else P[order]


def _future(radius):
    """Луч t ≥ 0 того же сечения. b — целая координата решётки, а не номер кадра."""
    width = radius / _SI
    pending = []
    for b in count(math.floor(-width / _S5)):
        for a in range(math.ceil(-width - b * _TAU_), math.floor(width - b * _TAU_) + 1):
            t = a + b * TAU
            if t >= 0:
                heappush(pending, (t, a + b * _TAU_))
        # t = b√5 + t′. Следующие полосы уже не могут дать более раннее событие.
        while pending and pending[0][0] < (b + 1) * _S5 - width:
            t, star = heappop(pending)
            yield _ST * t, _SI * star


class _Chains:
    """Длина наибольшей цепи в рёбрах. −1 вне будущего начальных точек."""

    def __init__(self, xyz):
        self.xyz = xyz
        self.width = np.linalg.norm(np.ptp(xyz, axis=0))
        self.front, self.floor = deque(), -1

    def past(self, t, sites):
        # Когда весь объём в будущем группы, от неё достаточно нижней грани.
        while self.front and t - self.front[0][0] > self.width:
            self.floor = max(self.floor, self.front.popleft()[1] + 1)
        h = np.full(len(sites), self.floor, dtype=int)
        # h(v) = 1 + max h(u) по u ≺ v. Для равных t и h хватает ближайшего u.
        for s, level, tree in reversed(self.front):
            idx = np.flatnonzero(h <= level)
            if len(idx):
                inside = tree.query(self.xyz[sites[idx]])[0] < t - s
                h[idx[inside]] = level + 1
        return h

    def extend(self, t, sites, h):
        for level in np.unique(h[h >= 0]):
            self.front.append((t, level, cKDTree(self.xyz[sites[h == level]])))


class Incidence:
    """Средние рисунки входа при наличии и при возбуждении каждого контакта."""

    def __init__(self, inputs, contacts):
        self.mean = np.zeros((2, contacts, inputs))
        self.n = np.zeros((2, contacts), dtype=np.int64)

    def read(self, x, present, active):
        """Насколько совместный рисунок объясняет x лучше обычного, до записи x."""
        mask = np.stack((present, active)).astype(bool)
        x = np.asarray(x, dtype=float)
        if mask.shape != self.n.shape or x.shape != self.mean.shape[2:]:
            raise ValueError("Нужен один отсчёт на каждый вход и контакт")
        if np.any(mask[1] & ~mask[0]):
            raise ValueError("Нет события на возбуждённом контакте")
        delta = x - self.mean
        usual, joint = np.sum(delta**2, axis=-1)
        response = np.where(mask[0] & (self.n[1] > 0), usual - joint, 0.)
        self.n += mask
        self.mean[mask] += delta[mask] / self.n[mask, None]
        return response


class OrderedFlux:
    """Состав потока, направленность пар и середина троек на линии наблюдателя.
    События одного среза равноправны. Последняя ось — полосы входа."""

    def __init__(self, shape):
        self.mass = np.zeros(shape)
        self.turn = np.zeros(shape)
        self.middle = np.zeros(shape)

    @staticmethod
    def _area(a, b):
        return a * b.sum(axis=-1, keepdims=True) - b * a.sum(axis=-1, keepdims=True)

    def add(self, wave):
        wave = np.asarray(wave, dtype=float)
        if wave.shape != self.mass.shape:
            raise ValueError("Ожидается весь срез потока")
        s = self.mass.sum(axis=-1, keepdims=True)
        n = wave.sum(axis=-1, keepdims=True)
        cross = self.mass * n - wave * s
        # При двух старых событиях и одном новом середина — позднее из
        # старых. Вычитаем фон s² mass, ожидаемый при перестановке.
        self.middle += (s - n)*cross - 3*n*self.turn
        self.turn += cross
        self.mass += wave

    def since(self, prefix):
        """Вычесть префикс и все пары через границу, не сбрасывая поток."""
        return self.turn - prefix.turn - self._area(prefix.mass, self.mass - prefix.mass)

    def remove_first(self, wave):
        """Обратная операция слева. wave — первый срез текущего интервала."""
        wave = np.asarray(wave, dtype=float)
        if wave.shape != self.mass.shape:
            raise ValueError("Ожидается весь срез потока")
        self.mass -= wave
        s = self.mass.sum(axis=-1, keepdims=True)
        n = wave.sum(axis=-1, keepdims=True)
        cross = wave * s - self.mass * n
        self.turn -= cross
        self.middle -= (n - s)*cross + 3*n*self.turn

    def profile(self):
        """Проекция состава потока на первые три ортонормированных полинома
        по доле прошедшей массы u. Внутри среза состав постоянен."""
        total = self.mass.sum(axis=-1, keepdims=True)
        if np.any(total <= 0):
            raise ValueError("Пустой интервал")
        # 1, √3 (1−2u), √5 (6u(1−u)−1) на [0,1].
        return np.stack((self.mass / total, math.sqrt(3)*self.turn / total**2,
                         math.sqrt(5)*self.middle / total**3))


class Recurrence:
    """Один контакт наблюдателя. Касание задаёт образец, возврат ищется
    по накопленному потоку без отметок начала и конца пробы."""

    def __init__(self, inputs):
        self.path = OrderedFlux(inputs)
        self.held = False
        self.reference = None
        self.tail = deque()

    def _clear(self):
        self.tail.clear()
        self.path.mass.fill(0)
        self.path.turn.fill(0)
        self.path.middle.fill(0)

    def _profile(self):
        profile = self.path.profile()
        return profile, np.sum(profile[1:]**2)

    def read(self, wave, touch):
        """touch=None, если у места нет события. Возвращает число непустых
        срезов в распознанном интервале или 0. Тишина не продвигает поиск."""
        x = np.asarray(wave, dtype=float)
        if x.shape != self.path.mass.shape or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Нужны конечные неотрицательные кратности импульсов")
        if touch is not None and self.held != bool(touch):
            self._clear()
            self.held = bool(touch)
        if self.held:
            self.path.add(x)
            # Пробелы внутри касания входят в интервал только после того,
            # как следующее событие контакта подтвердило его продолжение.
            if touch and self.path.mass.any():
                self.reference = self.path.mass.sum(), *self._profile()
            return 0
        if self.reference is None or not x.any():
            return 0

        size, profile, contrast = self.reference
        self.tail.append(x.copy())
        self.path.add(x)
        # Кратчайший суффикс, набравший массу образца. Срез не дробим.
        while self.path.mass.sum() - self.tail[0].sum() >= size:
            self.path.remove_first(self.tail.popleft())
        if self.path.mass.sum() < size:
            return 0
        current, strength = self._profile()
        error = np.sum((profile - current)**2)
        # В обе стороны совпадение должно быть ближе, чем тот же состав
        # с полностью перемешанным порядком.
        if error >= min(contrast, strength):
            return 0
        length = len(self.tail)
        self._clear()
        return length


class CrystalBody:
    """Неподвижные линии кристалла. Место включает все нетемпоральные оси."""

    @classmethod
    def wavecore(cls, n=N_UNITS):
        """Продолжение конечного сечения WaveCore вдоль оси времени."""
        r, L = (1.62, 1.7) if n <= 2000 else ((1.82, 2.4) if n <= 8000 else ((1.98, 3.2) if n <= 18000 else (2.06, 3.5)))
        while True:
            body = cls(L, r, inner=1.)
            if sum(len(i) for _, _, i in body._window()) >= n:
                return body
            r += 0.12
            L += 0.35

    def __init__(self, extent=2., radius=1.5, *, inner=0.):
        if not (math.isfinite(extent) and math.isfinite(radius) and extent > 0 and radius > 0
                and math.isfinite(inner) and inner >= 0):
            raise ValueError("Нужны положительные конечные размеры тела и окна")
        box = [(0., 0.)] + [(-extent, extent)] * 3 + [(-inner, inner)] * (6 if inner else 0)
        p, star = crystal(box, radius, shadow=True)
        self.extent = extent
        self.places = p[:, 1:]
        self.places.setflags(write=False)
        self.xyz = self.places[:, :3]
        self.central = np.flatnonzero(~self.places[:, 3:].any(1))
        self.shadow = star[:, 1:]
        self.shadow.setflags(write=False)
        self._radius = radius
        # Перестановка тонких осей не должна менять округление на краю окна.
        self._spatial = (self.shadow[:, :3]**2).sum(1) + np.sort(self.shadow[:, 3:]**2, axis=1).sum(1)
        self._sources = {}
        self._input_paths = _Chains(self.xyz)
        self._input_layers = {}
        self._visits = {}
        self._slices = self._layers()
        self._advance()

    def _slabs(self):
        for t, star in _future(self._radius):
            yield t, star, np.flatnonzero(self._spatial + star**2 <= self._radius**2)

    def _layers(self):
        for t, _, sites in self._slabs():
            yield t, sites

    def _orbits(self, inputs):
        """Перестановки и отражения незадействованных осей сохраняют весь вход.
        У каждой орбиты одна история, даже если в ней много физических мест."""
        fixed = self.places[inputs, 3:].any(0)
        if fixed.all():
            ids = np.arange(len(self.xyz))
            return ids, ids
        inner = self.places[:, 3:]
        key = np.column_stack((self.xyz, inner[:, fixed], np.sort(abs(inner[:, ~fixed]), axis=1)))
        _, rep, orbit = np.unique(key, axis=0, return_index=True, return_inverse=True)
        return rep, orbit

    def _routes(self, rep, orbit):
        """Соседние линии вдоль каждой оси и собственная линия.
        Длину для конуса измеряем только в трёх видимых координатах."""
        p = self.places
        axes = np.arange(p.shape[1])
        edges = [np.arange(len(p))[None, :].repeat(2, axis=0)]
        for axis in axes:
            # После сортировки вдоль оси соседи стоят подряд на одной прямой.
            rest = p[:, axes != axis]
            order = np.lexsort((p[:, axis], *rest.T))
            pairs = np.stack((order[:-1], order[1:]))
            adjacent = pairs[:, (rest[pairs[0]] == rest[pairs[1]]).all(1)]
            edges.extend((adjacent, adjacent[::-1]))
        i, j = np.concatenate(edges, axis=1)
        degree = np.bincount(i)
        # Суммируем все входящие пути одного представителя с исходной кратностью.
        keep = rep[orbit[j]] == j
        i, j = i[keep], j[keep]
        length = np.linalg.norm(self.xyz[i] - self.xyz[j], axis=1)
        for d in np.unique(length):
            src, dst = i[length == d], j[length == d]
            yield d, sparse.csr_matrix((1. / degree[src], (orbit[dst], orbit[src])), shape=(len(rep), len(rep)))

    def propagate(self, events=None, *, inputs=None):
        """Поток от подключённых органов или независимый повтор (t, место) с нуля.
        Выдаём t, места, присутствие импульсов X и сумму путей G X. После конца
        входа тело продолжает ход. Группы inputs разделяют столбцы для измерения."""
        columns = np.zeros(len(self.xyz), dtype=int)
        width = 1
        if inputs is not None:
            columns.fill(-1)
            width = len(inputs)
            if not width:
                raise ValueError("Нет групп входа")
            for k, group in enumerate(inputs):
                ids = np.atleast_1d(group)
                if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu'
                        or (ids < 0).any() or (ids >= len(columns)).any()
                        or (columns[ids] >= 0).any()):
                    raise ValueError("Нужны непересекающиеся группы входов")
                columns[ids] = k
        rep, orbit = self._orbits(columns >= 0)
        pending = np.zeros((len(rep), width))
        routes = [(d, matrix, deque()) for d, matrix in self._routes(rep, orbit)]
        for t, sites, rows in self._driven(events):
            x = np.zeros((len(sites), width))
            cols = columns[sites[rows]]
            if (cols < 0).any():
                raise ValueError("Вход вне групп измерения")
            x[rows, cols] = 1
            # Достигшие конуса вклады ждут первого события на своей линии.
            for d, matrix, queue in routes:
                while queue and t - queue[0][0] > d:
                    pending += matrix @ queue.popleft()[1]
            ids = orbit[sites]
            y = pending[ids] + x
            pending[ids] = 0
            if y.any():
                sent = np.zeros_like(pending)
                sent[ids] = y
                for _, _, queue in routes:
                    queue.append((t, sent))
            yield t, sites, x, y

    def _driven(self, events):
        if events is None:
            while True:
                yield self._read_layer()
        events = iter(events)
        event = next(events, None)
        for t, sites in self._layers():
            rows = []
            while event is not None and event[0] <= t:
                s, i = event
                row = np.searchsorted(sites, i)
                if s != t or row == len(sites) or sites[row] != i:
                    raise ValueError("Нарушен порядок или событие вне сечения")
                rows.append(row)
                event = next(events, None)
            yield t, sites, rows

    def _window(self):
        """Симметричное окно для конечной сети. Отражается и тень времени."""
        positive = []
        for t, star, sites in self._slabs():
            if t > self.extent:
                break
            positive.append((t, star, sites))
        for t, star, sites in reversed(positive[1:]):
            yield -t, -star, sites
        yield from positive

    def _advance(self):
        self.time, self._sites = next(self._slices)
        self._index = 0

    @property
    def _site(self):
        return int(self._sites[self._index])

    def _read_layer(self, samples=None):
        t, sites, impulses = self.time, self._sites[self._index:], []
        for i in sorted(self._sources):
            row = np.searchsorted(sites, i)
            if row == len(sites) or sites[row] != i:
                continue
            value = self._sample(t, i)
            if value:
                impulses.append(row)
                if samples is not None:
                    samples[i] = value
        self._advance()
        return t, sites, impulses

    def sections(self, observer, contacts):
        """Срезы границы в порядке поступления к наблюдателю. Видны и покой,
        и сумма импульсов. Выдаём время приёма, время среза, наличие и отсчёты."""
        contacts = np.asarray(contacts)
        if (contacts.ndim != 1 or not len(contacts) or contacts.dtype.kind not in 'iu'
                or np.any(contacts < 0) or np.any(contacts >= len(self.xyz))
                or not isinstance(observer, (int, np.integer)) or not 0 <= observer < len(self.xyz)):
            raise ValueError("Нужны места наблюдателя и контактов тела")
        dist = np.linalg.norm(self.xyz[contacts] - self.xyz[observer], axis=1)
        pending = []
        samples = np.zeros(len(self.xyz), complex)
        available = np.zeros(len(self.xyz), bool)
        while self._sources or pending:
            live = bool(self._sources)
            samples.fill(0)
            t, sites, _ = self._read_layer(samples)
            available.fill(False)
            available[sites] = True
            if observer in sites:
                waiting = []
                for s, radius, present, values in pending:
                    if t - s > radius:
                        yield t, s, present, values
                    else:
                        waiting.append((s, radius, present, values))
                pending = waiting
            if live:
                present = available[contacts]
                if present.any():
                    pending.append((t, dist[present].max(), present, samples[contacts]))

    def returns(self):
        """На каждом импульсе — (t, место, впервые достигшие его соседи).
        Слой объединяет импульсы одной глубины в порядке входов. Сосед виден
        при первом возврате на своё место в общем будущем пары. Состояние
        сохраняется между подключениями источников."""
        paths, layers = self._input_paths, self._input_layers
        while self._sources:
            t, sites, impulses = self._read_layer()
            if not impulses:
                continue
            sites = sites[impulses]
            depth = np.maximum(0, paths.past(t, sites))
            paths.extend(t, sites, depth)
            for h in [k for k in layers if k < paths.floor]:
                del layers[h]
            for i, h in zip(sites.tolist(), depth):
                previous, past = self._visits.get(i, (None, []))
                peers, waiting = set(), []
                if past:
                    dist = np.linalg.norm(self.xyz - self.xyz[i], axis=1)
                    for layer in past:
                        peers.update(j for s, j in layer
                                     if j != i and previous - s <= dist[j] < t - s)
                        if t - layer[-1][0] <= paths.width:
                            waiting.append(layer)
                # Один слой на всех участников. Равная глубина исключает
                # причинную связь, поэтому дополнения не меняют прошлых чтений.
                group = layers.setdefault(h, [])
                group.append((t, i))
                self._visits[i] = t, waiting + [group]
                yield t, i, frozenset(peers)

    def geodesics(self):
        """Поток (t, места), где наибольшая цепь от входа могла пройти
        ещё через один вход строго раньше. Читает тело, включая тишину."""
        paths, via = _Chains(self.xyz), _Chains(self.xyz)
        while True:
            t, sites, impulses = self._read_layer()
            h = paths.past(t, sites)
            d = via.past(t, sites)
            reached = sites[(d >= 0) & (d == h)]
            # На уже достижимом входе цепь получает вторую точку наблюдения.
            # Вне всех прошлых входов она только начинается.
            d[impulses] = h[impulses]
            h[impulses] = np.maximum(0, h[impulses])
            paths.extend(t, sites, h)
            via.extend(t, sites, d)
            yield t, reached

    def contact(self, x, y, z):
        """Ближайшее место на центральном сечении внутренних координат."""
        return int(self.central[np.argmin(np.linalg.norm(self.xyz[self.central] - (x, y, z), axis=1))])

    def exchange(self, contacts, packets):
        """Вложить ветви (адрес, длина) в порядок тела с начала мира.
        На выходе только (t, место), как в impulses(). Итератор тела не движем."""
        source, *ports = contacts
        distances = np.linalg.norm(self.xyz[ports] - self.xyz[source], axis=1).tolist()
        shadow = self._spatial.tolist()
        r2 = self._radius**2
        line = _future(self._radius)
        start = next(t for t, w in line if shadow[source] + w*w <= r2)
        yield start, source
        for branches in packets:
            active = {}
            for i, n in branches:
                if not 0 <= i < len(ports) or ports[i] in active or not isinstance(n, int) or n <= 0:
                    raise ValueError("Нужны разные адреса и положительные длины ветвей")
                active[ports[i]] = distances[i], n
            # Первые доступные события каждого места в будущем источника.
            last, radius = start, 0.
            for t, w in line:
                if not active:
                    # Следующий отсчёт — первое общее будущее на линии источника.
                    if t-last > radius and shadow[source] + w*w <= r2:
                        break
                    continue
                for site in list(active):
                    distance, left = active[site]
                    if t-start <= distance or shadow[site] + w*w > r2:
                        continue
                    yield t, site
                    if left == 1:
                        del active[site]
                        if t + distance > last + radius:
                            last, radius = t, distance
                    else:
                        active[site] = distance, left-1
            start = t
            yield start, source

    def proper_clock(self, site, span=1):
        """Пассивные часы неподвижного узла с начала кристалла. Пары (t, τ)
        через span местных шагов. Ромб ограничен телом. Чтение не продвигает итератор."""
        if not isinstance(site, (int, np.integer)) or not 0 <= site < len(self.xyz):
            raise IndexError(site)
        if not isinstance(span, (int, np.integer)) or span < 1:
            raise ValueError(span)
        dist = np.linalg.norm(self.xyz - self.xyz[site], axis=1)
        order = dist.argsort()
        radii, shadows = dist[order].tolist(), self._spatial[order].tolist()
        # Объём четырёхмерного окна тени / объём ячейки (√5)⁴.
        r2 = self._radius**2
        # Каждой тонкой копии достаётся свой радиус четырёхмерного окна.
        inner = self.shadow[~self.xyz.any(1), 3:]
        rho = math.pi**2 * np.sum((r2 - (inner**2).sum(1))**2) / 50
        tau, layers = 0., []
        events = _future(self._radius)
        start = next(t for t, star in events if self._spatial[site] + star*star <= r2)
        yield start, tau
        remaining = span
        for t, star in events:
            if self._spatial[site] + star*star <= r2:
                remaining -= 1
            if remaining:
                layers.append((t, star*star))
                continue
            # На срезе s открытый ромб — шар радиуса min(s−a, b−s).
            n = 0
            for s, w in layers:
                k = bisect_left(radii, min(s-start, t-s))
                n += sum(v+w <= r2 for v in shadows[:k])
            tau += (24 * (n + .5) / (math.pi * rho))**.25
            yield t, tau
            start, remaining = t, span
            layers.clear()

    def connect(self, site, samples):
        """Итератор отсчётов или сигнал от времени события. Конец источника — покой."""
        if not isinstance(site, (int, np.integer)) or not 0 <= site < len(self.xyz):
            raise IndexError(site)
        self._sources[site] = samples if callable(samples) else iter(samples)

    def impulses(self):
        """Подпорядок входа до исчерпания источников. Одно место и одно
        событие даже при нескольких импульсах, пришедших к нему вместе."""
        while self._sources:
            t, site, value = next(self)
            if value:
                yield t, site

    def arrivals(self, events, site):
        """Разность прошлых конусов двух соседних посещений site, без самой
        линии site. Поток (t, место) по возрастанию t задаёт и посещения.
        До первого посещения прошлое считаем пустым."""
        if not isinstance(site, (int, np.integer)) or not 0 <= site < len(self.xyz):
            raise IndexError(site)
        dist = np.linalg.norm(self.xyz - self.xyz[site], axis=1)
        pending = []
        for t, i in events:
            if i != site:
                pending.append((t, i))
                continue
            seen, waiting = [], []
            for s, j in pending:
                (seen if t - s > dist[j] else waiting).append((s, j))
            pending = waiting
            yield t, frozenset(seen)

    def __iter__(self):
        return self

    def _sample(self, t, site):
        source = self._sources.get(site)
        value = 0j
        if source is not None:
            try:
                value = source(t) if callable(source) else next(source)
            except StopIteration:
                del self._sources[site]
        return value

    def __next__(self):
        t, site = self.time, self._site
        value = self._sample(t, site)
        self._index += 1
        if self._index == len(self._sites):
            self._advance()
        return t, site, value


def cut(n: int):
    """Те же узлы, что в среде, и их сопряжённые координаты до центрирования."""
    body = CrystalBody.wavecore(n)
    window = list(body._window())
    ids = np.concatenate([i for _, _, i in window])
    lengths = [len(i) for _, _, i in window]
    pts = np.column_stack((np.repeat([t for t, _, _ in window], lengths), body.places[ids]))
    stars = np.column_stack((np.repeat([s for _, s, _ in window], lengths), body.shadow[ids]))
    ix = np.argsort(np.linalg.norm(pts, axis=1))[:n]
    return pts[ix], stars[ix]


def causal_layers(points, neighbors):
    """Локальные рёбра 3+1. Внутренние координаты уже участвовали в отборе соседей."""
    delta = points[:, None, :4] - points[neighbors, :4]
    dst, slot = np.nonzero(delta[..., 0] > np.linalg.norm(delta[..., 1:], axis=-1))
    src = neighbors[dst, slot]
    depth = np.zeros(len(points), dtype=int)
    times = points[dst, 0]
    for t in np.unique(times):
        active = times == t
        np.maximum.at(depth, dst[active], depth[src[active]] + 1)
    return src, dst, depth[dst]


def _covers(events):
    """Прямые связи порядка 3+1. У совпадающих проекций одно строгое прошлое."""
    p, site, copies = np.unique(events, axis=0, return_inverse=True, return_counts=True)
    # Отбрасываем все вершины за уже найденным посредником, от ранних к поздним.
    # Строки p упорядочены по времени. Работаем только с различными проекциями.
    cone = p[None, :, 0] - p[:, None, 0] > distance.cdist(p[:, 1:], p[:, 1:])
    direct = cone.copy()
    for i, row in enumerate(cone):
        direct[direct[:, i]] &= ~row
    src, dst = np.nonzero(direct)
    depth = np.zeros(len(p), dtype=int)
    for i, j in zip(src, dst):
        depth[j] = max(depth[j], depth[i] + 1)
    return site, copies, src, dst, depth


class _Cone:
    """Сжатый порядок. Волны суммируются на проекциях, достижимость берёт максимум."""

    def __init__(self, events):
        from house.device import torch_device
        torch, dev = torch_device()
        site, copies, i, j, depth = _covers(events)
        self.size = len(copies)
        self.site, self.src, self.dst = (torch.as_tensor(v, device=dev, dtype=torch.long) for v in (site, i, j))
        self.depth = int(depth.max(initial=0))
        self.share = torch.as_tensor(1.0 / copies[site], device=dev, dtype=torch.float32)
        self.height = torch.as_tensor(depth, device=dev)
        rank = self.height[self.dst]
        self.levels = tuple((self.src[rank == h], self.dst[rank == h]) for h in range(1, self.depth + 1))

    def pool(self, x):
        return x.new_zeros((*x.shape[:-1], self.size))

    def step(self, x, adjoint=False):
        i, j = (self.dst, self.src) if adjoint else (self.src, self.dst)
        # Одна связь проекций делит единицу между всеми парами тонких копий.
        u = self.pool(x).index_add_(-1, self.site, x * self.share)
        return self.share * self.pool(x).index_add_(-1, j, u.index_select(-1, i)).index_select(-1, self.site)


def _past_max(values, layers, reverse=False):
    """Максимум по строгому прошлому или будущему, включая все тонкие копии соседей."""
    cone = layers if isinstance(layers, _Cone) else None
    if cone is not None:
        values = cone.pool(values).scatter_reduce_(-1, cone.site.expand_as(values), values, 'amax')
        layers = cone.levels
    reached = values.new_zeros(values.shape)
    for i, j in reversed(layers) if reverse else layers:
        if reverse:
            i, j = j, i
        incoming = values.index_select(-1, i).maximum(reached.index_select(-1, i))
        reached.scatter_reduce_(-1, j.expand_as(incoming), incoming, 'amax')
    return reached.index_select(-1, cone.site) if cone is not None else reached


def later(active, layers, reverse=False):
    """Строгое будущее булевой маски. Повторный путь ничего не добавляет."""
    return _past_max(active.byte(), layers, reverse).bool()


def _regions(active, layers):
    """Конусы разных начал пачками. У ветвей одного начала общий конус."""
    from house.device import torch_device
    torch, _ = torch_device()
    if active.ndim != 1 or active.dtype != torch.bool:
        raise ValueError("Ожидается одна булева маска событий")
    starts = (active & ~later(active, layers)).nonzero().flatten()
    sites = torch.arange(len(active), device=active.device)
    for batch in starts.split(32):
        seeds = sites == batch[:, None]
        yield seeds | later(seeds, layers)


def confluence(active, layers):
    """Число начал и прирост к максимуму по родителям только для измерения геометрии."""
    count = sum(group.long().sum(0) for group in _regions(active, layers))
    return count, count - _past_max(count, layers)


def _overlap(active, layers):
    """Вне конусов, внутри одного или в общем будущем. Без счётчика встреч."""
    reached = active.new_zeros(active.shape)
    shared = reached.clone()
    for group in _regions(active, layers):
        for cone in group:
            shared |= reached & cone
            reached |= cone
    return reached, shared


def meeting_trace(active, layers):
    """Граница общего будущего. Булева маска событий без самих источников."""
    _, shared = _overlap(active, layers)
    return shared & ~later(shared, layers)


def _common_past(first, layers):
    """Строгое общее прошлое фронта. Совпадающие проекции дают одно условие."""
    cone = layers if isinstance(layers, _Cone) else None
    ids = first.nonzero().flatten()
    if cone is not None:
        ids = cone.site[ids].unique()
        layers = cone.levels
    size = len(first) if cone is None else cone.size
    common = first.new_full((size,), bool(len(ids)))
    for i in ids.split(32):
        points = first.new_zeros((len(i), size)).scatter_(1, i[:, None], True)
        common &= later(points, layers, True).all(0)
    return common if cone is None else common[cone.site]


def continuations(cue, history, layers):
    """Какая одиночная ветвь достроит границу встреч одного из прожитых срезов?"""
    visible, shared = _overlap(cue, layers)
    if history.dtype != cue.dtype or history.ndim not in (1, 2) or history.shape[-1] != cue.numel():
        raise ValueError("Для каждого следа нужна булева граница встреч")
    traces = history.reshape(-1, cue.numel())
    area = traces | later(traces, layers)
    # Встречи подсказки должны сохраниться. Вне её конусов одиночная ветвь встреч не создаёт.
    fits = ~((shared & ~area) | (area & ~visible)).any(-1)
    allowed = cue.new_zeros(cue.shape)
    for target in area[fits]:
        need = target & ~shared
        first = need & ~later(need, layers)
        common = ~visible & ~later(cue | (visible & ~target), layers, True)
        allowed |= common & _common_past(first, layers)
    return allowed


def proper_ticks(points, src, dst):
    """Счёт Commit_Labs в 3+1. Единица — интервал без промежуточных событий."""
    # Разные тонкие координаты могут дать одну проекцию. Сохраняем кратность событий.
    p, idx, count = np.unique(points[:, :4], axis=0, return_inverse=True, return_counts=True)
    pairs, back = np.unique(np.stack((idx[src], idx[dst]), axis=1), axis=0, return_inverse=True)
    volume = np.empty(len(pairs), dtype=int)
    for i in range(0, len(pairs), 128):
        a, b = p[pairs[i:i+128].T]
        after = p[:, 0] - a[:, :1] > distance.cdist(a[:, 1:], p[:, 1:])
        before = b[:, :1] - p[:, 0] > distance.cdist(b[:, 1:], p[:, 1:])
        volume[i:i+128] = (after & before) @ count
    return (1 + 2 * volume[back]) ** 0.25


def encounters(before, after, src, dst, ticks):
    """Встречи на сравнимых парах за время двух потоков (такт × канал).

    На каждом ребре суммируется настоящий вход × сопряжённый запоздалый.
    Для чистого порядка на входе достаточно знаков изменения показаний.
    При перестановке потоков измеряется другое направление связи.
    """
    x, y = np.asarray(before), np.asarray(after)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("Нужны два потока на общей оси времени")
    src, dst, ticks = np.asarray(src), np.asarray(dst), np.asarray(ticks, dtype=float)
    if (ticks.ndim != 1 or src.shape != ticks.shape or dst.shape != ticks.shape
            or not np.all(np.isfinite(ticks) & (ticks >= 1))):
        raise ValueError("Для каждой пары требуется задержка хотя бы в один такт")
    dtype = np.result_type(x, y, float)
    result = np.zeros(len(ticks), dtype=dtype)
    # Та же линейная интерполяция, что в arrive. Считаем по рёбрам, без матрицы узел × узел.
    for lag in range(1, min(len(x), 1 + int(np.ceil(ticks.max(initial=0))))):
        share = 1 - np.abs(ticks - lag)
        edges = np.flatnonzero(share > 0)
        for start in range(0, len(edges), 128):
            e = edges[start:start+128]
            result[e] += share[e] * np.einsum("ti,ti->i", x[:-lag, src[e]].conj(), y[lag:, dst[e]], dtype=dtype)
    return result


def delayed_edges(n, past, future, weight, ticks):
    """Дробный тик делит амплитуду между двумя прошлыми кадрами. Нулевого хода нет."""
    from house.device import torch_device
    torch, dev = torch_device()
    frac, whole = np.modf(ticks)
    share = torch.as_tensor(frac, dtype=weight.dtype, device=dev)
    src = past + n * torch.as_tensor(whole - 1, dtype=torch.long, device=dev)
    extra = share > 0
    read = torch.cat((src, src[extra] + n))
    write = torch.cat((future, future[extra]))
    w = torch.cat((weight * (1-share), (weight * share)[extra]))
    length = int(np.ceil(np.max(ticks, initial=1)))

    def spectrum(rate):
        # Смесь фаз соседних тиков на тех же рёбрах.
        factor = phase(-rate, whole) * (1 + frac * (phase(-rate) - 1))
        return weight * torch.as_tensor(factor, dtype=torch.complex64, device=dev)

    return (read, write, w, length), spectrum


def lattice(n: int = N_UNITS, k_bonds: int = K_BONDS, dt: float = 0.03, omega: float = OMEGA_RAD_S, order: int = 6):
    """Кэшированный 10D золотой квазикристалл Z[τ]¹⁰ (4 толстых + 6 тонких осей) на устройстве среды."""
    from house.device import torch_device
    from house.swallow import swallowed
    torch, dev = torch_device()
    n, k_bonds = int(n), min(int(k_bonds), int(n) - 1)
    key = (n, k_bonds, round(float(dt), 6), round(float(omega), 6), order, str(dev))
    hit = _LATTICE_CACHE.get(key)
    if hit is not None:
        return hit

    # Разреженный гамильтониан H по 12 ближайшим соседям (для унитарного пропагатора Чебышёва U)
    # Строится один раз на `(n, k_bonds, dev)` и переиспользуется всеми пропагаторами (`U`, `U_echo`, `U_echo5`)!
    geom_key = ('geom', n, k_bonds, str(dev))
    geom = _LATTICE_CACHE.get(geom_key)
    if geom is None:
        cache_dir = Path.home() / ".baddle" / "cache"
        cache_path = cache_dir / f"cone_{n}x{k_bonds}.npz"
        loaded = False
        if cache_path.is_file():
            try:
                with np.load(cache_path) as data:
                    h_idx = data["h_idx"]
                    h_val = data["h_val"]
                    i_nn = data["i_nn"]
                    w_raw = data["w_raw"]
                    events = data["events"]
                if h_idx.shape[0] == n and i_nn.shape == (n, k_bonds):
                    loaded = True
            except Exception:
                swallowed()
                loaded = False
        if not loaded:
            pts, _ = cut(n)
            pts -= pts.mean(axis=0, keepdims=True)

            events = pts[:, :4]
            dists, idxs = cKDTree(pts).query(pts, k=k_bonds + 1)
            d_nn, i_nn = dists[:, 1:], idxs[:, 1:]
            d0 = max(float(np.median(d_nn[:, 0])), 1e-6)
            w_raw = np.exp(-((d_nn / d0) - 1.0)).astype(np.float32)

            # В 10D гамильтониане достаточно 12 ближайших соседей (быстрый GPU gather, k_bonds=96 идёт на 1.57M связей памяти!)
            k_h = min(12, k_bonds)
            rows, cols, vals = [], [], []
            for j in range(k_h):
                ri, ci, wi = np.arange(n), i_nn[:, j], w_raw[:, j]
                rows.extend([ri, ci])
                cols.extend([ci, ri])
                vals.extend([wi, wi])
            H = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
            H = H.maximum(H.T).tocsr()
            v = np.ones(n, dtype=np.float64) / math.sqrt(n)
            lam = 1.0
            for _ in range(30):
                v = H @ v
                lam = float(np.linalg.norm(v))
                v /= max(lam, 1e-12)
            H_norm = (H / max(lam, 1e-12)).tocsr()
            # Пакуем симметричный разреженный H в плотную таблицу соседей `(n, d_max)` — один быстрый GPU gather
            # вместо `torch.sparse.mm` (в 6× быстрее на GPU и без бета-предупреждений PyTorch CSR!).
            deg = np.diff(H_norm.indptr)
            d_max = int(deg.max())
            h_idx = np.zeros((n, d_max), dtype=np.int32)
            h_val = np.zeros((n, d_max), dtype=np.float32)
            for i in range(n):
                a, b_i = int(H_norm.indptr[i]), int(H_norm.indptr[i + 1])
                ln = b_i - a
                if ln > 0:
                    h_idx[i, :ln] = H_norm.indices[a:b_i]
                    h_val[i, :ln] = H_norm.data[a:b_i]
            i_nn = i_nn.astype(np.int32)
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp.npz")
                np.savez(tmp, h_idx=h_idx, h_val=h_val, i_nn=i_nn, w_raw=w_raw, events=events)
                os.replace(tmp, cache_path)
            except OSError:
                swallowed()
        h_idx_t = torch.as_tensor(h_idx.astype(np.int64), device=dev)
        h_val_t = torch.as_tensor(h_val, dtype=torch.float32, device=dev)

        nbr = torch.as_tensor(i_nn.astype(np.int64), device=dev)
        w_hop = torch.as_tensor(w_raw, dtype=torch.float32, device=dev)
        w_hop = w_hop / torch.linalg.vector_norm(w_hop, dim=1, keepdim=True).clamp_min(1e-9)
        # Связь i ← j может вернуть часть i через hop(j). Обратного ребра
        # может не быть. Храним только веса на существующих связях.
        rows = np.repeat(np.arange(n), k_bonds)
        cols = i_nn.ravel()
        hop_matrix = sparse.csr_matrix((w_hop.cpu().numpy().ravel(), (rows, cols)), shape=(n, n))
        back = np.asarray(hop_matrix[cols, rows]).reshape(i_nn.shape)
        reverse = torch.as_tensor(back, device=dev)
        src, dst, depth = causal_layers(events, i_nn)
        rank = depth.argsort(kind="stable")
        past, future = (torch.as_tensor(a[rank], device=dev, dtype=torch.long) for a in (src, dst))
        ticks = proper_ticks(events, src[rank], dst[rank])
        cone = _Cone(events)
        # Локальный ход по 10D и прямые связи 3+1 нормируются совместно.
        ones = torch.ones(n, dtype=torch.float32, device=dev)
        send = (cone.step(ones, True) + torch.bincount(past, minlength=n)).rsqrt().nan_to_num(posinf=0.)
        receive = (cone.step(ones) + torch.bincount(future, minlength=n)).rsqrt().nan_to_num(posinf=0.)
        geom = _LATTICE_CACHE[geom_key] = (h_idx_t, h_val_t, nbr, w_hop, reverse, past, future, ticks, cone, send, receive)
    h_idx_t, h_val_t, nbr, w_hop, reverse, past, future, ticks, cone, send, receive = geom
    weight = send[past] * receive[future]
    delays, spectrum = delayed_edges(n, past, future, weight, ticks)

    def direct(x):
        return receive * cone.step(x * send)

    def arrival(frames):
        read, write, w, _ = delays
        signal = frames.flatten(-2).index_select(-1, read)
        return direct(frames[..., 0, :]).index_add_(-1, write, signal * w)

    def arrive(history):
        """У всех прямых связей задержка один такт. Длинные интервалы имеют свой ход."""
        frames = torch.stack(history, dim=-2)
        return cached(arrival, frames) if frames.ndim == 2 else arrival(frames)

    def front(wave, adjoint=False):
        """Один слой порядка A или A† на тех же локальных рёбрах и проекциях."""
        if adjoint:
            back = send * cone.step(wave * receive, adjoint=True)
            return back.index_add_(-1, past, wave.index_select(-1, future) * weight)
        return direct(wave).index_add_(-1, future, wave.index_select(-1, past) * weight)

    # На развилках прихода и выхода проекции нужны два временных буфера.
    # Чтение G проходит каждое ребро один раз. Дополнительного времени буферы не вносят.
    nodes = torch.arange(n, device=dev)
    out = n + cone.site
    inc = out + cone.size
    src = torch.cat((past, nodes, n + cone.src, inc))
    dst = torch.cat((future, out, n + cone.size + cone.dst, nodes))
    height = cone.height
    levels = torch.cat((3 * height[cone.site], 3 * height + 1, 3 * height - 1))
    rank = levels[dst].argsort(stable=True)
    sizes = torch.unique_consecutive(levels[dst[rank]], return_counts=True)[1].tolist()
    edges = tuple(zip(src[rank].split(sizes), dst[rank].split(sizes)))

    def layers_for(rate):
        local = spectrum(rate) if rate else weight
        cover = weight.new_ones(cone.src.shape)
        if rate:
            cover = cover * phase(-rate)
        taps = torch.cat((local, cone.share * send, cover, cone.share * receive))
        return tuple((i, j, w) for (i, j), w in zip(edges, taps[rank].split(sizes)))

    dc = layers_for(0.)

    def propagate_order(wave, adjoint=False, *, rate=0.0):
        """G(ω)=(I−A(ω))⁻¹. Обратный ход читает ту же схему в обратном порядке."""
        layers = layers_for(rate) if rate else dc
        field = torch.nn.functional.pad(wave, (0, 2 * cone.size))
        for i, j, w in reversed(layers) if adjoint else layers:
            if adjoint:
                i, j, w = j, i, w.conj()
            field.index_add_(-1, j, field.index_select(-1, i) * w)
        return field[..., :n]

    th = float(omega) * float(dt)
    cf = [complex(jv(0, th))] + [2.0 * ((-1j) ** m) * float(jv(m, th)) for m in range(1, order + 1)]
    cb = [c.conjugate() for c in cf]

    def _spmv(x, weights=h_val_t):
        return (x[..., h_idx_t] * weights).sum(dim=-1)

    def velocity(x):
        """Касательная к свободной волне в текущем поле, без шага во времени."""
        return (-1j * omega) * _spmv(x)

    def local_rate():
        """Норма начальной скорости единичного импульса в каждом узле."""
        return abs(omega) * torch.linalg.vector_norm(h_val_t, dim=-1)

    def evolve(x, action, backward=False):
        """Один и тот же ряд Чебышёва для локального оператора со спектром в [−1, 1]."""
        cs = cb if backward else cf
        t0 = x
        out = cs[0] * t0
        t1 = action(x)
        out = out + cs[1] * t1
        for m in range(2, order + 1):
            t2 = 2.0 * action(t1) - t0
            out = out + cs[m] * t2
            t0, t1 = t1, t2
        return out

    def propagate(x, backward: bool, weights=h_val_t):
        return evolve(x, lambda wave: _spmv(wave, weights), backward)

    # Записываем только линейный шаг с фиксированной геометрией. У каждой
    # нити и CUDA-очереди свои рабочие буферы, результат не живёт в графе.
    graphs = threading.local()
    use_graph = dev.type == "cuda" and os.environ.get("BADDLE_CUDA_GRAPHS", "1") != "0"

    def cached(fn, x, *args):
        if (not use_graph or x.dtype != torch.complex64 or x.requires_grad
                or torch.cuda.is_current_stream_capturing()):
            return fn(x, *args)
        from house.device import capture, replay
        key = (torch.cuda.current_stream().cuda_stream, fn, args, x.shape, torch.are_deterministic_algorithms_enabled())
        io = vars(graphs).get(key)
        if io is None:
            io = SimpleNamespace(graph=None, wave=x.clone())
            capture(io, lambda buffers: fn(buffers.wave, *args))
            vars(graphs)[key] = io
        io.wave.copy_(x)
        return replay(io).clone()

    def step(x, backward: bool = False, *, area=None, blocked=None):
        if area is None and blocked is None:
            return cached(propagate, x, backward)
        weights = h_val_t
        if blocked is not None:
            # В контрольной пробе размыкаем оба конца пути, сохраняя общую решётку.
            weights = weights.masked_fill(blocked[:, None] | blocked[h_idx_t], 0)
        if area is not None:
            # A_ji = −A_ij. Сопряжённые фазы сохраняют эрмитовость и модуль рёбер.
            weights = weights * (1 + 1j * area) * (1 + area.square()).rsqrt()
        return propagate(x, backward, weights)

    def order_response(wave, adjoint=False, *, rate=0.0):
        # В MP повторяются одиночный вход и полная пачка excite. Не кэшируем произвольные формы.
        if rate or wave.shape not in ((n,), (16, n)):
            return propagate_order(wave, adjoint, rate=rate)
        return cached(propagate_order, wave, adjoint)

    def gather(x):
        return (x[..., nbr] * w_hop).sum(dim=-1)

    def hop(x):
        y = gather(x)
        return y / y.abs().clamp_min(1e-6)

    hit = _LATTICE_CACHE[key] = SimpleNamespace(
        n=n, k=k_bonds, omega=omega, nbr=nbr, w_hop=w_hop, reverse=reverse, step=step, gather=gather, hop=hop, past=past, future=future, front=front, order=order_response,
        neighbors=h_idx_t, weights=h_val_t, velocity=velocity, local_rate=local_rate, evolve=evolve,
        delays=delays, arrive=arrive, ticks=ticks, layers=cone)
    return hit


def contact_sites(n, width=1, *, spread=False):
    """Три непересекающихся пятна. Оси через 120°, расстояния в полной геометрии."""
    if not 0 < 3 * width <= n:
        raise ValueError("Три контакта должны помещаться в кристалл")
    points = cut(n)[0]
    angles = np.arange(3) * (2*np.pi/3)
    axes = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    pool = points if spread else points[:3 * width]
    anchors = (axes @ pool[:, 1:3].T).argmax(1)
    distance = np.linalg.norm(points[anchors, None] - points[None], axis=2)
    sites = np.empty((3, width), dtype=int)
    for col in sites.T:
        for i in range(len(col)):
            col[i] = distance[i].argmin()
            distance[:, col[i]] = np.inf
    return sites


class Resonator:
    """Одно поле. Контактам можно одновременно передавать и снимать комплексные амплитуды."""

    def __init__(self, lat, sites=None, *, unit=1.):
        from house.device import torch_device
        torch, _ = torch_device()
        self.lat = lat
        self.unit = unit
        if sites is None:
            sites = contact_sites(lat.n, min(lat.k, lat.n // 3))
        self.sites = torch.as_tensor(sites, device=lat.weights.device, dtype=torch.long)
        self.field = lat.weights.new_zeros(lat.n, dtype=torch.complex64)
        self.area = torch.zeros_like(lat.weights)

    def project(self, wave):
        """Когерентное сложение всех компонент входа на конечной ширине контакта."""
        width = self.sites.shape[1]
        tail = -wave.shape[-1] % width
        if tail:
            from torch.nn.functional import pad
            wave = pad(wave, (0, tail))
        return wave.unflatten(-1, (-1, width)).sum(-2) * (self.unit / math.sqrt(self.lat.n))

    def record(self, old, h):
        j = self.lat.neighbors
        turn = (h[:, None] * old[j].conj() - old[:, None] * h[j].conj()).real
        self.area.add_(turn.masked_fill(self.lat.weights == 0, 0), alpha=1 / self.unit**2)

    def step(self, drive=None, *, ports=slice(None), write=True):
        """Такт по прежней геометрии. Поворот поля меняет только следующий такт."""
        old = self.field
        h = self.lat.step(old, area=self.area)
        if drive is not None:
            contact = self.sites[ports]
            if drive.shape != contact.shape:
                raise ValueError("Одна амплитуда на каждую точку контакта")
            h[contact] = drive
        if write:
            self.record(old, h)
        self.field = h
        return h[self.sites]
