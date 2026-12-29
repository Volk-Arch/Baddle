"""Золотой 10D квазикристалл Z[τ]¹⁰ (4 толстых + 6 тонких осей) — единая физическая среда памяти (`memory/core`, `memory/field`).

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
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree, distance
from scipy.special import jv

from memory.timewaves import bond_turn, deform, phase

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


def cut(n: int):
    """Те же узлы, что в среде, и их сопряжённые координаты до центрирования."""
    r, L = (1.62, 1.7) if n <= 2000 else ((1.82, 2.4) if n <= 8000 else ((1.98, 3.2) if n <= 18000 else (2.06, 3.5)))
    while True:
        pts, stars = crystal([(-L, L)] * 4 + [(-1.0, 1.0)] * 6, r, shadow=True)
        if len(pts) >= n:
            break
        r += 0.12
        L += 0.35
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

    # Обратная волна идёт по тем же рёбрам с теми же положительными
    # задержками. Меняются только концы ребра, включая дробную часть.
    read, write, w, _ = delays
    reverse_read = write + (read // n) * n
    reverse_write = read % n

    def arrival(frames, adjoint):
        src, dst = (reverse_read, reverse_write) if adjoint else (read, write)
        signal = frames.flatten(-2).index_select(-1, src)
        current = frames[..., 0, :]
        back = send * cone.step(current * receive, adjoint=True) if adjoint else direct(current)
        return back.index_add_(-1, dst, signal * w)

    def arrive(history, adjoint=False):
        """У всех прямых связей задержка один такт. Длинные интервалы имеют свой ход."""
        frames = torch.stack(history, dim=-2)
        return cached(arrival, frames, adjoint)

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

    def _deformed(area):
        # Поперечная проекция единичного направления (1, A). Сам след
        # остаётся обратимым. При смене направления Y переходит в conj(Y).
        tilt = area / torch.hypot(area, area.new_ones(()))
        return tilt, h_val_t / (1 - 1j * tilt)

    def edge_weights(area):
        return h_val_t if area is None else _deformed(area)[1]

    def _spmv(x, weights):
        return (x[..., h_idx_t] * weights).sum(dim=-1)

    def velocity(x, *, area=None):
        """Касательная к свободной волне в текущем поле, без шага во времени."""
        return (-1j * omega) * _spmv(x, edge_weights(area))

    def induced(x, area):
        """Изменение касательной в единицах ω от одной деформации решётки."""
        # −i(Y−Y₀) = tilt·Y. Не вычитаем близкие проводимости при малом следе.
        tilt, y = _deformed(area)
        return _spmv(x, tilt * y)

    def local_rate(*, area=None):
        """Норма начальной скорости единичного импульса в каждом узле."""
        return abs(omega) * torch.linalg.vector_norm(edge_weights(area), dim=-1)

    def propagate(x, backward: bool, weights=h_val_t):
        cs = cb if backward else cf
        t0 = x
        out = cs[0] * t0
        t1 = _spmv(x, weights)
        out = out + cs[1] * t1
        for m in range(2, order + 1):
            t2 = 2.0 * _spmv(t1, weights) - t0
            out = out + cs[m] * t2
            t0, t1 = t1, t2
        return out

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
            pool = vars(graphs).get("pool")
            if pool is None:
                pool = graphs.pool = torch.cuda.graph_pool_handle()
            capture(io, lambda buffers: fn(buffers.wave, *args), pool=pool)
            vars(graphs)[key] = io
        io.wave.copy_(x)
        return replay(io).clone()

    def step(x, backward: bool = False, *, area=None, blocked=None):
        if area is None and blocked is None:
            return cached(propagate, x, backward)
        weights = edge_weights(area)
        if blocked is not None:
            # В контрольной пробе размыкаем оба конца пути, сохраняя общую решётку.
            weights = weights.masked_fill(blocked[:, None] | blocked[h_idx_t], 0)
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
        neighbors=h_idx_t, weights=h_val_t, edge_weights=edge_weights, velocity=velocity, induced=induced, local_rate=local_rate,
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


EYE, EAR, SKIN = range(3)


class ScatteringPort:
    """Two local waves against a unit reference, at the last measured front.

    The sum and difference are the transmission and reflection amplitudes.
    Their squared moduli add to one at every site. There is no per-frame
    decay factor. A reflected wave can leave only through the order edges.
    """

    def __init__(self, lat, front):
        self.lat = lat
        scale = (2 * (1 + front.abs().square())).rsqrt()
        self.a = (1 + front) * scale
        self.b = (1 - front) * scale

    def scatter(self, wave, past, *, adjoint=False):
        a = self.a.conj() if adjoint else self.a
        return a * wave + self.b.conj() * past, self.b * wave - a.conj() * past

    def step(self, wave, history, *, adjoint=False):
        """One grain. Both directions need only earlier emissions."""
        if history is None:
            past = wave.new_zeros(wave.shape)
            history = [past] * self.lat.delays[-1]
        else:
            past = self.lat.arrive(history, adjoint=adjoint)
        received, sent = self.scatter(wave, past, adjoint=adjoint)
        return received, [sent, *history[:-1]]


class ContactBasis:
    """Lossless change of coordinates between the sensor wires and the lattice.

    Each column j::width has one coherent mode and m-1 difference modes.
    Reflect the unit vector of the first wire into the unit common mode,
    then move those first wires to the physical sites of this organ.
    """

    def __init__(self, n, sites):
        from house.device import torch_device
        torch, _ = torch_device()
        ports = sites.cpu().numpy()
        if ports.ndim != 2 or not ports.size:
            raise ValueError("Each port needs a row of contact sites")
        width = self.width = ports.shape[1]
        if (ports.min() < 0 or ports.max() >= n
                or np.unique(ports).size != ports.size):
            raise ValueError("Expected distinct contact sites inside the lattice")
        self.tail = -n % width
        counts = (n - 1 - np.arange(width)) // width + 1
        self.root = torch.tensor(np.sqrt(counts), dtype=torch.float32, device=sites.device)
        self.difference_norm = (self.root - 1).masked_fill(self.root == 1, 1)
        # The other rows retain their addresses wherever possible. A row
        # displaced by a terminal takes one of the vacated addresses.
        order = np.tile(np.arange(n), (len(ports), 1))
        for row, port in zip(order, ports):
            row[:width] = port
            row[port[port >= width]] = np.setdiff1d(np.arange(width), port)
        self.read = torch.as_tensor(order, device=sites.device)
        self.write = torch.as_tensor(order.argsort(axis=1), device=sites.device)

    def _reflect(self, x):
        if self.tail:
            from torch.nn.functional import pad
            x = pad(x, (0, self.tail))
        cols = x.unflatten(-1, (-1, self.width))
        common = cols.sum(-2) / self.root
        # Householder reflection in e₀ − (1,…,1)/√m. For a singleton
        # the numerator vanishes and the reflection is the identity.
        shift = (cols[..., 0, :] - common) / self.difference_norm
        out = cols + shift.unsqueeze(-2)
        out[..., 0, :] = common
        flat = out.flatten(-2)
        return flat[..., :-self.tail] if self.tail else flat

    def wire(self, wave, port, *, adjoint=False):
        if adjoint:
            return self._reflect(wave.index_select(-1, self.read[port]))
        return self._reflect(wave).index_select(-1, self.write[port])


class Resonator:
    """Одно поле. Контактам можно одновременно передавать и снимать комплексные амплитуды."""

    def __init__(self, lat, sites=None, *, unit=1., coupled=True):
        from house.device import torch_device
        torch, _ = torch_device()
        self.lat = lat
        self.unit = unit
        if sites is None:
            sites = contact_sites(lat.n, min(lat.k, lat.n // 3))
        # Keep the field and its routing independent of later edits to the
        # caller's array (as_tensor can share storage on CPU).
        self.sites = torch.as_tensor(sites, device=lat.weights.device, dtype=torch.long).clone()
        self.basis = ContactBasis(lat.n, self.sites) if coupled else None
        self.field = lat.weights.new_zeros(lat.n, dtype=torch.complex64)
        self.area = torch.zeros_like(lat.weights)

    def wire(self, wave, port, *, adjoint=False):
        if self.basis is None:  # Memories recorded before the contact basis.
            return wave
        return self.basis.wire(wave, port, adjoint=adjoint)

    def terminal(self, wave, port):
        """The terminal sees exactly the component available to memory."""
        if self.basis is None:
            return self.project(wave)
        return wave[..., self.sites[port]]

    def project(self, wave):
        """Когерентное сложение всех компонент входа на конечной ширине контакта."""
        width = self.sites.shape[1]
        tail = -wave.shape[-1] % width
        if tail:
            from torch.nn.functional import pad
            wave = pad(wave, (0, tail))
        common = wave.unflatten(-1, (-1, width)).sum(-2)
        if self.basis is None:
            return common * (self.unit / math.sqrt(self.lat.n))
        return common / self.basis.root

    def record(self, old, h):
        """Ориентированное изменение на ребре, в единицах одного узла.

        Порядок даёт знак. Средняя энергия двух концов за шаг ограничивает
        модуль поворота сверху. Обратный переход снимает тот же след.
        """
        j = self.lat.neighbors
        turn = bond_turn(old, h, j).real
        power = (old.abs().square() + h.abs().square()) * .5
        # |turn| ≤ load. Единица задаёт масштаб слабого сигнала на узле.
        load = power[:, None] + power[j]
        deform(self.area, turn, load, self.lat.weights)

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
