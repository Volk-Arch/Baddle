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

from memory.timewaves import phase

TAU = (1.0 + 5.0 ** 0.5) / 2.0               # золотое сечение
_TAU_ = -1.0 / TAU                           # сопряжение Галуа τ′ = −1/τ
_S5 = 5.0 ** 0.5
_ST, _SI = math.sqrt(TAU), math.sqrt(-_TAU_)

#: единый размер кристалла 10D Z[τ]¹⁰ и число локальных кристаллических связей на узел
#: (16 384 × 96 = 1 572 864 локальных 10D связей — оптимум ёмкости, скорости реального времени и VRAM рядом с qwen3-8b!)
N_UNITS = 16384
K_BONDS = 96
#: скорость фазовой дисперсии быстрого поля `H` (рад/с) и шага старых записей MC (рад/с)
OMEGA_RAD_S = 3.0
OMEGA_ECHO_RAD_S = 15.0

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


def _past_max(values, layers):
    """Максимум по строгому прошлому. Рёбра сгруппированы по глубине назначения."""
    reached = values.new_zeros(values.shape)
    for i, j in layers:
        incoming = values.index_select(-1, i).maximum(reached.index_select(-1, i))
        reached.scatter_reduce_(-1, j.expand_as(incoming), incoming, 'amax')
    return reached


def later(active, layers):
    """Строгое будущее булевой маски. Повторный путь ничего не добавляет."""
    # На CUDA детерминированный максимум поддерживает byte, включая повторные индексы.
    return _past_max(active.byte(), layers).bool()


def confluence(active, layers):
    """Число начал в прошлом (включая точку) и прирост к максимуму по родителям.

    Начала — минимальные точки занятой области. Прирост показывает, сколько
    уровней счёта впервые достигнуто здесь.
    """
    from house.device import torch_device
    torch, _ = torch_device()
    if active.ndim != 1 or active.dtype != torch.bool:
        raise ValueError("Ожидается одна булева маска событий")
    layers = tuple(layers)
    starts = (active & ~later(active, layers)).nonzero().flatten()
    sites = torch.arange(len(active), device=active.device)
    count = torch.zeros_like(sites)
    # Каждый конус учитывается один раз, без хранения матрицы достижимости.
    for batch in starts.split(32):
        seeds = sites == batch[:, None]
        count += (seeds | later(seeds, layers)).sum(0)
    return count, count - _past_max(count, layers)


def meeting_trace(active, layers):
    """След одного среза. Храним высоту только там, где впервые сошлись несколько начал."""
    count, gain = confluence(active, layers)
    return (count - 1).masked_fill(gain == 0, 0)


def continuations(cue, history, layers):
    """Чем можно дополнить антицепь cue на одно начало? Строка истории — один след встреч."""
    layers = tuple(layers)
    back = tuple((j, i) for i, j in reversed(layers))
    count, _ = confluence(cue, layers)
    visible = count > 0
    if history.ndim not in (1, 2) or history.shape[-1] != cue.numel():
        raise ValueError("Для каждого следа нужна высота на каждом узле")
    traces = history.reshape(-1, cue.numel())
    # В будущем подсказки одно дополнительное начало даёт 0 или 1 сверх её вклада.
    # За его пределами одиночная ветвь не создаёт встреч.
    missing = traces.maximum(_past_max(traces, layers)) - (count - 1).clamp_min(0)
    needs = missing == 1
    fits = ((missing == 0) | (needs & visible)).all(-1)
    allowed = cue.new_zeros(cue.shape)
    for need in needs[fits & needs.any(-1)]:
        # Общее прошлое всех недостающих точек задают минимальные из них.
        first = need & ~later(need, layers)
        seen, _ = confluence(first, back)
        # Уже объяснённые точки не должны получить ещё один вклад.
        allowed |= (seen == first.sum()) & ~later(cue | (visible & ~need), back)
    return allowed & ~visible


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
    key = (n, k_bonds, round(float(dt), 6), round(float(omega), 6), str(dev))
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
        src, dst, depth = causal_layers(events, i_nn)
        rank = depth.argsort(kind="stable")
        past, future = (torch.as_tensor(a[rank], device=dev, dtype=torch.long) for a in (src, dst))
        sizes = np.bincount(depth)[1:].tolist()
        ticks = proper_ticks(events, src[rank], dst[rank])
        geom = _LATTICE_CACHE[geom_key] = (h_idx_t, h_val_t, nbr, w_hop, past, future, sizes, ticks)
    h_idx_t, h_val_t, nbr, w_hop, past, future, sizes, ticks = geom
    # На развилке энергия делится между выходами, на слиянии — между входами.
    degree = torch.bincount(future)[future] * torch.bincount(past)[past]
    weight = degree.float().rsqrt()
    delays, spectrum = delayed_edges(n, past, future, weight, ticks)

    def arrive(history):
        """Запаздывающий шаг A на тех же рёбрах, что и сумма путей."""
        read, write, w, _ = delays
        signal = torch.stack(history, dim=-2).flatten(-2).index_select(-1, read)
        return torch.zeros_like(history[0]).index_add_(-1, write, signal * w)

    layers = tuple(zip(past.split(sizes), future.split(sizes)))

    def layers_for(taps):
        return tuple((i, j, w) for (i, j), w in zip(layers, taps.split(sizes)))

    dc = layers_for(weight)

    def front(wave):
        """За один такт амплитуда проходит ровно одно причинное ребро A."""
        return torch.zeros_like(wave).index_add_(-1, future, wave.index_select(-1, past) * weight)

    def propagate_order(wave, adjoint=False, *, rate=0.0):
        """G(ω)=(I−A(ω))⁻¹. В MP берётся интеграл по времени, ω=0."""
        layers = layers_for(spectrum(rate)) if rate else dc
        field = wave.clone()
        for src, dst, weight in reversed(layers) if adjoint else layers:
            if adjoint:
                src, dst, weight = dst, src, weight.conj()
            field.index_add_(-1, dst, field.index_select(-1, src) * weight)
        return field

    th = float(omega) * float(dt)
    cf = [complex(jv(0, th))] + [2.0 * ((-1j) ** m) * float(jv(m, th)) for m in range(1, order + 1)]
    cb = [c.conjugate() for c in cf]

    def _spmv(x):
        return (x[h_idx_t] * h_val_t).sum(dim=1)

    def propagate(x, backward: bool):
        cs = cb if backward else cf
        t0 = x
        out = cs[0] * t0
        t1 = _spmv(x)
        out = out + cs[1] * t1
        for m in range(2, order + 1):
            t2 = 2.0 * _spmv(t1) - t0
            out = out + cs[m] * t2
            t0, t1 = t1, t2
        return out

    # Записываем только линейный шаг с фиксированной геометрией. У каждой
    # нити и CUDA-очереди свои рабочие буферы, результат не живёт в графе.
    graphs = threading.local()
    use_graph = dev.type == "cuda" and os.environ.get("BADDLE_CUDA_GRAPHS", "1") != "0"

    def step(x, backward: bool = False):
        if not use_graph or x.dtype != torch.complex64 or torch.cuda.is_current_stream_capturing():
            return propagate(x, backward)
        from house.device import capture, replay
        key = (torch.cuda.current_stream().cuda_stream, backward)
        io = vars(graphs).get(key)
        if io is None:
            io = SimpleNamespace(graph=None, wave=x.clone())
            capture(io, lambda buffers: propagate(buffers.wave, backward))
            vars(graphs)[key] = io
        io.wave.copy_(x)
        return replay(io).clone()

    def hop(x):
        y = (x[nbr] * w_hop).sum(dim=1)
        return y / y.abs().clamp_min(1e-6)

    hit = _LATTICE_CACHE[key] = SimpleNamespace(
        n=n, k=k_bonds, omega=omega, nbr=nbr, w_hop=w_hop, step=step, hop=hop, past=past, future=future, front=front, order=propagate_order,
        delays=delays, arrive=arrive, ticks=ticks, layers=layers)
    return hit
