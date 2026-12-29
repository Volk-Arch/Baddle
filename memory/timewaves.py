"""Перенос собственной моды за интервал. Частота и интервал заданы в сопряжённых единицах."""
from __future__ import annotations

import numpy as np


def aperture(rng, n, grid):
    """Фазы интеграла плоской волны по клетке полярной сетки."""
    rings, spokes, *bands = grid
    # Целые гармоники замыкаются на шве. Вдоль радиуса шва нет.
    az = rng.integers(-(spokes // 2), (spokes + 1) // 2, n) / spokes
    radial = rng.uniform(-.5, .5, n)
    widths = np.sinc(az) * np.sinc(radial)
    # Та же средняя мощность излучателя, что у комплексного входа других органов.
    widths *= np.sqrt(2 / np.mean(widths**2))
    carrier = phase(rng.uniform(-np.pi, np.pi, (n, 1, 1, *bands)))
    rotation = phase(2*np.pi * az[:, None] * np.arange(spokes))
    radius = phase(2*np.pi * radial[:, None] * np.arange(rings))
    waves = (widths[:, None]*radius)[:, :, None] * rotation[:, None, :]
    return (waves.reshape(n, rings, spokes, *([1]*len(bands))) * carrier).reshape(n, -1).astype(np.complex64)


def scattering_phase(previous, current, scatter=1.):
    """Фаза отражения. На контакте встречаются падающая и возвратная волны."""
    # V = 2 conj(a)b / (|a|²+|b|²), T = (1+S)/2 = 1/(1-iJ).
    # В следующий контакт входит местное поле T. |V|, |T| ≤ 1,
    # поэтому |Im(V T)| ≤ 1 даже при долгом вращении. |S| = 1.
    area = previous.real * current.imag - previous.imag * current.real
    dot = previous.real * current.real + previous.imag * current.imag
    power = (previous.real.square() + previous.imag.square()
             + current.real.square() + current.imag.square())
    j = (area * (1 + scatter.real) + dot * scatter.imag) / power.clamp_min(1e-30)
    return (1 + 1j*j) / (1 - 1j*j)


def bond_current(source, target, neighbors):
    """Комплексный ток j → i на каждом ребре. Обе волны уже в базисе записи."""
    return source[..., neighbors].conj() * target[..., :, None]


def bond_turn(old, new, neighbors, *, sources=None):
    """Ориентированный ток двух фронтов. У рецепторов своя проекция на источники."""
    past, present = (old, new) if sources is None else sources
    return bond_current(past, new, neighbors) - bond_current(present, old, neighbors)


def step_imprint(state, observed, source, neighbors, ds, turn=None):
    """Один шаг вязкоупругого ребра. Возвращает отклик ДО записи.

    r = R + x − p, дрейф покоя R' = F, x' = p − x + T, p' = F − x.
    F = (z − mean(r u)) conj(u), T ds — уже измеренный поворот фронта.
    Неявная середина. На узле все k рёбер связаны одним скалярным остатком.
    """
    rest, x, p = state.unbind()
    u = source[neighbors]
    r = rest + x - p
    reply = (r * u).mean(-1)
    a = .5 * ds
    d = (1 + a) / (1 + a + a*a)
    # Свободный ход до середины, включая работу поворота.
    shift = 0. if turn is None else .5 * turn
    x0 = (x + shift) / (1 + a)
    v0 = d * (p - a * x0)
    # v_mid = v0 + a d F, r_mid = r + shift + a v_mid.
    r.add_(shift).add_(v0, alpha=a)
    error = (observed - (r * u).mean(-1)) / (1 + a*a*d * u.abs().square().mean(-1))
    force = error[:, None] * u.conj()
    v = v0.add_(force, alpha=a*d)
    xm = x0.add_(v, alpha=a/(1+a))
    rest.add_(force, alpha=ds)
    p.lerp_(v, 2.)
    x.lerp_(xm, 2.)
    return reply


def relax_imprint(state, ds):
    """Точный свободный ход без источника. Равновесие R остаётся на месте."""
    if state is None or ds == 0:
        return
    _, x, p = state.unbind()
    w = np.sqrt(.75)
    decay = np.exp(-.5 * ds)
    c, q = decay * np.cos(w * ds), decay * np.sin(w * ds) / w
    nx = (c - .5*q) * x + q * p
    p.mul_(c + .5*q).add_(x, alpha=-q)
    x.copy_(nx)


def deform(trace, current, load, conductance=None):
    """Запись на месте встречи. Возвращает фактически принятое приращение."""
    change = current / (1 + load)
    if conductance is not None:
        change.mul_(conductance)
    trace.add_(change)
    return change


def phase(omega, dt=1.0):
    """U(a+b) = U(a) U(b). Отрицательный ход даёт сопряжённую фазу."""
    return np.exp(1j * omega * dt)


def exposure(omega, dt):
    """Перенос и точный интеграл постоянного входа от 0 до dt, включая ω=0."""
    half = omega * (0.5 * dt)
    return phase(omega, dt), dt * phase(half) * np.sinc(half / np.pi)


DAY_S = 24 * 3600
PERIODS = np.array([7 * DAY_S, DAY_S, 90 * 60], dtype=float)
BODY_RATES = 2 * np.pi / PERIODS


def week_seconds(waves):
    """Неделя выбирает оборот суток, сутки — оборот короткой волны."""
    offsets = np.angle(waves) / BODY_RATES
    t = offsets[0]
    for value, period in zip(offsets[1:], PERIODS[1:]):
        t = value + period * round((t - value) / period)
    return float(round(t, 7) % PERIODS[0])


def observe(trace, wave, rate, dt):
    """Три моды 0, +ω и −ω одной непрерывной экспозиции."""
    turn, area = exposure(rate * np.array([0., 1., -1.]), dt)
    incoming = wave.new_tensor(area)[:, None] * wave
    if trace is None:
        return dt, incoming
    duration, old = trace
    return duration + dt, incoming + wave.new_tensor(turn)[:, None] * old


def _modes(trace, rate):
    """Три ортогональные моды экспозиции и доля движения сверх шума."""
    wave = trace[1][0]
    import torch
    duration, (dc, pos, neg) = trace
    half = rate * duration / 2
    # Начало отсчёта посередине выдержки. После вычитания среднего
    # 1, cos и sin ортогональны, в том числе на неполном обороте.
    a = pos * phase(-half)
    b = neg * phase(half)
    c, c2 = np.sinc(half / np.pi), np.sinc(2 * half / np.pi)
    scales = np.sqrt(np.maximum([1, (1+c2)/2 - c*c, (1-c2)/2], np.finfo(np.float32).eps))
    modes = torch.stack((dc, (a+b)/2 - c*dc, (a-b)/(2j))) / wave.new_tensor(duration * scales)[:, None]
    # У единичного фазора полная дисперсия равна 1−|среднее|².
    # Непокрытая гармоникой часть — шум. Сравниваем избыток мощности
    # движения с ошибкой нового вида в единицах местной дисперсии.
    variance = (1 - modes[0].abs().square()).clamp_min(0)
    # Неравенство Бесселя в том числе после округления старых волн до float16.
    motion = torch.minimum(variance, modes[1:].abs().square().sum(0))
    noise = variance - motion
    weight = variance.clamp_min(wave.numel() ** -0.5).reciprocal()
    weight = weight / weight.sum()
    return modes, weight, weight @ (motion - noise)


def view_power(trace, wave, rate):
    """Пока экспозиция доступна, измеряем проекцию на неё непосредственно."""
    import torch
    modes, weight, motion = _modes(trace, rate)
    gram = (modes @ modes.mH).real / wave.numel()
    along = (modes @ wave.conj()).real / wave.numel()
    coefficients = torch.linalg.pinv(gram, hermitian=True) @ along
    residual = wave - coefficients.to(wave.dtype) @ modes
    return (1 - weight @ residual.abs().square()) * (along[0] > 0), motion


def imprint(trace, lat):
    """В квадратуре остаётся вид, в фазе с центром — согласованный поворот."""
    import torch
    modes, weight, motion = _modes(trace, lat.omega)
    moving = motion > weight.numel() ** -.5
    if not moving:
        modes = modes[:1]
    power = modes.abs().square().mean(1, keepdim=True)
    source = modes / power.clamp_min(torch.finfo(power.dtype).eps)
    currents = bond_current(source, modes, lat.nbr)
    local = 1j * currents[0]
    if moving:
        local = local + currents.sum(0)
    return local * (modes[0].sgn() * weight * weight.numel())[:, None]
