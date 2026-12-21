"""Перенос собственной моды за интервал. Частота и интервал заданы в сопряжённых единицах."""
from __future__ import annotations

import numpy as np


def bond_current(source, target, neighbors):
    """Комплексный ток j → i на каждом ребре. Обе волны уже в базисе записи."""
    return source[neighbors].conj() * target[:, None]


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
    currents = modes[:, :, None] * source[:, lat.nbr].conj()
    local = 1j * currents[0]
    if moving:
        local = local + currents.sum(0)
    return local * (modes[0].sgn() * weight * weight.numel())[:, None]
