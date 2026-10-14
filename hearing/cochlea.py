"""Улитка — банк гамматонов по шкале ERB (80…8000 Гц, каждый канал нормирован своим пиком — живы все): звук проходит банк
один раз, огибающая каналов (Гильберт) усредняется кадрами по 10 мс. Фазы в кадре нет: на 10 мс она — шум окна (Johnson
1980; Joris, Schreiner & Rees 2004)."""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert, oaconvolve

#: частота звука, Гц — рот рендерит на ней (`speech.mouth`)
SR = 22050
#: каналов банка
CHANNELS = 24


def _erb_centre_freqs(low_hz: float, high_hz: float, n: int) -> np.ndarray:
    """N centre frequencies linear in ERB rate (Moore & Glasberg 1990)."""
    rate_low = 21.4 * np.log10(0.00437 * low_hz + 1.0)
    rate_high = 21.4 * np.log10(0.00437 * high_hz + 1.0)
    rates = np.linspace(rate_low, rate_high, n)
    return (10 ** (rates / 21.4) - 1.0) / 0.00437


def _gammatone_impulse(cf: float, sr: int, duration: float = 0.04) -> np.ndarray:
    """Order-4 gammatone at `cf` Hz, bandwidth from the ERB; peak-normalised."""
    t = np.arange(int(duration * sr)) / sr
    erb_bw = 24.7 * (4.37 * cf / 1000.0 + 1.0)
    b = 1.019 * 2 * np.pi * erb_bw
    ir = (t ** 3) * np.exp(-b * t) * np.cos(2 * np.pi * cf * t)
    return ir / np.max(np.abs(ir))


_BANK = np.stack([_gammatone_impulse(cf, SR) for cf in _erb_centre_freqs(80.0, 8000.0, CHANNELS)])


def envelope_frames(audio, hop_ms: float = 10.0) -> np.ndarray:
    """Звук → огибающие каналов кадрами по `hop_ms` (окно с центром на кадре), (кадров, CHANNELS); пустой звук — ноль
    кадров. Оси без свёртки совпадают: (1, N) против (C, K) молча свернулось бы одним каналом."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return np.zeros((0, CHANNELS))
    env = np.abs(hilbert(oaconvolve(np.broadcast_to(x, (CHANNELS, x.size)), _BANK, mode="same", axes=1), axis=-1))
    N = x.size
    hop = max(int(SR * float(hop_ms) / 1000.0), 1)
    out = np.zeros(((N + hop - 1) // hop, CHANNELS))
    for f in range(out.shape[0]):
        lo, hi = max(f * hop - hop // 2, 0), min(f * hop + hop // 2, N)
        out[f] = env[:, lo:hi].mean(axis=1)
    return out
