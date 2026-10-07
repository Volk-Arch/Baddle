"""Улитка — банк гамматонов по шкале ERB → огибающая ⊕ фаза каналов (Гильберт), по полосе, без усреднения. Звук проходит
банк один раз (`hear` → `Heard`); кадры — свёртки этого прохода."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import hilbert, oaconvolve



def _erb_centre_freqs(low_hz: float, high_hz: float, n: int) -> np.ndarray:
    """N centre frequencies linear in ERB rate (Moore & Glasberg 1990)."""
    rate_low = 21.4 * np.log10(0.00437 * low_hz + 1.0)
    rate_high = 21.4 * np.log10(0.00437 * high_hz + 1.0)
    rates = np.linspace(rate_low, rate_high, n)
    return (10 ** (rates / 21.4) - 1.0) / 0.00437


def _gammatone_impulse(cf: float, sr: int, duration: float = 0.04) -> np.ndarray:
    """Order-4 gammatone at `cf` Hz, bandwidth from the ERB; peak-normalised."""
    n = int(duration * sr)
    if n < 4:
        n = 4
    t = np.arange(n) / sr
    erb_bw = 24.7 * (4.37 * cf / 1000.0 + 1.0)
    b = 1.019 * 2 * np.pi * erb_bw
    ir = (t ** 3) * np.exp(-b * t) * np.cos(2 * np.pi * cf * t)
    peak = float(np.max(np.abs(ir)))
    if peak > 1e-9:
        ir /= peak
    return ir


class Heard:
    """Один проход улитки: огибающая и фаза каналов, (C, N); всё прочее — его свёртки."""

    __slots__ = ("env", "phase", "sr")

    def __init__(self, env: np.ndarray, phase: np.ndarray, sr: float):
        self.env, self.phase, self.sr = env, phase, float(sr)

    @property
    def n_channels(self) -> int:
        return int(self.env.shape[0])

    def _frame(self, lo: int, hi: int) -> np.ndarray:
        """Кадр → средняя огибающая ⊕ взвешенная ею круговая фаза: на ~10 мс фаза не блуждает, гасить нечем."""
        e = self.env[:, lo:hi]
        if e.shape[1] == 0:
            return np.zeros(self.n_channels, dtype=np.complex128)
        p = self.phase[:, lo:hi]
        return e.mean(axis=1) * np.exp(1j * np.angle((e * np.exp(1j * p)).sum(axis=1)))

    def frames(self, hop_ms: float = 10.0) -> np.ndarray:
        """Кадры шагом `hop_ms` → (n_frames, C)."""
        N, C = int(self.env.shape[1]), self.n_channels
        hop = max(int(self.sr * float(hop_ms) / 1000.0), 1)
        n_frames = max((N + hop - 1) // hop, 1)
        out = np.zeros((n_frames, C), dtype=np.complex128)
        for f in range(n_frames):
            lo, hi = max(f * hop - hop // 2, 0), min(f * hop + hop // 2, N)
            if hi > lo:
                out[f] = self._frame(lo, hi)
        return out


class CochlearPhaseAdapter:
    """ERB gammatone bank; kernels once per sample rate."""

    def __init__(
        self,
        n_channels: int = 24,
        sr: int = 22050,
        freq_range: tuple[float, float] = (80.0, 8000.0),
        ir_duration: float = 0.04,
    ):
        self.n_channels = int(n_channels)
        self.sr = int(sr)
        self.centre_freqs = _erb_centre_freqs(freq_range[0], freq_range[1], n_channels)
        self._bank = np.stack([_gammatone_impulse(cf, sr, ir_duration) for cf in self.centre_freqs])

    def hear(self, audio: Optional[np.ndarray]) -> "Heard | None":
        """Один проход → `Heard`; пустой звук → None."""
        if audio is None or len(audio) == 0:
            return None
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        # оси без свёртки должны совпадать: (1, N) против (C, K) молча свернётся одним каналом
        a = hilbert(oaconvolve(np.broadcast_to(x, (self.n_channels, x.size)), self._bank, mode="same", axes=1),
                    axis=-1)
        return Heard(np.abs(a), np.angle(a), self.sr)

    def encode_complex_frames(self, audio: Optional[np.ndarray], hop_ms: float = 10.0) -> np.ndarray:
        """`Heard.frames` тем же проходом."""
        h = self.hear(audio)
        return np.zeros((0, self.n_channels), dtype=np.complex128) if h is None else h.frames(hop_ms)
