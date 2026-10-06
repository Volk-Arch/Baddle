"""Cochlea — gammatone bank on the ERB scale → per-channel envelope ⊕ phase (Hilbert), per band, not averaged.
One sound — one pass (`hear` → `Heard`); microphone and own mouth (`hearing/words`) alike.
"""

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

    def _vector(self, lo: int = 0, hi: "int | None" = None) -> np.ndarray:
        """Окно → Σ env·e^{iφ} / длина: блуждающая фаза гасит канал."""
        e = self.env[:, lo:hi]
        n = int(e.shape[1])
        if n == 0:
            return np.zeros(self.n_channels, dtype=np.complex128)
        return (e * np.exp(1j * self.phase[:, lo:hi])).sum(axis=1) / n

    def _frame(self, lo: int, hi: int) -> np.ndarray:
        """Кадр → средняя огибающая ⊕ взвешенная ею круговая фаза: на ~10 мс фаза не блуждает, гасить нечем."""
        e = self.env[:, lo:hi]
        if e.shape[1] == 0:
            return np.zeros(self.n_channels, dtype=np.complex128)
        p = self.phase[:, lo:hi]
        return e.mean(axis=1) * np.exp(1j * np.angle((e * np.exp(1j * p)).sum(axis=1)))

    def whole(self) -> np.ndarray:
        """→ (C,) комплексных."""
        return self._vector()

    def slices(self, n: int) -> np.ndarray:
        """`n` равных долей → (n·C,): порядок звука."""
        N, C = int(self.env.shape[1]), self.n_channels
        b = np.linspace(0, N, int(n) + 1, dtype=int)
        out = np.zeros(int(n) * C, dtype=np.complex128)
        for f in range(int(n)):
            if int(b[f + 1]) - int(b[f]) >= 2:
                out[f * C:(f + 1) * C] = self._vector(int(b[f]), int(b[f + 1]))
        return out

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

    def colour(self) -> np.ndarray:
        """Цвет голоса: доля энергии полос (L1)."""
        e = np.abs(self.whole())
        total = float(e.sum())
        return e / total if total > 1e-9 else e


def phases_of(c: np.ndarray) -> np.ndarray:
    """(C,) фаз ∈ [0, 2π): log1p (волосковая клетка) → z внутри звука → tanh; тихие полосы у 0, громкие у 2π, при
    любой громкости. Не фаза Гильберта: на ~300 мс низкие каналы залипают у π."""
    c = np.asarray(c)
    if not np.any(np.abs(c) > 1e-9):
        return np.zeros(c.shape, dtype=float)
    env = np.abs(c)
    # ×1000 разводит огибающую ~1e-4…1 перед z; log1p держит ноль нулём
    log_env = np.log1p(env * 1000.0)
    sigma = float(log_env.std())
    if sigma < 1e-9:
        return np.zeros(c.shape, dtype=float)
    z = (log_env - float(log_env.mean())) / sigma
    return ((np.tanh(z) + 1.0) * np.pi) % (2 * np.pi)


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


def cochlear_proximity(a: np.ndarray, b: np.ndarray) -> float:
    """∈ [−1, 1]: cos of channel phase differences weighted by summed envelopes (a band loud in either counts)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    w = np.abs(a) + np.abs(b)
    d = np.cos(np.angle(a) - np.angle(b))
    return float((w * d).sum() / float(w.sum())) if float(w.sum()) > 0 else float(d.mean())


def cochlear_sequence_proximity(
    a_frames: np.ndarray, b_frames: np.ndarray, n_frames: int,
) -> float:
    """∈ [0, 1]: band-energy cosine over ordered slices (energy — a short frame's phase hangs on its boundary)."""
    a = np.asarray(a_frames)
    b = np.asarray(b_frames)
    if a.shape != b.shape or a.size == 0 or n_frames <= 0:
        return 0.0
    ch = a.size // int(n_frames)
    if ch <= 0:
        return 0.0
    sims: list[float] = []
    for f in range(int(n_frames)):
        ea = np.abs(a[f * ch:(f + 1) * ch])
        eb = np.abs(b[f * ch:(f + 1) * ch])
        na, nb = float(np.linalg.norm(ea)), float(np.linalg.norm(eb))
        if na < 1e-9 or nb < 1e-9:
            continue                             # a silent slice carries no shape
        sims.append(float(ea @ eb) / (na * nb))
    return float(np.mean(sims)) if sims else 0.0


# slices of a sound's signature — rising vs falling, onset order; выбрано
SOUND_N_FRAMES = 4


def sound_signature(heard: "Heard | None") -> "dict | None":
    """Отпечаток одного прохода {phases, complex, frames, n_frames}; None у молчания."""
    if heard is None:
        return None
    c = heard.whole()
    if not np.any(np.abs(c) > 1e-9):
        return None
    return {"phases": phases_of(c), "complex": c,
            "frames": heard.slices(SOUND_N_FRAMES), "n_frames": SOUND_N_FRAMES}


def sound_resemblance(a: dict, b: dict) -> float:
    """∈ [−1, 1]: by slices when both shapes match (a sound and its reverse differ), else whole-signal."""
    af, bf = a["frames"], b["frames"]
    if af is not None and bf is not None:
        af, bf = np.asarray(af), np.asarray(bf)
        if af.shape == bf.shape:
            return cochlear_sequence_proximity(af, bf, int(a["n_frames"]))
    return cochlear_proximity(np.asarray(a["complex"]), np.asarray(b["complex"]))
