"""Cochlea — a gammatone bank on the ERB scale → per-channel phase ⊕ envelope (Hilbert).

Per band, not a global spectral average: averages make words of similar length and formant span («дом», «кот»)
almost identical. The microphone and the substrate's own mouth (`process/hearing`) go through the same adapter.
`encode` → (n_channels,) phases ∈ [0, 2π); `encode_complex` → envelope·e^iφ for envelope-weighted similarity.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import hilbert

PHONEMIC_DIM = 24        # каналов улитки; улитка одна на ухо и рот


def _erb_centre_freqs(low_hz: float, high_hz: float, n: int) -> np.ndarray:
    """N centre frequencies spaced linearly on the ERB-rate scale.

    ERB rate (Moore & Glasberg 1990): erb_rate(f) = 21.4 · log10(0.00437·f + 1).
    Linear spacing in rate ≈ log spacing in Hz on the low end (where the cochlea
    has fine resolution) and gentler spacing on the high end.
    """
    rate_low = 21.4 * np.log10(0.00437 * low_hz + 1.0)
    rate_high = 21.4 * np.log10(0.00437 * high_hz + 1.0)
    rates = np.linspace(rate_low, rate_high, n)
    return (10 ** (rates / 21.4) - 1.0) / 0.00437


def _gammatone_impulse(cf: float, sr: int, duration: float = 0.04) -> np.ndarray:
    """Order-4 gammatone impulse response centred at `cf` Hz.

    The standard cochlear filter model — a gamma envelope (t^(n-1)·e^-bt)
    modulating a carrier at the centre frequency. Bandwidth b is set from
    the ERB at cf so the bank tiles the spectrum like the real ear does.
    """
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


class CochlearPhaseAdapter:
    """ERB gammatone bank; kernels are built once per sample rate, encoding is a convolution ⊕ Hilbert per channel.
    Silent or empty input → zeros."""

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
        self._impulses = [
            _gammatone_impulse(cf, sr, ir_duration) for cf in self.centre_freqs
        ]

    def _filter_channels(self, x: np.ndarray) -> np.ndarray:
        """Apply every gammatone in parallel → (n_channels, n_samples) array."""
        n = len(x)
        out = np.zeros((self.n_channels, n), dtype=np.float64)
        for i, ir in enumerate(self._impulses):
            out[i] = np.convolve(x, ir, mode="same")
        return out

    def encode_complex(self, audio: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) complex — envelope·e^iφ per channel: magnitude = mean envelope, phase = envelope-weighted
        circular mean of the instantaneous phase. Quiet channels come out near zero and so weigh little."""
        if audio is None or len(audio) == 0:
            return np.zeros(self.n_channels, dtype=np.complex128)
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim != 1:
            x = x.reshape(-1)
        channels = self._filter_channels(x)
        out = np.zeros(self.n_channels, dtype=np.complex128)
        for i in range(self.n_channels):
            analytic = hilbert(channels[i])
            envelope = np.abs(analytic)
            phase = np.angle(analytic)
            z = np.sum(envelope * np.exp(1j * phase))
            n = len(envelope)
            if n > 0:
                z = z / n
            out[i] = z
        return out

    def encode(self, audio: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) phases ∈ [0, 2π) from band energy: log envelope → z-score within the signal → tanh → phase,
        so quiet bands sit near 0 and loud ones near 2π whatever the volume. Not the Hilbert mean phase: on ~300 ms
        signals the low channels see too few cycles and saturate near π."""
        c = self.encode_complex(audio)
        if not np.any(np.abs(c) > 1e-9):
            return np.zeros(self.n_channels)
        env = np.abs(c)
        # log compression, as in hair cells: ×1000 spreads the envelope range ~1e-4…1 before the z-score; log1p keeps 0 at 0
        log_env = np.log1p(env * 1000.0)
        mu = float(log_env.mean())
        sigma = float(log_env.std())
        if sigma < 1e-9:
            return np.zeros(self.n_channels)
        z = (log_env - mu) / sigma     # signal-internal z-score, mean 0 std 1
        squashed = np.tanh(z)          # ≈ [-0.76 .. +0.76] at z=±1, near limits at z=±2
        phases = (squashed + 1.0) * np.pi
        return phases % (2 * np.pi)

    def encode_complex_framed(
        self,
        audio: Optional[np.ndarray],
        n_frames: int = 5,
    ) -> np.ndarray:
        """`encode_complex` of `n_frames` equal slices, flat (n_frames · n_channels,). Equal slices align only signals of
        similar length; natural-length sequences — `encode_complex_frames`."""
        if audio is None or len(audio) == 0:
            return np.zeros(n_frames * self.n_channels, dtype=np.complex128)
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        n = len(x)
        bounds = np.linspace(0, n, n_frames + 1, dtype=int)
        out = np.zeros(n_frames * self.n_channels, dtype=np.complex128)
        for f in range(n_frames):
            chunk = x[bounds[f]:bounds[f + 1]]
            if len(chunk) < 2:
                continue
            c = self.encode_complex(chunk)
            out[f * self.n_channels:(f + 1) * self.n_channels] = c
        return out

    def encode_complex_frames(
        self,
        audio: Optional[np.ndarray],
        hop_ms: float = 10.0,
    ) -> np.ndarray:
        """Frames at a fixed rate (`hop_ms`) → (n_frames, n_channels) complex: the signal is filtered once, each frame is
        the mean envelope · e^(envelope-weighted mean phase) over ±hop/2. The length follows the audio; the ear aligns
        sequences by DTW (`process/hearing`)."""
        if audio is None or len(audio) == 0:
            return np.zeros((0, self.n_channels), dtype=np.complex128)
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        n = len(x)
        hop = max(int(self.sr * hop_ms / 1000.0), 1)
        n_frames = max((n + hop - 1) // hop, 1)
        out = np.zeros((n_frames, self.n_channels), dtype=np.complex128)
        for i, ir in enumerate(self._impulses):
            filtered = np.convolve(x, ir, mode="same")
            analytic = hilbert(filtered)
            envelope = np.abs(analytic)
            phase = np.angle(analytic)
            for f in range(n_frames):
                lo = max(f * hop - hop // 2, 0)
                hi = min(f * hop + hop // 2, n)
                if hi <= lo:
                    continue
                e = envelope[lo:hi]
                p = phase[lo:hi]
                z = float(np.mean(e)) * np.exp(1j * np.angle(np.sum(e * np.exp(1j * p))))
                out[f, i] = z
        return out

    def encode_silent(self) -> np.ndarray:
        return np.zeros(self.n_channels)


def cochlear_proximity(a: np.ndarray, b: np.ndarray) -> float:
    """Resemblance of two `encode_complex` vectors ∈ [−1, 1]: `phase_proximity` of the channel phases weighted by the
    summed envelopes, so a band loud in either signal counts and quiet bands do not dilute it. Not
    `circular_similarity` on `encode` phases — that is amplitude-blind and cannot tell a whistle from a hum."""
    from core.phase_memory import phase_proximity

    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    weights = np.abs(a) + np.abs(b)
    return float(phase_proximity(np.angle(a), np.angle(b), weights=weights))


def cochlear_sequence_proximity(
    a_frames: np.ndarray, b_frames: np.ndarray, n_frames: int,
) -> float:
    """Temporal resemblance ∈ [0, 1] of two `encode_complex_framed` signatures: the band-energy cosine averaged over
    the ordered slices. Tells apart sounds with one average spectrum and opposite evolution (a rising and a falling
    chirp, «кот» and «ток»). Energy, not phase: the phase of a short frame hangs on where its boundary falls in the
    cycle. Equal slices do not time-warp differently paced words."""
    a = np.asarray(a_frames)
    b = np.asarray(b_frames)
    if a.shape != b.shape or a.size == 0 or n_frames <= 0:
        return 0.0
    ch = a.size // int(n_frames)
    if ch <= 0:
        return 0.0
    sims: list[float] = []
    for f in range(int(n_frames)):
        ea = np.abs(a[f * ch:(f + 1) * ch])      # per-band energy, this slice
        eb = np.abs(b[f * ch:(f + 1) * ch])
        na, nb = float(np.linalg.norm(ea)), float(np.linalg.norm(eb))
        if na < 1e-9 or nb < 1e-9:
            continue                             # a silent slice carries no shape
        sims.append(float(ea @ eb) / (na * nb))  # cosine on the energy profile
    return float(np.mean(sims)) if sims else 0.0


# Equal time slices of a heard sound's signature — enough for rising vs falling and onset order.
SOUND_N_FRAMES = 4


def sound_signature(adapter, waveform: np.ndarray) -> "dict | None":
    """A heard sound's cochlear fingerprint `{"phases", "complex", "frames", "n_frames"}` — `encode`, whole-signal
    `encode_complex` and `encode_complex_framed` as numpy arrays (the sound memory serialises them); None if silent."""
    wf = np.asarray(waveform)
    try:
        c = adapter.encode_complex(wf)
    except Exception:
        return None
    if not np.any(np.abs(c) > 1e-9):
        return None
    try:
        phases = adapter.encode(wf)
    except Exception:
        phases = adapter.encode_silent()
    try:
        frames = adapter.encode_complex_framed(wf, n_frames=SOUND_N_FRAMES)
    except Exception:
        frames = None
    return {"phases": phases, "complex": c, "frames": frames, "n_frames": SOUND_N_FRAMES}


def sound_resemblance(a: dict, b: dict) -> float:
    """How alike two `sound_signature`s are, ∈ [−1, 1]: temporal (`cochlear_sequence_proximity`) when both carry
    frames of one shape, so a sound and its time-reverse differ; else whole-signal (`cochlear_proximity`)."""
    af, bf = a["frames"], b["frames"]
    if af is not None and bf is not None:
        af, bf = np.asarray(af), np.asarray(bf)
        if af.shape == bf.shape:
            return cochlear_sequence_proximity(af, bf, int(a["n_frames"]))
    return cochlear_proximity(np.asarray(a["complex"]), np.asarray(b["complex"]))
