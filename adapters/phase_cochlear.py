"""CochlearPhaseAdapter — gammatone ERB filter bank → per-channel phase + envelope.

Where the V1 audio adapter (снесён 08-09) summarised a waveform by 6
global spectral statistics (mean energy, centroid, zcr, …) and squashes them
into 8 phase channels, this adapter keeps the COCHLEAR identity: 24 bandpass
filters spaced on the ERB scale (the same rate the inner ear uses), each one
yielding its own instantaneous phase + envelope via the Hilbert transform.
The output is a 24-dim phase vector whose channels mean «which frequency band
just heard energy, and at what phase», not «average centroid».

Why we need it:
- его глобальные средние делали «дом» и «кот» почти неразличимыми
  (similar duration + similar formant span → similar averages). At phoneme-
  level discrimination this is too coarse.
- Real cochleas don't average — each hair cell rides its own channel, and the
  brain's phoneme detector reads the per-channel pattern over time.
- For Baddle's symmetric text/audio path: text → IPA → pseudo-audio →
  CochlearPhaseAdapter → 24 phases. Microphone → SAME adapter → 24 phases.
  One function, two inputs — the substrate doesn't distinguish.

API: `encode(audio)` returns (n_channels,)
real phase array ∈ [0, 2π). Plus `encode_complex(audio)` returns the same
in complex form (envelope · e^iφ) so callers can do envelope-weighted
similarity (a quiet channel shouldn't dominate distance).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import hilbert

PHONEMIC_DIM = 24        # каналов улитки = ширина фонемного слота коры: ухо, рот-внутри и свой мотор входят одним слотом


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
    """24-channel ERB gammatone bank → instantaneous phase per channel.

    Build the filter bank once at construction (kernels are static for a given
    sample rate); encode() is then O(n_channels · n_samples) FFT-convolution
    + Hilbert per channel, ~few ms for word-length audio.

    Output convention: (n_channels,) phases ∈ [0, 2π), envelope-weighted
    circular mean per channel. Silent / empty input → zeros.
    """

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
        """Returns (n_channels,) complex — envelope · e^iφ per channel.

        Magnitude = how strongly the band fired during the sample (mean envelope);
        phase = where its energy peaked in cycle terms (envelope-weighted circular
        mean of the instantaneous phase). Quiet channels have near-zero magnitude
        so similarity metrics built on this naturally discount them.
        """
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
            # Energy-weighted circular sum → vector whose angle is the dominant
            # phase, magnitude is the channel's overall presence.
            z = np.sum(envelope * np.exp(1j * phase))
            n = len(envelope)
            if n > 0:
                z = z / n
            out[i] = z
        return out

    def encode(self, audio: Optional[np.ndarray]) -> np.ndarray:
        """Returns (n_channels,) phases ∈ [0, 2π).

        Maps per-channel envelope ENERGY (not Hilbert circular-mean phase) to
        phase via log-envelope + per-signal z-score + tanh. Equivalent to
        log-mel-style features (the standard speech-processing reduction
        that mirrors real cochlear log compression) normalised across the
        bank так каждый сигнал использует full [0, 2π) range — quiet bands
        sit near 0, loud bands near 2π, regardless of overall signal volume.

        Why not Hilbert mean phase: on short signals (~300 ms) low-freq
        channels integrate too few carrier cycles for a meaningful circular
        mean — they saturate near π regardless of input. Cortical input wants
        DISCRIMINATING phases, not the instantaneous phase of the analytic
        signal. encode_complex() retains the analytic form for callers that
        want envelope-weighted similarity metrics (measurement, retrieval).

        Why log + z-score: real cochlear hair-cell output is logarithmic in
        intensity (a vowel peak vs near-silence spans ~4 orders of magnitude;
        linear normalisation crushes everything into extremes). z-scoring on
        the log scale then puts the channel ranking (which bands are loud
        RELATIVE к the signal's typical loudness) into a bounded form ready
        to map к phase via tanh.
        """
        c = self.encode_complex(audio)
        if not np.any(np.abs(c) > 1e-9):
            return np.zeros(self.n_channels)
        env = np.abs(c)
        # Logarithmic compression — log1p so silent channels go к 0 cleanly.
        # Scale by 1000 brings typical envelope range (~1e-4 .. ~1) into a
        # ~7-decade log span before z-score, similar to human cochlear nucleus.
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
        """Time-resolved cochlear pattern: split audio into `n_frames` equal
        segments and stack each frame's 24-dim complex vector into one flat
        (n_frames * n_channels,) array.

        WARNING: equal-N-frames mis-aligns words of different durations (a 3-phoneme
        word and a 10-phoneme word both get 5 frames so their phonemes don't
        line up). Use only when signals have similar length. Prefer
        encode_complex_frames(hop_ms=…) for natural-length frame sequences;
        time alignment then comes from a downstream model (the substrate's
        multi-scale ensemble carries it through natural frequencies).
        """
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
        """Per-frame cochlear analysis at a FIXED rate (default 100 Hz / 10 ms hop).

        Filter the full audio through the gammatone bank once (so each channel
        has its full Hilbert envelope + phase), then sample at frame centres:
        per channel at each frame the value is envelope-weighted circular mean
        of phase, complex, over the [-hop/2, +hop/2] window around the centre.

        Returns (n_frames, n_channels) complex. Short audio → few frames,
        long audio → many — natural-length sequence so a downstream temporal
        model (PhonemeEnsemble) can integrate over the actual duration without
        forced equal-N alignment.
        """
        if audio is None or len(audio) == 0:
            return np.zeros((0, self.n_channels), dtype=np.complex128)
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        n = len(x)
        hop = max(int(self.sr * hop_ms / 1000.0), 1)
        n_frames = max((n + hop - 1) // hop, 1)
        # Filter full audio once per channel + take Hilbert → analytic.
        out = np.zeros((n_frames, self.n_channels), dtype=np.complex128)
        for i, ir in enumerate(self._impulses):
            filtered = np.convolve(x, ir, mode="same")
            analytic = hilbert(filtered)
            envelope = np.abs(analytic)
            phase = np.angle(analytic)
            # Frame-window each channel: centre at frame * hop, window ± hop/2.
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
    """Envelope-weighted resemblance between two `encode_complex` cochlear vectors.

    Both are (n_channels,) complex (envelope · e^iφ). Returns the substrate's own
    `phase_proximity` over the per-channel phases, weighted by the SUMMED envelopes
    so a band that was loud in EITHER signal carries the comparison and quiet bands
    don't dilute it — the same envelope-weighted resonance the market path uses.
    ∈ [−1, 1]; 1 = same spectral fingerprint, ≤0 = unrelated.

    This is the audio path's recall metric — NOT phase_memory's `circular_similarity`
    on `encode()` phases, which is shift-invariant and amplitude-blind, so it can't
    tell a whistle from a hum (both reduce to one z-scored peak). Measured in
    scripts/sound_memory_probe.py: env-weighted ranks correctly (whistle→whistle
    +1.0, hum +0.5, noise −0.4) where circular collapses them all to ~0.9.
    """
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
    """Temporal resemblance between two framed cochlear signatures.

    Each input is a flat (n_frames · n_channels,) complex array from
    `encode_complex_framed` — the sound split into `n_frames` equal time slices,
    each an envelope·e^iφ cochlear vector. Returns the per-frame ENERGY-profile
    cosine averaged frame-by-frame: how the band ENERGIES (|·|, which bands are
    loud in each ordered slice) evolve, NOT the per-frame phase.

    Why energy, not phase: the Hilbert phase of a short frame is hypersensitive to
    exactly where the frame boundary falls in the waveform's cycles, so the same
    sound at a slightly different pitch gives erratic per-frame phase (measured:
    swings 0.0↔1.0 across frame counts). The band-energy profile is phase-free and
    stable, and it is what carries temporal evolution.

    What it adds over the whole-signal metric: a rising chirp and a falling chirp
    share the SAME average spectrum (whole-signal ≈ 1) but opposite evolution —
    frame 0 (low bands loud) of one vs frame 0 (high bands loud) of the other is a
    poor energy match, so the sequence proximity is low. Captures temporal order
    («кот» vs «ток») and attack/decay shape. Coarse equal-N split aligns
    same-duration repeats; it does NOT time-warp differently-paced words. ∈ [0, 1].
    """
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


# Frames in a heard sound's temporal signature — 4 equal time-slices capture how
# the sound evolves (rising vs falling, onset order); short of phoneme time-warp.
SOUND_N_FRAMES = 4


def sound_signature(adapter, waveform: np.ndarray) -> "dict | None":
    """A heard sound's cochlear fingerprint — the ONE encoding the memory uses.

    Returns `{"phases", "complex", "frames", "n_frames"}` — the production phases
    (`encode`, «how it sounded» / what Q10 replay feeds back to cortex), the
    whole-signal envelope·e^iφ, and the per-frame temporal signature — or None if
    the sound is silent. Arrays are numpy; the memory serialises them for storage.
    """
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
    """How alike two `sound_signature`s are — the ONE resemblance metric.

    Temporal (per-frame energy evolution, `cochlear_sequence_proximity`) when BOTH
    carry frames, so a sound and its time-reverse are told apart; else whole-signal
    envelope-weighted (`cochlear_proximity`). ∈ [−1, 1]; 1 = the same sound.
    """
    af, bf = a.get("frames"), b.get("frames")
    if af is not None and bf is not None:
        af, bf = np.asarray(af), np.asarray(bf)
        if af.shape == bf.shape:
            return cochlear_sequence_proximity(af, bf, int(a.get("n_frames", SOUND_N_FRAMES)))
    return cochlear_proximity(np.asarray(a["complex"]), np.asarray(b["complex"]))
