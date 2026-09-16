"""Cochlea — a gammatone bank on the ERB scale → per-channel phase ⊕ envelope (Hilbert).

Per band, not a global spectral average: averages make words of similar length and formant span («дом», «кот»)
almost identical. The microphone and the substrate's own mouth (`process/hearing`) go through the same adapter.
Один звук — один проход банка (`PhaseCochlear.hear` → `Heard`); всё остальное — свёртки этого прохода: звук
целиком, его доли, его кадры, цвет голоса.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import hilbert, oaconvolve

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


class Heard:
    """Один проход улитки по звуку: огибающая и мгновенная фаза каждого канала, обе (C, N). Всё, чем звук читается
    дальше, — свёртка этого прохода: звук целиком, его доли, его кадры, цвет голоса. Дважды один и тот же звук
    улитка не фильтрует — у зверя вторая улитка для этого не отрастает."""

    __slots__ = ("env", "phase", "sr")

    def __init__(self, env: np.ndarray, phase: np.ndarray, sr: float):
        self.env, self.phase, self.sr = env, phase, float(sr)

    @property
    def n_channels(self) -> int:
        return int(self.env.shape[0])

    def _vector(self, lo: int = 0, hi: "int | None" = None) -> np.ndarray:
        """Окно ОДНИМ вектором: e^{iφ} с весом огибающей, делённое на длину окна. Блуждающая фаза гасит канал сама,
        поэтому тихий и «размазанный» канал выходит около нуля и весит мало."""
        e = self.env[:, lo:hi]
        n = int(e.shape[1])
        if n == 0:
            return np.zeros(self.n_channels, dtype=np.complex128)
        return (e * np.exp(1j * self.phase[:, lo:hi])).sum(axis=1) / n

    def _frame(self, lo: int, hi: int) -> np.ndarray:
        """Окно ЭНЕРГИЕЙ ⊕ ФАЗОЙ: величина — средняя огибающая, фаза — взвешенная ею круговая средняя. На кадре в
        десяток миллисекунд фаза блуждать не успевает, и гасить его нечем — потому закон здесь другой, чем у целого."""
        e = self.env[:, lo:hi]
        if e.shape[1] == 0:
            return np.zeros(self.n_channels, dtype=np.complex128)
        p = self.phase[:, lo:hi]
        return e.mean(axis=1) * np.exp(1j * np.angle((e * np.exp(1j * p)).sum(axis=1)))

    def whole(self) -> np.ndarray:
        """Звук целиком — (C,) комплексных."""
        return self._vector()

    def slices(self, n: int) -> np.ndarray:
        """`n` равных долей подряд, одной строкой (n·C,): по ним слышно, что звук шёл именно так, а не наоборот
        («кот» против «ток»). Доли режутся у одного прохода, а не фильтруются заново."""
        N, C = int(self.env.shape[1]), self.n_channels
        b = np.linspace(0, N, int(n) + 1, dtype=int)
        out = np.zeros(int(n) * C, dtype=np.complex128)
        for f in range(int(n)):
            if int(b[f + 1]) - int(b[f]) >= 2:
                out[f * C:(f + 1) * C] = self._vector(int(b[f]), int(b[f + 1]))
        return out

    def frames(self, hop_ms: float = 10.0) -> np.ndarray:
        """Кадры постоянным шагом, (n_frames, C): длина идёт за звуком, а последовательности ухо равняет DTW
        (`process/hearing`)."""
        N, C = int(self.env.shape[1]), self.n_channels
        hop = max(int(self.sr * float(hop_ms) / 1000.0), 1)
        n_frames = max((N + hop - 1) // hop, 1)
        out = np.zeros((n_frames, C), dtype=np.complex128)
        for f in range(n_frames):
            lo, hi = max(f * hop - hop // 2, 0), min(f * hop + hop // 2, N)
            if hi > lo:
                out[f] = self._frame(lo, hi)
        return out

    def phases(self) -> np.ndarray:
        """(C,) фаз ∈ [0, 2π) из энергии полос — `phases_of` от звука целиком."""
        return phases_of(self.whole())

    def colour(self) -> np.ndarray:
        """Цвет голоса — доля энергии по полосам (L1): форма речевого тракта, а не громкость."""
        e = np.abs(self.whole())
        total = float(e.sum())
        return e / total if total > 1e-9 else e


def phases_of(c: np.ndarray) -> np.ndarray:
    """(C,) фаз ∈ [0, 2π) из энергии полос: лог-сжатие (волосковая клетка), z-оценка внутри самого звука, tanh —
    тихие полосы у 0, громкие у 2π, при любой громкости. Не средняя фаза Гильберта: на ~300 мс низкие каналы
    видят слишком мало циклов и залипают у π."""
    c = np.asarray(c)
    if not np.any(np.abs(c) > 1e-9):
        return np.zeros(c.shape, dtype=float)
    env = np.abs(c)
    # ×1000 разводит диапазон огибающей ~1e-4…1 перед z-оценкой; log1p оставляет ноль нулём
    log_env = np.log1p(env * 1000.0)
    sigma = float(log_env.std())
    if sigma < 1e-9:
        return np.zeros(c.shape, dtype=float)
    z = (log_env - float(log_env.mean())) / sigma
    return ((np.tanh(z) + 1.0) * np.pi) % (2 * np.pi)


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
        # банк одной матрицей (C, K): все каналы сворачиваются разом, одним перекрытием-сложением
        self._bank = np.stack([_gammatone_impulse(cf, sr, ir_duration) for cf in self.centre_freqs])

    def hear(self, audio: Optional[np.ndarray]) -> "Heard | None":
        """ОДИН проход улитки: весь банк по звуку разом ⊕ аналитический сигнал — огибающая и фаза каналов.
        Дальше читают уже его (`Heard`). Пустой звук → None."""
        if audio is None or len(audio) == 0:
            return None
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        # звук раздаётся всем каналам разом: у  оси, по которым не сворачивают, должны СОВПАДАТЬ —
        # (1, N) против (C, K) она молча свернёт одним каналом
        a = hilbert(oaconvolve(np.broadcast_to(x, (self.n_channels, x.size)), self._bank, mode="same", axes=1),
                    axis=-1)
        return Heard(np.abs(a), np.angle(a), self.sr)

    def encode_complex(self, audio: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) комплексных — звук целиком одним проходом (`hear` ⊕ `Heard.whole`)."""
        h = self.hear(audio)
        return np.zeros(self.n_channels, dtype=np.complex128) if h is None else h.whole()

    def encode(self, audio: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) фаз ∈ [0, 2π) — тем же проходом (`phases_of`)."""
        h = self.hear(audio)
        return np.zeros(self.n_channels) if h is None else h.phases()

    def encode_complex_frames(self, audio: Optional[np.ndarray], hop_ms: float = 10.0) -> np.ndarray:
        """Кадры постоянным шагом — тем же проходом (`Heard.frames`)."""
        h = self.hear(audio)
        return np.zeros((0, self.n_channels), dtype=np.complex128) if h is None else h.frames(hop_ms)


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
    """Temporal resemblance ∈ [0, 1] of two sliced signatures (`Heard.slices`): the band-energy cosine averaged over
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


def sound_signature(heard: "Heard | None") -> "dict | None":
    """Отпечаток услышанного `{"phases", "complex", "frames", "n_frames"}` — звук целиком, его фазы и его доли,
    всё от ОДНОГО прохода улитки (`PhaseCochlear.hear`); None у молчания. Память звука его сериализует."""
    if heard is None:
        return None
    c = heard.whole()
    if not np.any(np.abs(c) > 1e-9):
        return None
    return {"phases": phases_of(c), "complex": c,
            "frames": heard.slices(SOUND_N_FRAMES), "n_frames": SOUND_N_FRAMES}


def sound_resemblance(a: dict, b: dict) -> float:
    """How alike two `sound_signature`s are, ∈ [−1, 1]: temporal (`cochlear_sequence_proximity`) when both carry
    frames of one shape, so a sound and its time-reverse differ; else whole-signal (`cochlear_proximity`)."""
    af, bf = a["frames"], b["frames"]
    if af is not None and bf is not None:
        af, bf = np.asarray(af), np.asarray(bf)
        if af.shape == bf.shape:
            return cochlear_sequence_proximity(af, bf, int(a["n_frames"]))
    return cochlear_proximity(np.asarray(a["complex"]), np.asarray(b["complex"]))
