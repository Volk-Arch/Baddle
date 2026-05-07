"""Wave Overlay MVP — minimal runnable reference implementation.

Demonstrates ядро архитектуры из planning/wave-overlay-spec.md в ~500 LOC:

  • Oscillator + TimeOscillator (multi-period: circadian / ultradian / infradian)
  • MultiChannelResonator (32 independent input channels → 64 coupled
    oscillators network, Kuramoto-style synchronization)
  • SensorAdapter Protocol — extensible interface для new modalities
  • ResonatorMemory с resonance recall (cosine similarity)
  • WaveGenerator (G1 SDE noise + G2 predictive rollouts + G4 spontaneous
    questions on dissonance/pattern match)
  • Phase variance metric для automatic dissonance detection

Не production code — reference что демонстрирует physics + structure.
Runs locally на любом CPU. Замените SensorAdapter stubs на real encoders
(sentence-transformer / librosa / MediaPipe / CLIP) для production use.

Dependencies:
  pip install numpy pytest

Run tests:
  python -m pytest test_wave_overlay_mvp.py -v
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import numpy as np


# ── Configuration ────────────────────────────────────────────────────────
#
# Frequencies в rad/sec (2π × Hz). Hebbian/persist rates per-second —
# независимы от tick rate (decoupling time scale от sampling resolution).

DIM_INTERNAL = 64           # Internal oscillator network size
N_INPUT_CHANNELS = 32       # Independent input channels (no premature aggregation)
DT = 0.005                  # 5ms tick = 200 Hz sampling (Nyquist для 50 Hz top)

# Frequency band — log-uniform spread от delta до gamma.
# Архитектурная идея: разные «слои волн» — это разные частотные полосы на
# одном substrate. Delta osc подхватывает медленные изменения, gamma — быстрые
# события. Кurамото-coupling not enforces global sync (Kc высокий для wide
# band) — partial sync within freq neighborhoods, разные bands не интерферят
# («сильно разные не пересекаются»).
FREQ_BAND_HZ = (1.0, 50.0)  # delta ↔ high-gamma

# Kuramoto coupling в rad/sec. Должен быть достаточно мал чтобы input drive
# мог dominate phase dynamics — иначе coupling syncs oscillators globally
# независимо от input. K=3 << global Kc — drive-driven dynamics dominate.
COUPLING_K_RAD_PER_SEC = 3.0

# Noise σ в rad/sec — angular velocity drift baseline для G1 SDE.
# Малый — чтобы noise не overshadow drive-driven phase modulation.
# Прежний 2.5 давал ~4 rad phase drift за 3 sec warmup, полностью убивая
# coherence detection. С 0.1 — drift ≈ 0.17 rad за 3 sec, signal visible.
NOISE_BASELINE = 0.1

# Time oscillator modulation strength — small relative to natural freq scale
# (~2% of freq center), чтобы circadian/ultradian не overpower input dynamics.
TIME_MOD_STRENGTH = 5.0

# Hebbian dynamics — per-second rates, dt-independent. Combined act as
# «канавки»: репеатед co-activation strengthens net (gain > decay), unused
# decay → forgotten. Decay timescale = 1/decay_per_sec = 200 sec ≈ 3.3 min,
# biological STDP / short-term plasticity range.
HEBBIAN_LR_PER_SEC = 0.05
HEBBIAN_DECAY_PER_SEC = 0.005

# Encoder persistence — half-life в реальных секундах. Wave-like input
# decay: текст «calm» в tick 0 продолжает воздействовать ~1 sec со slow fade.
PERSIST_HALF_LIFE_SEC = 1.0

MEMORY_CAPACITY = 1000      # Max stored memory entries


# ── Oscillator primitives ────────────────────────────────────────────────

class Oscillator:
    """Single oscillator — phase + natural frequency."""
    __slots__ = ('phase', 'freq')

    def __init__(self, freq: float):
        self.phase = float(np.random.uniform(0, 2 * np.pi))
        self.freq = freq

    def step(self, dt: float, external_force: float = 0.0) -> None:
        self.phase = (self.phase + (self.freq + external_force) * dt) % (2 * np.pi)

    @property
    def projection(self) -> float:
        """cos(phase) ∈ [-1, 1] — readout for state vector."""
        return float(np.cos(self.phase))


class TimeOscillator:
    """Multi-period time oscillator — tracks circadian / ultradian / infradian
    phases independently. Modulates other oscillators в loop_engine.

    Cyclical encoding via sin/cos pairs preserves phase distance над wrap-
    around (sin/cos vector close iff phases close в circular sense).

    `sync_to_now=True` (default) initializes phases from wall-clock — circadian
    phase соответствует реальному часу дня. Без этого «9 утра» имеет phase 0
    и predictive prior emerges не туда.
    """

    PERIODS_SECONDS = {
        'circadian': 24 * 3600,         # 24h day/night cycle
        'ultradian': 90 * 60,           # 90 min focus/rest
        'infradian': 7 * 24 * 3600,     # weekly rhythm
    }

    def __init__(self, sync_to_now: bool = True):
        if sync_to_now:
            import datetime as _dt
            now = _dt.datetime.now()
            secs_today = now.hour * 3600 + now.minute * 60 + now.second
            secs_week = now.weekday() * 86400 + secs_today
            self.phases: dict[str, float] = {
                'circadian': 2 * np.pi * secs_today / self.PERIODS_SECONDS['circadian'],
                'ultradian': 2 * np.pi * (secs_today % self.PERIODS_SECONDS['ultradian']) / self.PERIODS_SECONDS['ultradian'],
                'infradian': 2 * np.pi * secs_week / self.PERIODS_SECONDS['infradian'],
            }
        else:
            self.phases = {name: 0.0 for name in self.PERIODS_SECONDS}

    def step(self, dt_seconds: float) -> None:
        for name, period in self.PERIODS_SECONDS.items():
            angular_velocity = 2 * np.pi / period
            self.phases[name] = (self.phases[name] + angular_velocity * dt_seconds) % (2 * np.pi)

    def vector(self) -> np.ndarray:
        """6-dim cyclical encoding (sin/cos for each period)."""
        return np.array([
            np.sin(self.phases['circadian']),
            np.cos(self.phases['circadian']),
            np.sin(self.phases['ultradian']),
            np.cos(self.phases['ultradian']),
            np.sin(self.phases['infradian']),
            np.cos(self.phases['infradian']),
        ])


# ── Sensor adapter protocol ──────────────────────────────────────────────

class SensorAdapter(Protocol):
    """Universal sensor interface. Adding new modality = new adapter,
    zero core changes. Implementations: TextAdapter, AudioAdapter,
    VideoAdapter, HRVAdapter.
    """
    n_channels: int  # Channels this adapter contributes to input

    def encode(self, raw_data: Any) -> np.ndarray:
        """Raw data → channel values shape (n_channels,) bounded [-1, 1]."""
        ...


class TextAdapter:
    """Text → 8 channels via sentence-transformer (`all-MiniLM-L6-v2` ~80MB).

    First instantiation loads model (lazy class-level cache, one model для всех
    instances). Subsequent encode() calls ~5-20ms на CPU per text.

    Pipeline:
    1. `model.encode(text)` → 384-dim unit-norm embedding
    2. Orthonormal projection (8 × 384) random + QR decomposition (seed=42
       reproducible) → 8-dim
    3. Scale × √(384/8) ≈ 6.93 (compensates magnitude loss от projection)
    4. tanh squash для bounded [-1, 1]

    Result: semantically similar texts получают close 8-dim vectors,
    distant texts — distant vectors. Real semantic structure feeds resonator.
    """
    n_channels = 8

    _model = None  # Lazy class-level cache
    _projection = None
    _PROJECTION_SCALE = float(np.sqrt(384 / 8))  # ≈ 6.93

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", seed: int = 42):
        self.model_name = model_name
        self._ensure_model()
        if type(self)._projection is None:
            rng = np.random.default_rng(seed)
            random_matrix = rng.standard_normal((384, 384))
            q, _ = np.linalg.qr(random_matrix)
            type(self)._projection = q[:, :self.n_channels].T

    @classmethod
    def _ensure_model(cls):
        if cls._model is None:
            from sentence_transformers import SentenceTransformer
            cls._model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, text: Optional[str]) -> np.ndarray:
        if not text:
            return np.zeros(self.n_channels)
        full = self._model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        projected = (self._projection @ full) * self._PROJECTION_SCALE
        return np.tanh(projected)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode list efficiently. Returns (n_texts, n_channels)."""
        if not texts:
            return np.zeros((0, self.n_channels))
        full = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        projected = (full @ self._projection.T) * self._PROJECTION_SCALE
        return np.tanh(projected)


class AudioAdapter:
    """Audio prosody → 8 channels (energy, variability, tone proxies).
    Production: librosa MFCC + prosody features.
    """
    n_channels = 8

    def encode(self, audio: Optional[np.ndarray]) -> np.ndarray:
        if audio is None or len(audio) == 0:
            return np.zeros(self.n_channels)
        energy = float(np.mean(np.abs(audio)))
        var = float(np.std(audio))
        return np.tanh(np.array([
            energy,
            var,
            energy * var,
            np.sin(energy * 2 * np.pi),
            np.cos(var * 2 * np.pi),
            energy - var,
            (energy + var) / 2,
            np.tanh(energy * 2),
        ]))


class HRVAdapter:
    """HRV → 8 channels (coherence, variability, autonomic balance).
    Production: RMSSD + LF/HF ratio + frequency band powers.
    """
    n_channels = 8

    def encode(self, hrv: Optional[float]) -> np.ndarray:
        if hrv is None:
            return np.zeros(self.n_channels)
        h = float(hrv)
        return np.array([
            2 * h - 1,                          # zero-centered
            np.sin(h * np.pi),                  # cyclical
            np.cos(h * np.pi),
            h ** 2 - 0.5,                       # quadratic
            np.tanh(2 * h - 1),                 # bounded
            (h - 0.5) * 2,
            h * (1 - h) * 4,                    # peaked at 0.5
            np.exp(-(h - 0.5) ** 2 * 8),        # gaussian peak
        ])


class VideoAdapter:
    """Video gaze/scene → 8 channels.
    Production: MediaPipe gaze + CLIP scene embedding projected.
    """
    n_channels = 8

    def encode(self, video: Any) -> np.ndarray:
        if video is None:
            return np.zeros(self.n_channels)
        # Stub — replace с real CLIP/MediaPipe encoder
        return np.tanh(np.random.randn(self.n_channels) * 0.5)


class UniversalEncoder:
    """Aggregate sensor adapters → single channel array.
    Each adapter contributes own n_channels values, concatenated (NOT summed).
    Maintains channel independence для dissonance detection.

    Persistent channels с decay: input — это **wave**, не impulse. Когда
    modality data missing, last value × decay (slow forget) instead of zero.
    Текст «calm» в tick 0 продолжает воздействовать в tick 1, 2, ... со slow
    fadeout. Это позволяет:
    - Слабому persistent сигналу (HRV always present) врезаться в Hebbian
      weights накоплением через много ticks.
    - Сильному rare сигналу (single text utterance) sustained influence
      нескольких ticks vs single-tick delta.
    Combined с Hebbian decay (см. MultiChannelResonator.hebbian_update) даёт
    «канавки» dynamics — strong-rare AND weak-persistent both engrave.
    """

    def __init__(self, adapters: list[SensorAdapter],
                 persist_half_life_sec: float = PERSIST_HALF_LIFE_SEC,
                 dt: float = DT):
        """persist_half_life_sec — wave-like decay в реальных секундах,
        независимо от tick rate. Default 1.0 sec — текст «calm» в tick 0
        продолжает воздействовать ~1 sec со slow exponential fade.

        Per-tick decay computed как 0.5^(dt / half_life): при dt=0.01 и
        half_life=1.0 → 0.993 per tick.
        """
        self.adapters = adapters
        self.total_channels = sum(a.n_channels for a in adapters)
        self.persist_decay = float(0.5 ** (dt / persist_half_life_sec))
        self._last = np.zeros(self.total_channels)

    def encode(self, **modality_data) -> np.ndarray:
        """encode(text=..., audio=..., hrv=..., video=...).
        Missing modalities → previous values × decay (persistent wave).
        """
        chunks = []
        offset = 0
        for adapter in self.adapters:
            key = type(adapter).__name__.replace('Adapter', '').lower()
            data = modality_data.get(key)
            n = adapter.n_channels
            if data is not None and not (
                # Specifically: empty array / zero-length sequence treated as missing
                hasattr(data, '__len__') and len(data) == 0
            ):
                fresh = adapter.encode(data)
                chunks.append(fresh)
            else:
                # Persist last values × decay
                decayed = self._last[offset:offset + n] * self.persist_decay
                chunks.append(decayed)
            offset += n
        result = np.concatenate(chunks)
        self._last = result.copy()
        return result

    def reset(self) -> None:
        """Wipe persistent state — useful между sessions."""
        self._last = np.zeros(self.total_channels)


# ── Multi-channel resonator (core) ────────────────────────────────────────

class MultiChannelResonator:
    """32-channel input → 64 coupled oscillators network (Kuramoto-style).

    Channels NOT summed prematurely. Each contributes independently через
    W_in projection. Internal oscillators sync через mutual coupling +
    Hebbian-learned weights. Time oscillator modulates first 6 dimensions.

    Phase variance метрика делает dissonance автоматически detectable —
    если input channels conflict, oscillators не lock'аются → high variance.
    """

    def __init__(
        self,
        dim_internal: int = DIM_INTERNAL,
        n_input_channels: int = N_INPUT_CHANNELS,
        seed: Optional[int] = None,
        block_w_in: bool = False,
        freq_aligned: bool = False,
        channel_freqs_hz: Optional[np.ndarray] = None,
        freq_kernel_log_sigma: float = 0.3,
    ):
        """
        block_w_in: equal-size modality blocks (3 modalities × N/3). Used
            as sanity check для phase_variance detection.

        freq_aligned: каждый осциллятор pre-wired к channels carrying signals
            at matching frequency (Gaussian kernel в log-Hz space). Соответствует
            biological selective routing (V1↔retina hardwired, не learned).
            Requires `channel_freqs_hz` — Hz frequency carried by each channel.
            `freq_kernel_log_sigma` controls bandwidth (0.3 ≈ 30% relative).

        Default — random + Hebbian emergence. Biologically honest, но
        требует длинной exposure для usable structure.
        """
        if seed is not None:
            np.random.seed(seed)
        self.dim = dim_internal
        self.n_inputs = n_input_channels

        # Log-uniform frequency spread от delta до gamma. Каждый осциллятор
        # оседает в свою частотную «нишу»: delta osc реагирует на медленные
        # компоненты сигнала, gamma — на быстрые события. Они coexist на одном
        # substrate но не борются за общий attractor (frequency mismatch
        # выводит из coupling regime).
        log_lo = np.log(FREQ_BAND_HZ[0])
        log_hi = np.log(FREQ_BAND_HZ[1])
        self.oscillators = [
            Oscillator(freq=float(2 * np.pi * np.exp(np.random.uniform(log_lo, log_hi))))
            for _ in range(dim_internal)
        ]

        # Input projection — random + Hebbian (default), modality blocks
        # (block_w_in=True), или freq-aligned (selective routing по частоте).
        if freq_aligned:
            if channel_freqs_hz is None:
                raise ValueError("channel_freqs_hz required when freq_aligned=True")
            channel_freqs_hz = np.asarray(channel_freqs_hz, dtype=float)
            if channel_freqs_hz.shape != (n_input_channels,):
                raise ValueError(
                    f"channel_freqs_hz shape {channel_freqs_hz.shape} != "
                    f"({n_input_channels},)"
                )
            osc_freqs_hz = np.array([osc.freq / (2 * np.pi)
                                     for osc in self.oscillators])
            # Gaussian kernel в log-Hz space — selectivity по частоте.
            # All-positive (excitatory) — preserve phase relationship от input
            # к oscillator entrainment. Random signs would scramble phases во
            # время projection и убить downstream coherence detection.
            log_diff = (np.log(osc_freqs_hz)[:, None]
                        - np.log(channel_freqs_hz)[None, :])
            kernel = np.exp(-0.5 * (log_diff / freq_kernel_log_sigma) ** 2)
            # Scale 10 — coupling strength для phase-locking. Adler condition:
            # |Δω| < K_drive. С 10 → osc within ±10 rad/sec (≈ ±1.6 Hz) от
            # channel freq могут entrain. Покрывает kernel mass.
            self.W_in = kernel * 10.0
        elif block_w_in:
            # Equal-sized blocks: дeлим channels на N_BLOCKS modalities,
            # oscillators соответственно. Каждый block listens own modality.
            n_blocks = 3  # text / audio / hrv по convention
            self.W_in = np.zeros((dim_internal, n_input_channels))
            ch_per_block = n_input_channels // n_blocks
            osc_per_block = dim_internal // n_blocks
            for i in range(n_blocks):
                osc_start = i * osc_per_block
                osc_end = (i + 1) * osc_per_block if i < n_blocks - 1 else dim_internal
                ch_start = i * ch_per_block
                ch_end = (i + 1) * ch_per_block if i < n_blocks - 1 else n_input_channels
                self.W_in[osc_start:osc_end, ch_start:ch_end] = (
                    np.random.randn(osc_end - osc_start, ch_end - ch_start) * 0.3
                )
        else:
            self.W_in = np.random.randn(dim_internal, n_input_channels) * 0.05
        # Internal coupling — classical Kuramoto mean field (uniform all-to-all).
        # W_internal kept для future structured network topology, но текущая
        # implementation использует mean field для clean sync threshold behavior.
        # All-to-all c равными весами — самый понятный baseline.
        self.W_internal = np.ones((dim_internal, dim_internal)) / dim_internal
        np.fill_diagonal(self.W_internal, 0)

        # Time oscillator (multi-period)
        self.time_osc = TimeOscillator()

        # Tracking
        self.last_step_time = time.time()
        self.exploration_rate = 1.0  # G8 anti-stagnation (boost when stagnant)

    def step(self, input_channels: np.ndarray, dt: Optional[float] = None) -> None:
        """One simulation tick.

        input_channels: shape (n_input_channels,) — values typically in [-1, 1]
        dt: explicit time step или wall-clock derived
        """
        if input_channels.shape != (self.n_inputs,):
            raise ValueError(
                f"Expected shape ({self.n_inputs},), got {input_channels.shape}"
            )

        if dt is None:
            now = time.time()
            dt = min(now - self.last_step_time, 0.5)  # cap для stability
            self.last_step_time = now

        # Time oscillator advance
        self.time_osc.step(dt)
        time_vec = self.time_osc.vector()

        # External forces: W_in @ input_channels
        external = self.W_in @ input_channels  # shape (dim,)

        # Time modulation on first 6 dimensions (если есть)
        if self.dim >= 6:
            external[:6] += time_vec * TIME_MOD_STRENGTH

        # Kuramoto coupling — vectorized
        phases = np.array([osc.phase for osc in self.oscillators])
        # Phase diffs broadcast: phase_diffs[i, j] = phase[j] - phase[i]
        phase_diffs = phases[None, :] - phases[:, None]
        coupling = COUPLING_K_RAD_PER_SEC * (self.W_internal * np.sin(phase_diffs)).sum(axis=1)

        # G1 SDE stochastic noise (scaled by G8 exploration_rate)
        noise = np.random.randn(self.dim) * NOISE_BASELINE * self.exploration_rate

        # Update phases
        natural_freqs = np.array([osc.freq for osc in self.oscillators])
        d_phases = (natural_freqs + coupling + external + noise) * dt

        for i, osc in enumerate(self.oscillators):
            osc.phase = (osc.phase + d_phases[i]) % (2 * np.pi)

    def step_phase_coupled(
        self,
        channel_phases: np.ndarray,
        dt: Optional[float] = None,
    ) -> None:
        """Kuramoto-style phase coupling от channels (a.k.a. external oscillators).

        Каждый channel — virtual oscillator с известной instantaneous phase
        (channel_phases[j]). Resonator's oscillators couple к ним через
        sin(channel_phase - osc_phase) — pulls osc phase toward channel phase.
        Это canonical Kuramoto coupling, не amplitude modulation.

        В отличии от step() который uses W_in@channels (amplitude → angular
        velocity bias), здесь W_in[i,j] = strength phase coupling между
        oscillator i и virtual channel-oscillator j.

        Используется для phase-binding tests где input известен как
        instantaneous phase (synthetic scenarios или Hilbert-extracted).
        """
        if channel_phases.shape != (self.n_inputs,):
            raise ValueError(
                f"Expected shape ({self.n_inputs},), got {channel_phases.shape}"
            )

        if dt is None:
            now = time.time()
            dt = min(now - self.last_step_time, 0.5)
            self.last_step_time = now

        # Time oscillator advance + modulation
        self.time_osc.step(dt)
        time_vec = self.time_osc.vector()

        osc_phases = np.array([osc.phase for osc in self.oscillators])

        # Kuramoto phase coupling от channels: sin(ch_phase - osc_phase)
        sin_diffs = np.sin(channel_phases[None, :] - osc_phases[:, None])
        external = (self.W_in * sin_diffs).sum(axis=1)

        # Time mod на first 6 dim
        if self.dim >= 6:
            external[:6] += time_vec * TIME_MOD_STRENGTH

        # Inter-oscillator Kuramoto coupling
        phase_diffs = osc_phases[None, :] - osc_phases[:, None]
        coupling = COUPLING_K_RAD_PER_SEC * (self.W_internal * np.sin(phase_diffs)).sum(axis=1)

        noise = np.random.randn(self.dim) * NOISE_BASELINE * self.exploration_rate
        natural_freqs = np.array([osc.freq for osc in self.oscillators])
        d_phases = (natural_freqs + coupling + external + noise) * dt

        for i, osc in enumerate(self.oscillators):
            osc.phase = (osc.phase + d_phases[i]) % (2 * np.pi)

    def state(self) -> np.ndarray:
        """Current state vector — projections of all oscillators."""
        return np.array([osc.projection for osc in self.oscillators])

    def phase_variance(self) -> float:
        """Global circular variance: 0 = all in sync, 1 = max scattered.

        High variance = oscillators NOT synchronized = inter-modality dissonance.
        Detects modality-level conflict (text says calm + audio loud + HRV
        stress) поскольку modality-specialized osc groups (0-15 text, 16-31
        audio, 32-47 hrv, 48-63 video) расходятся между собой.

        Не detects within-modality semantic chaos (text rotates topics) —
        для этого см. per_modality_variance().
        """
        phases = np.array([osc.phase for osc in self.oscillators])
        complex_sum = np.exp(1j * phases).mean()
        return float(1.0 - np.abs(complex_sum))

    def subgroup_phase_variance(self, n_groups: int = 4) -> dict:
        """Phase variance внутри equal-sized index slices oscillators.

        Pure index-based partitioning (osc 0..N/k, N/k..2N/k, etc) — НИКАКОЙ
        hand-coded modality semantics. После Hebbian learning slices могут
        развить specialization (одна группа listens к channels 0-7, другая
        к 8-15) или нет — зависит от input statistics.

        Returns dict {f'g{i}': variance, ...} для inspection. Caller может
        interpret через correlate с input channel patterns.
        """
        n_per = self.dim // n_groups
        result = {}
        for i in range(n_groups):
            start = i * n_per
            end = start + n_per
            phases = np.array([osc.phase for osc in self.oscillators[start:end]])
            complex_sum = np.exp(1j * phases).mean()
            result[f'g{i}'] = float(1.0 - np.abs(complex_sum))
        return result

    # Backward-compat alias — ранее `per_modality_variance` returned text/audio/
    # hrv/video keys assuming block W_in structure. После refactor structure
    # learnable, не hardcoded — но keep alias чтобы old tests/callers продолжали
    # работать (они receive same numerical values, just different keys).
    def per_modality_variance(self, n_per_modality: Optional[int] = None) -> dict:
        groups = self.subgroup_phase_variance(n_groups=4)
        return {
            'text': groups['g0'],
            'audio': groups['g1'],
            'hrv': groups['g2'],
            'video': groups['g3'],
        }

    def phase_coherence_per_band(
        self,
        bands_hz: Optional[list[tuple[float, float]]] = None,
    ) -> dict:
        """Order parameter R = |⟨exp(iφ)⟩| среди oscillators в каждой частотной
        полосе. R=1 — perfect sync, R=0 — uniform scatter.

        Группировка по natural freq oscillators (intrinsic property), не по
        index. Возвращает dict {f"lo-hi_hz": R, ...}, ключ только для bands
        с ≥ 2 oscillators.

        Default bands — стандартные нейрофизиологические:
            delta 0.5-4 Hz, theta 4-8, alpha 8-12, beta 12-30, gamma 30-100.

        Использование: detection conflict через **disagreement between
        bands** — coherent input → bands consistent (similar R); conflict →
        bands diverge (some sync, some scatter). variance(R-values) служит
        scalar conflict score.
        """
        if bands_hz is None:
            bands_hz = [(0.5, 4), (4, 8), (8, 12), (12, 30), (30, 100)]
        osc_freqs_hz = np.array([osc.freq / (2 * np.pi) for osc in self.oscillators])
        result = {}
        for lo, hi in bands_hz:
            mask = (osc_freqs_hz >= lo) & (osc_freqs_hz < hi)
            if mask.sum() < 2:
                continue
            phases = np.array([
                osc.phase for osc, m in zip(self.oscillators, mask) if m
            ])
            r = float(np.abs(np.exp(1j * phases).mean()))
            result[f"{lo}-{hi}hz"] = r
        return result

    def hebbian_update(self, input_channels: np.ndarray,
                       dt: float = DT,
                       lr_per_sec: float = HEBBIAN_LR_PER_SEC,
                       decay_per_sec: float = HEBBIAN_DECAY_PER_SEC) -> None:
        """Strengthen W_in где input channel и oscillator projection co-vary,
        decay weakly everywhere.

        Update rule: dw[i,j] = lr·dt × state[i] × input[j]  −  decay·dt × w[i,j]

        Rates expressed per-second (biology-anchored), scaled by dt чтобы
        decoupling timescale от sampling resolution. Decay timescale =
        1/decay_per_sec = 200 sec — ~3.3 min, range биологической STDP /
        short-term plasticity.

        - Reinforcement strengthens co-activating pairs
        - Decay gradually weakens unused weights
        - Net behavior:
          * Reliable signals → gain > decay → engraved
          * Noise (random co-firing) → cancels → weak
          * Unused → decay slowly → forgotten («канавки»)
          * Weak persistent → cumulative gain → eventually engraved
          * Strong rare → big single-tick gain, decay erodes если не repeated
        """
        lr = lr_per_sec * dt
        decay = decay_per_sec * dt
        s = self.state()
        delta = lr * np.outer(s, input_channels) - decay * self.W_in
        self.W_in += delta
        self.W_in = np.clip(self.W_in, -1.0, 1.0)

    def update_exploration_rate(self, sync_error: float) -> None:
        """G8 anti-stagnation — boost exploration noise когда система застряла.

        sync_error ∈ [0, 1] — ожидается что низкий = система "слишком" calibrated
        (predictability максимальна → нет novelty). Высокий = active learning,
        снижаем noise чтобы не мешать convergence.

        Bounds: [0.5, 2.0]. Multiplicative update — exponential approach к новому
        equilibrium, не jump'ы.
        """
        if sync_error < 0.1:
            # Stuck → inject more exploration
            self.exploration_rate = min(2.0, self.exploration_rate * 1.05)
        elif sync_error > 0.5:
            # Active learning → calm down noise
            self.exploration_rate = max(0.5, self.exploration_rate * 0.99)
        # Иначе (0.1-0.5) — sweet spot, не трогаем


# ── Resonator memory ──────────────────────────────────────────────────────

@dataclass
class MemoryEntry:
    """One Action Memory tuple."""
    timestamp: float
    state_before: np.ndarray
    action: str
    state_after: np.ndarray
    time_phase: np.ndarray  # 6-dim circadian/ultradian/infradian encoding


class ResonatorMemory:
    """Action Memory с resonance recall.
    Stores (state_before, action, state_after, time_phase) tuples.
    Recall = cosine similarity over state vectors (С1 in spec).
    FIFO eviction at capacity (simple для MVP — production = D2 decay).
    """

    def __init__(self, capacity: int = MEMORY_CAPACITY):
        self.capacity = capacity
        self.entries: deque[MemoryEntry] = deque(maxlen=capacity)

    def add(
        self,
        state_before: np.ndarray,
        action: str,
        state_after: np.ndarray,
        time_phase: np.ndarray,
    ) -> None:
        self.entries.append(MemoryEntry(
            timestamp=time.time(),
            state_before=state_before.copy(),
            action=action,
            state_after=state_after.copy(),
            time_phase=time_phase.copy(),
        ))

    def recall(self, probe: np.ndarray, top_k: int = 3) -> list[MemoryEntry]:
        """Find top-k entries что resonate с probe state (C1).

        Score = cosine similarity to entry.state_before. Returns sorted
        descending. Empty list если memory empty.
        """
        return self._cosine_recall(probe, top_k, key='before')

    def recall_for_target(self, target: np.ndarray, top_k: int = 3) -> list[MemoryEntry]:
        """C3 inverse — find actions что led к state_after similar к target.

        «Как достичь target state?» — retrieve memory tuples where outcome
        (state_after) was close к target. Возвращает entries — caller смотрит
        .action и .state_before чтобы понять "что делать" и "из какого состояния".

        Score = cosine similarity to entry.state_after. Returns sorted descending.
        """
        return self._cosine_recall(target, top_k, key='after')

    def _cosine_recall(self, probe: np.ndarray, top_k: int, key: str) -> list[MemoryEntry]:
        """Common cosine-similarity recall over state_before / state_after / time_phase."""
        if not self.entries:
            return []
        probe_norm = np.linalg.norm(probe)
        if probe_norm < 1e-8:
            return []

        scores: list[tuple[float, MemoryEntry]] = []
        for entry in self.entries:
            if key == 'before':
                target = entry.state_before
            elif key == 'after':
                target = entry.state_after
            elif key == 'time_phase':
                target = entry.time_phase
            else:
                raise ValueError(f"Unknown key: {key}")
            entry_norm = np.linalg.norm(target)
            if entry_norm < 1e-8:
                continue
            sim = float(np.dot(probe, target) / (probe_norm * entry_norm))
            scores.append((sim, entry))

        scores.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scores[:top_k]]

    def recall_by_time(self, target_phase: np.ndarray, top_k: int = 3) -> list[MemoryEntry]:
        """Find entries что happened в similar time intersection.

        target_phase: 6-dim sin/cos encoding (circadian + ultradian + infradian)
        — обычно `resonator.time_osc.vector()`. Cosine similarity over это
        finds memory из past moments с похожей multi-period phase intersection.

        «Прошлая среда в это время» = (similar circadian, similar infradian,
        ultradian любая). Returns top_k нaming sorted descending.
        """
        return self._cosine_recall(target_phase, top_k, key='time_phase')

    def predict_state_at_time(self, target_phase: np.ndarray,
                              top_k: int = 10) -> Optional[np.ndarray]:
        """Average state_after of memory entries из similar time intersection.

        Это «what usually happens в this time period» — TOD-conditional
        posterior через multi-period phase. Returns None если memory пуста
        или target degenerate (zero phase).

        Use case: predict «куда состояние обычно идёт по средам утром» —
        useful для proactive scheduling, anticipated state matching.
        """
        matches = self.recall_by_time(target_phase, top_k=top_k)
        if not matches:
            return None
        return np.mean([m.state_after for m in matches], axis=0)

    def text_for_state(self, state_probe: np.ndarray, top_k: int = 1) -> Optional[str]:
        """Inverse text recall — find past action.text whose state_before
        was similar к probe.

        «Что я обычно говорил в этом состоянии?» — ограничено vocabulary
        что юзер actually used. Не generative — для production используется
        D2 / J6 generative reconstruction.

        Returns top match's action или None если empty / degenerate.
        """
        matches = self.recall(state_probe, top_k=top_k)
        if not matches:
            return None
        return matches[0].action

    def reverse_recall(self, final_state: np.ndarray, n_steps: int = 10,
                       skip_silent: bool = True) -> list:
        """Walk backwards через memory chain — recover sequence что led к
        final_state.

        Algorithm:
        1. Find entry whose state_after ≈ final_state — это и был последний
           step
        2. Move к entry.state_before, repeat — find entry whose state_after ≈
           that earlier state
        3. Continue n_steps или пока chain не разорвется (no good match)
        4. Reverse for chronological order

        skip_silent: skip 'silent' entries (где не было input) — обычно
        хочешь только meaningful actions.

        Returns: list[(action, time_phase, similarity_score)] in chronological
        order (oldest first).

        Это **closed-loop demonstration** wave architecture:
            text → wave dynamics → reverse memory recall → reconstructed text
        Работает если memory достаточно populated и states разнятся между
        events. Шум / phase drift могут scramble order.
        """
        sequence: list = []
        used_indices = set()  # avoid re-recalling same entry
        current = final_state.copy()
        for _ in range(n_steps):
            current_norm = np.linalg.norm(current)
            if current_norm < 1e-8:
                break
            best_idx = -1
            best_sim = -2.0
            best_entry = None
            for i, entry in enumerate(self.entries):
                if i in used_indices:
                    continue
                if skip_silent and entry.action == "silent":
                    continue
                target = entry.state_after
                tn = np.linalg.norm(target)
                if tn < 1e-8:
                    continue
                sim = float(np.dot(current, target) / (current_norm * tn))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = i
                    best_entry = entry
            if best_entry is None:
                break
            used_indices.add(best_idx)
            sequence.append((best_entry.action, best_entry.time_phase, best_sim))
            current = best_entry.state_before.copy()
        return list(reversed(sequence))


# ── Generator (G1 SDE + G2 rollouts + G4 spontaneous question) ────────────

class WaveGenerator:
    """Active inference generator.

    G1: Continuous SDE walk implemented through noise term в Resonator.step
        (noise scales by exploration_rate)
    G2: Predictive rollouts — simulate forward, score candidates, snapshot/restore
    G4: Spontaneous question — fired on (a) high phase variance (dissonance),
        (b) strong resonance с past pattern в memory
    """

    def __init__(
        self,
        resonator: MultiChannelResonator,
        memory: ResonatorMemory,
        dissonance_threshold: float = 0.7,
        resonance_threshold: float = 0.85,
        cooldown_seconds: float = 60.0,
    ):
        self.resonator = resonator
        self.memory = memory
        self.dissonance_threshold = dissonance_threshold
        self.resonance_threshold = resonance_threshold
        self.cooldown_seconds = cooldown_seconds
        self.last_question_time = 0.0

    def maybe_emit_question(self) -> Optional[str]:
        """G4 — emit spontaneous question if conditions met.

        Returns text question or None. Respects cooldown.
        """
        now = time.time()
        if now - self.last_question_time < self.cooldown_seconds:
            return None

        # Dissonance check — oscillators NOT synced
        variance = self.resonator.phase_variance()
        if variance > self.dissonance_threshold:
            self.last_question_time = now
            return f"Чувствую противоречие в сигналах (variance={variance:.2f}). Что-то изменилось?"

        # Resonance check — current state matches past moment
        current = self.resonator.state()
        matches = self.memory.recall(current, top_k=1)
        if matches:
            entry = matches[0]
            current_norm = np.linalg.norm(current)
            past_norm = np.linalg.norm(entry.state_before)
            if current_norm > 1e-8 and past_norm > 1e-8:
                sim = float(np.dot(current, entry.state_before) / (current_norm * past_norm))
                if sim > self.resonance_threshold and entry.action != "silent":
                    self.last_question_time = now
                    return f"Похожее состояние было раньше когда ты делал '{entry.action}' (resonance={sim:.2f}). Повторить?"

        return None

    def rollout(
        self,
        n_steps: int = 10,
        trial_input: Optional[np.ndarray] = None,
        dt: float = DT,
    ) -> np.ndarray:
        """G2 predictive rollout — simulate n_steps forward.

        Snapshot/restore чтобы не affect actual dynamics.
        Returns final state vector что would result от trial_input.
        """
        # Snapshot oscillator phases + time phases
        saved_phases = [osc.phase for osc in self.resonator.oscillators]
        saved_time = dict(self.resonator.time_osc.phases)
        saved_last_step = self.resonator.last_step_time

        if trial_input is None:
            trial_input = np.zeros(self.resonator.n_inputs)

        try:
            for _ in range(n_steps):
                self.resonator.step(trial_input, dt=dt)
            return self.resonator.state()
        finally:
            # Restore
            for osc, phase in zip(self.resonator.oscillators, saved_phases):
                osc.phase = phase
            self.resonator.time_osc.phases = saved_time
            self.resonator.last_step_time = saved_last_step


# Файл — pure module. Demos живут в run.py / visualize.py / inverse_demo.py /
# learning_demo.py / engraving_test.py. См. README.md.
