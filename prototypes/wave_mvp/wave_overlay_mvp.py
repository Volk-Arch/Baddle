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

DIM_INTERNAL = 64           # Internal oscillator network size
N_INPUT_CHANNELS = 32       # Independent input channels (no premature aggregation)
DT = 0.05                   # Default time step (seconds)
NOISE_BASELINE = 0.01       # Stochastic exploration (G1 SDE noise term)

# Kuramoto coupling strength. Critical value Kc = 2/π × σ_frequencies.
# С natural frequency uniform[0.5, 2.0] (σ ≈ 0.43), Kc ≈ 0.27. К=0.3 чуть
# above critical — oscillators могут синхронизироваться при coherent
# input, scattered при conflicting. K=0.1 (initial value) был ниже Kc —
# sync impossible regardless of input. Tune up если хочется sharper
# difference между coherent vs noise.
COUPLING_K = 0.3
HEBBIAN_LR = 0.005          # Learning rate для weight updates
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
    """Text → 8 channels (semantic axes proxy).
    Production: replace stub с sentence-transformer projection.
    """
    n_channels = 8

    def encode(self, text: Optional[str]) -> np.ndarray:
        if not text:
            return np.zeros(self.n_channels)
        h = (hash(text) % 1024) / 1024.0
        t = np.linspace(0, 4 * np.pi, self.n_channels)
        return np.tanh(np.sin(t * (h * 5 + 0.5)))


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
    """

    def __init__(self, adapters: list[SensorAdapter]):
        self.adapters = adapters
        self.total_channels = sum(a.n_channels for a in adapters)
        # Map adapter class name → adapter for keyword lookup
        self._by_key = {
            type(a).__name__.replace('Adapter', '').lower(): a
            for a in adapters
        }

    def encode(self, **modality_data) -> np.ndarray:
        """encode(text=..., audio=..., hrv=..., video=...).
        Missing modalities → zero channels.
        """
        chunks = []
        for adapter in self.adapters:
            key = type(adapter).__name__.replace('Adapter', '').lower()
            data = modality_data.get(key)
            chunks.append(adapter.encode(data))
        return np.concatenate(chunks)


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
    ):
        if seed is not None:
            np.random.seed(seed)
        self.dim = dim_internal
        self.n_inputs = n_input_channels

        # Internal oscillators с natural frequencies в narrow band вокруг 1.0.
        # Wide band (0.5-2.0 σ≈0.43) делает sync impossible с разумным K —
        # oscillators desync from frequency spread alone. Narrow band (0.95-1.05
        # σ≈0.03) даёт Kc ≈ 0.02, K=0.3 well above. Sync emerges от coherent
        # input, scatter — от conflicting. Если хочется sharper diversity для
        # representation richness — расширь band обратно с adjusted K.
        self.oscillators = [
            Oscillator(freq=float(np.random.uniform(0.95, 1.05)))
            for _ in range(dim_internal)
        ]

        # Input projection (32-channel input → 64 oscillator drive). Hebbian-learnable.
        #
        # Block-structured init: oscillators 0..15 listen mainly к channels 0-7
        # (text), 16..31 к 8-15 (audio), 32..47 к 16-23 (hrv), 48..63 к 24-31
        # (video). Cross-modality weights × 0.1 weaker. Это создаёт modality-
        # specialized oscillator groups (как visual cortex / auditory cortex
        # в биологии). При conflicting modalities — text-osc'ы syncate с text
        # signal, audio-osc'ы с audio, и они расходятся между группами →
        # high phase variance. При coherent — все oscillators получают
        # similar effective drive → sync.
        #
        # Без block structure (fully random W_in) modalities эффективно
        # averaged через каждого oscillator — conflict detection теряется.
        n_per_modality = dim_internal // 4
        self.W_in = np.random.randn(dim_internal, n_input_channels) * 0.005  # weak baseline
        for mod_idx in range(4):  # 4 modalities × 8 channels = 32
            osc_start = mod_idx * n_per_modality
            osc_end = osc_start + n_per_modality
            ch_start = mod_idx * 8
            ch_end = ch_start + 8
            # Strong within-modality coupling
            self.W_in[osc_start:osc_end, ch_start:ch_end] = (
                np.random.randn(n_per_modality, 8) * 0.1
            )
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
            external[:6] += time_vec * 0.3

        # Kuramoto coupling — vectorized
        phases = np.array([osc.phase for osc in self.oscillators])
        # Phase diffs broadcast: phase_diffs[i, j] = phase[j] - phase[i]
        phase_diffs = phases[None, :] - phases[:, None]
        coupling = COUPLING_K * (self.W_internal * np.sin(phase_diffs)).sum(axis=1)

        # G1 SDE stochastic noise (scaled by G8 exploration_rate)
        noise = np.random.randn(self.dim) * NOISE_BASELINE * self.exploration_rate

        # Update phases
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

    def per_modality_variance(self, n_per_modality: Optional[int] = None) -> dict:
        """Phase variance внутри каждой modality-specialized oscillator group.

        Default 4 groups × 16 oscillators (modality block from W_in init).
        High variance в одной group = within-modality disorder (e.g.
        rotating semantic topics в text). Useful complement to global
        phase_variance для distinguishing inter- vs intra-modality dissonance.

        Returns: {'text': v0, 'audio': v1, 'hrv': v2, 'video': v3}
        """
        if n_per_modality is None:
            n_per_modality = self.dim // 4
        modality_names = ['text', 'audio', 'hrv', 'video']
        result = {}
        for mod_idx, name in enumerate(modality_names):
            start = mod_idx * n_per_modality
            end = start + n_per_modality
            phases = np.array([osc.phase for osc in self.oscillators[start:end]])
            complex_sum = np.exp(1j * phases).mean()
            result[name] = float(1.0 - np.abs(complex_sum))
        return result

    def hebbian_update(self, input_channels: np.ndarray, lr: float = HEBBIAN_LR) -> None:
        """Strengthen W_in где input channel и oscillator projection co-vary.

        Outer product rule: dw[i,j] = lr × state[i] × input[j]

        Часто co-activating pairs deepen connections (Hebbian-канавка).
        Selective attention emerges — noisy channels lose weight, reliable
        ones gain.
        """
        s = self.state()
        delta = lr * np.outer(s, input_channels)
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
        """Common cosine-similarity recall over either state_before или state_after."""
        if not self.entries:
            return []
        probe_norm = np.linalg.norm(probe)
        if probe_norm < 1e-8:
            return []

        scores: list[tuple[float, MemoryEntry]] = []
        for entry in self.entries:
            target_state = entry.state_before if key == 'before' else entry.state_after
            entry_norm = np.linalg.norm(target_state)
            if entry_norm < 1e-8:
                continue
            sim = float(np.dot(probe, target_state) / (probe_norm * entry_norm))
            scores.append((sim, entry))

        scores.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scores[:top_k]]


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


# ── Demo: simulated session ───────────────────────────────────────────────

def demo_simulated_session(n_ticks: int = 20, verbose: bool = True) -> dict:
    """Run small simulation showing все pieces работают вместе.

    Returns summary dict с stats.
    """
    encoder = UniversalEncoder([
        TextAdapter(),
        AudioAdapter(),
        HRVAdapter(),
        VideoAdapter(),
    ])
    resonator = MultiChannelResonator(n_input_channels=encoder.total_channels)
    memory = ResonatorMemory()
    generator = WaveGenerator(resonator, memory, cooldown_seconds=0.1)

    questions_emitted = []

    for tick in range(n_ticks):
        text = f"message_{tick}" if tick % 3 == 0 else None
        audio = np.random.randn(50) * (0.5 + 0.3 * np.sin(tick * 0.5))
        hrv = 0.5 + 0.3 * np.sin(tick * 0.2)

        channels = encoder.encode(text=text, audio=audio, hrv=hrv)

        s_before = resonator.state().copy()
        resonator.step(channels, dt=0.1)
        s_after = resonator.state()

        action = text if text else "silent"
        memory.add(s_before, action, s_after, resonator.time_osc.vector())

        if tick % 5 == 0:
            resonator.hebbian_update(channels)

        question = generator.maybe_emit_question()
        if question:
            questions_emitted.append((tick, question))

        if verbose and tick % 5 == 0:
            print(f"Tick {tick}: phase_var={resonator.phase_variance():.3f}, "
                  f"memory={len(memory.entries)}, "
                  f"state_norm={np.linalg.norm(s_after):.2f}")

    summary = {
        'n_ticks': n_ticks,
        'memory_entries': len(memory.entries),
        'questions_emitted': len(questions_emitted),
        'final_phase_variance': resonator.phase_variance(),
        'final_state_norm': float(np.linalg.norm(resonator.state())),
    }

    if verbose:
        print("\n=== Summary ===")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        if questions_emitted:
            print("\n=== Spontaneous questions ===")
            for tick, q in questions_emitted:
                print(f"  [tick {tick}] {q}")

    return summary


if __name__ == "__main__":
    # Windows console default cp1251 — Russian text rendered как ?????.
    # Force UTF-8 stdout если supported (Python 3.7+).
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    demo_simulated_session(n_ticks=30, verbose=True)
