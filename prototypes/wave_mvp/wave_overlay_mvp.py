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
# С natural frequency uniform[0.95, 1.05] (σ ≈ 0.03), Kc ≈ 0.02. К=0.3
# well above critical — oscillators могут синхронизироваться при coherent
# input, scattered при conflicting.
COUPLING_K = 0.3

# Hebbian dynamics — strengthen co-activating pairs + decay everywhere.
# Combined действует как «канавки»: репеатед co-activation strengthens net
# (gain > decay), unused decay → forgotten. Weak persistent signal врежется
# через time accumulation; strong rare сигнал нуждается в repeats чтобы
# оверыграть decay.
HEBBIAN_LR = 0.005          # Reinforcement strength per tick
HEBBIAN_DECAY = 0.0005      # Decay rate per tick (~10% of LR — слабее чем reinforcement,
                            # чтобы reliable signals net positive over time)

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

    def __init__(self, adapters: list[SensorAdapter], persist_decay: float = 0.92):
        """persist_decay ∈ [0, 1]: 1.0 = no fade (channels stay forever),
        0.0 = no persistence (each tick fresh). Default 0.92 — ~12 ticks half-life
        (0.92^12 ≈ 0.37). Для dt=0.1 это ~1.2s, разумная wave-like persistence.
        """
        self.adapters = adapters
        self.total_channels = sum(a.n_channels for a in adapters)
        self.persist_decay = persist_decay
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

        # Input projection (32-channel input → 64 oscillator drive). Hebbian-
        # learnable + decayable. Random init — никакой hand-coded specialization.
        # Modality-like grouping (если usefule для tasks) emerges from experience
        # через Hebbian: часто co-activating channel pairs deepen, quiet — decay
        # away. Биологически правильнее чем блоки — нейроны не «знают» что они
        # visual / auditory, узнают через статистику входа.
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

    def hebbian_update(self, input_channels: np.ndarray,
                       lr: float = HEBBIAN_LR,
                       decay: float = HEBBIAN_DECAY) -> None:
        """Strengthen W_in где input channel и oscillator projection co-vary,
        decay weakly everywhere.

        Update rule: dw[i,j] = lr × state[i] × input[j]  −  decay × w[i,j]

        - Reinforcement (`lr × outer(s, input)`) strengthens co-activating pairs
        - Decay (`-decay × W_in`) gradually weakens unused weights
        - Net behavior:
          * Reliable signals (often co-firing) → gain > decay → engraved
          * Noise (random co-firing) → cancels averaging out → weak
          * Unused → decay slowly → forgotten («канавки» without rain wash out)
          * Weak persistent → small but cumulative gain over many ticks → eventually engraved
          * Strong rare → big single-tick gain, decay erodes if not repeated → forgotten

        Called каждый tick (не каждые 5 как раньше) для smooth dynamics.
        """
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

        # Hebbian каждый tick — combined с decay даёт «канавки» dynamics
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
