"""core.py — relation-primitive wave architecture.

Онтологический принцип (`[1]` Различие первично):
    Не объекты, а relations primary. State of system = matrix of relations
    between nodes. "Объекты" (phases) выводятся из relations.

Triadic primitive (через `[3]` главная операция distinct → Bayes → emit):
    1. distinct() — pairwise differences (A≠B): sin(φ_j - φ_i) on circle
    2. tension() — accumulated drive (A≠A internal asymmetry): weighted sum
    3. collapse() — phase advance proportional к tension (стабилизация)

Принципы:
    - `[4]` A ≠ A: каждый tick state changes (phase advances)
    - `[5]` A ≠ B: pairwise relations evolve (W matrices adapt)
    - `[8]` Время = счётчик стабилизаций (tick = collapse event)
    - `[35]` Резонатор настраивается, не хранит (W = calibration, не copy)
    - `[40]` Holography (cos correlations preserve shadow of past states)

Никаких magic strengths:
    - Только размеры (топология) — `n_units`, `n_channels`
    - Plasticity rate `1/√N` — natural separation of timescales от topology
    - Веса bounded [-1, 1] через saturation `(1 - W²)`
    - Никаких `K`, `lr`, `freq_band`, `noise`, `kernel_sigma`

Биологические time periods (24h / 90min / week) — physical reality, не
tuning constants. `TimeWaves` provides rhythmic time channels что resonator
может couple к через тот же phase coupling mechanism.
"""
from __future__ import annotations

import numpy as np


class TimeWaves:
    """Биологические time waves — circadian / ultradian / infradian.

    Periods (24h day cycle, 90min focus/rest, weekly rhythm) — physical
    constants биологии, не tuning. Деliver phases as channels к resonator,
    coupling через regular W_in mechanism. Это и есть `[8]` «время = счётчик
    стабилизаций» — tick advances time, time waves provide rhythmic drive.

    `sync_to_now=True` initializes phases from wall-clock — circadian phase
    отвечает реальному часу дня. Без этого «9 утра» имеет phase 0 и
    rhythmic priors emerge не туда.
    """

    PERIODS_SEC = {
        'circadian': 24 * 3600,
        'ultradian': 90 * 60,
        'infradian': 7 * 24 * 3600,
    }
    N_CHANNELS = len(PERIODS_SEC)

    def __init__(self, sync_to_now: bool = True):
        self.sync_to_now = sync_to_now
        if sync_to_now:
            self.t_seconds = self._wall_clock_secs_week()
        else:
            self.t_seconds = 0.0

    @staticmethod
    def _wall_clock_secs_week() -> float:
        """Current wall-clock time as week-relative offset (Monday 0:00 = 0)."""
        import datetime as _dt
        now = _dt.datetime.now()
        secs_today = now.hour * 3600 + now.minute * 60 + now.second
        return float(now.weekday() * 86400 + secs_today)

    def resync_to_wall_clock(self) -> None:
        """Re-sync `t_seconds` к real wall-clock когда sync_to_now=True.

        Без resync, TimeWaves drifts: ticks advance by `tick_seconds` per
        step (~1 sec) только во время process_text calls. Между sessions
        OR idle periods t_seconds стает stale (wall-clock advanced 10h, но
        ticks counted только что-то происходило). Roles 4+5 + state_prefix
        (A1) reading phases для time-decisions нуждаются в actual wall-clock.

        No-op если sync_to_now=False.
        """
        if self.sync_to_now:
            self.t_seconds = self._wall_clock_secs_week()

    def step(self, dt_seconds: float) -> None:
        self.t_seconds += dt_seconds

    def phases(self) -> np.ndarray:
        """Returns 3 channel phases [circadian, ultradian, infradian]."""
        return np.array([
            (2 * np.pi * self.t_seconds / period) % (2 * np.pi)
            for period in self.PERIODS_SEC.values()
        ])

    def save_state(self) -> dict:
        return {'t_seconds': float(self.t_seconds)}

    def load_state(self, state: dict) -> None:
        self.t_seconds = float(state['t_seconds'])
        # Resync immediately после load — saved t_seconds может быть stale
        # (session saved при one wall-clock, loaded при другом).
        self.resync_to_wall_clock()


class RelationalResonator:
    """Wave resonator с relations primitive.

    Состояние:
        phases — phase positions на круге (производная характеристика
                  каждого node от его relations к others)
        W_in — channel ↔ node relation matrix (adaptive)
        W_internal — node ↔ node relation matrix (adaptive)

    Никаких intrinsic velocities, frequencies, coupling constants. Phase
    advances ТОЛЬКО от drive (relations с channels + neighbors). Без
    input — frozen state ("rest"). С input — resonance.
    """

    def __init__(self, n_units: int, n_channels: int, seed: int | None = None,
                 excitatory_ratio: float = 0.8):
        """
        excitatory_ratio: fraction of oscillators E-type (Dale's law: E gives
            positive coupling everywhere, I gives negative). Default 0.8
            mirrors cortical biology (~80% pyramidal / ~20% interneurons).
            Topology choice, не tuning strength.
        """
        if seed is not None:
            np.random.seed(seed)
        self.n_units = n_units
        self.n_channels = n_channels

        # Phases — random initial spread (natural diversity от topology choice).
        self.phases = np.random.uniform(0, 2 * np.pi, n_units)

        # Intrinsic velocity per oscillator — moderate spread.
        # 0 → echo dies (system frozen); unit Gaussian → разрушает initial
        # alignment слишком быстро. 1/√(2π) ≈ 0.4 — physical convention для
        # standard normal density peak height, dimensionless. Топология-derived
        # как «inverse coupling diameter» в classical Kuramoto.
        self.intrinsic_velocity = np.random.randn(n_units) / np.sqrt(2 * np.pi)

        # Previous-tick phases — для cross-time STDP-like plasticity.
        self.prev_phases = self.phases.copy()
        self.prev_channel_phases = np.zeros(n_channels)
        self._first_step = True

        # Heterogeneous types — Dale's law: каждый neuron имеет consistent
        # sign на исходящих связях (release один transmitter type — glutamate
        # или GABA). E осциллятор → column W[:, j] all positive (j excites
        # everyone). I осциллятор → column negative (j inhibits everyone).
        # Channels — sensory thalamic relay, все excitatory (W_in all positive).
        self.is_excitatory = np.random.uniform(0, 1, n_units) < excitatory_ratio
        # +1 для E source, -1 для I source — sign multiplier per column в W_internal
        self._sign = np.where(self.is_excitatory, 1.0, -1.0)

        # W_in — channel sensory drive, все excitatory positive
        self.W_in = np.abs(np.random.randn(n_units, n_channels)) / np.sqrt(n_channels)

        # W_internal — Dale's law per source column
        self.W_internal = np.abs(np.random.randn(n_units, n_units)) / np.sqrt(n_units)
        self.W_internal = self.W_internal * self._sign[None, :]
        np.fill_diagonal(self.W_internal, 0)

        # Local connectivity — biological cortical microcircuit:
        # neurons connect к spatial neighbors, не all-to-all.
        # Ring topology: osc i на угле 2π·i/N. Gaussian distance decay
        # с characteristic length √N angular spacings — topology-derived,
        # не magic. Без этого global all-to-all coupling всех тащит к
        # mean field, размывая local structure.
        angles = np.arange(n_units) * 2 * np.pi / n_units
        diffs = np.abs(angles[None, :] - angles[:, None])
        diffs = np.minimum(diffs, 2 * np.pi - diffs)  # ring wrap
        char_length = np.sqrt(n_units) * (2 * np.pi / n_units)
        self.locality_mask = np.exp(-0.5 * (diffs / char_length) ** 2)
        np.fill_diagonal(self.locality_mask, 0)

        # Apply mask к initial W_internal — distant connections fade
        self.W_internal = self.W_internal * self.locality_mask

        # Plasticity timescale ratio: 1/√N
        self._plasticity_scale = 1.0 / np.sqrt(n_units)

    def step(self, channel_phases: np.ndarray) -> None:
        """One tick = one stabilization event.

        Triadic operations:
            1. distinct() — pairwise relations: sin(phase diff)
            2. tension() — drive accumulation: weighted sum of distincts
            3. collapse() — phase advance + Hebbian update
        """
        if channel_phases.shape != (self.n_channels,):
            raise ValueError(
                f"Expected ({self.n_channels},), got {channel_phases.shape}"
            )

        # 1. distinct — pairwise differences A≠B
        #    sin(φ_j - φ_i) ∈ [-1, 1]: 0 aligned, ±1 quadrature
        ch_distinct = np.sin(channel_phases[None, :] - self.phases[:, None])
        int_distinct = np.sin(self.phases[None, :] - self.phases[:, None])

        # 2. tension — weighted accumulation
        #    No K coupling constant — W matrices хранят effective coupling
        ext_drive = (self.W_in * ch_distinct).sum(axis=1)
        int_drive = (self.W_internal * int_distinct).sum(axis=1)
        drive = self.intrinsic_velocity + ext_drive + int_drive

        # 3. collapse — phase advances by drive (стабилизация)
        #    No DT — single tick = single stabilization event
        self.phases = (self.phases + drive) % (2 * np.pi)

        # STDP-like asymmetric plasticity (cross-time correlation).
        # Pre = j's previous tick state, post = i's current state.
        # W_ij strengthens когда j's prev ≈ i's current → j caused i's pattern.
        # Естественно asymmetric — W_ij ≠ W_ji.
        # Plus Dale's law constraint: signs preserved per row (E gives +, I gives -).
        if self._first_step:
            self._first_step = False
        else:
            # W_in — channel drives all positive (sensory excitatory).
            ch_corr = np.cos(self.prev_channel_phases[None, :] - self.phases[:, None])
            target_w_in = np.abs(ch_corr)
            self.W_in += (target_w_in - self.W_in) * self._plasticity_scale

            # W_internal — Dale's law per source column + locality mask.
            # Distant connections не учатся (mask zero), preserving cortical
            # microcircuit structure через все Hebbian updates.
            int_corr = np.cos(self.prev_phases[None, :] - self.phases[:, None])
            target_w_int = np.abs(int_corr) * self._sign[None, :]
            dW_int = (target_w_int - self.W_internal) * self._plasticity_scale * self.locality_mask
            np.fill_diagonal(dW_int, 0)
            self.W_internal += dW_int

            # Homeostatic synaptic scaling — каждая incoming row normalized
            # к unit norm. Без этого Hebbian saturates row norms к √fan_in,
            # drive magnitude grows → phase instability. С нормализацией
            # каждый osc receives comparable total drive (target = 1 unit
            # convention). Биологически — synaptic scaling preserves firing
            # rate homeostasis.
            self._normalize_rows()

        # Track для следующего tick'a STDP
        self.prev_channel_phases = channel_phases.copy()
        self.prev_phases = self.phases.copy()

    def _normalize_rows(self) -> None:
        """Homeostatic scaling — row L2 norm → 1 (preserving signs)."""
        w_in_norms = np.linalg.norm(self.W_in, axis=1, keepdims=True)
        self.W_in = np.where(w_in_norms > 1e-6, self.W_in / w_in_norms, self.W_in)

        w_int_norms = np.linalg.norm(self.W_internal, axis=1, keepdims=True)
        self.W_internal = np.where(w_int_norms > 1e-6,
                                    self.W_internal / w_int_norms, self.W_internal)

    # ── Behavioral observables (не AUC, а ontological criteria) ──────────

    def distinctness(self) -> float:
        """A≠B test: mean pairwise sin² magnitude среди nodes.

        0 = все nodes identical (collapsed к one state).
        ~0.5 = uniform random scatter.
        Высокая = patterns of relations.
        """
        diff = self.phases[None, :] - self.phases[:, None]
        sin_diff = np.sin(diff)
        # Off-diagonal mean of sin²
        n = self.n_units
        mask = ~np.eye(n, dtype=bool)
        return float((sin_diff[mask] ** 2).mean())

    def coherence(self) -> float:
        """Global Kuramoto order parameter R = |⟨e^iφ⟩|.

        Хорошо для observing collapse (стало одно): R → 1 means all phases
        converged. R = 0 means uniform scatter.
        """
        return float(np.abs(np.exp(1j * self.phases).mean()))

    def relation_strength(self) -> dict:
        """Holography signal: ||W|| показывает накопленную связность."""
        return {
            'W_in_norm': float(np.linalg.norm(self.W_in)),
            'W_internal_norm': float(np.linalg.norm(self.W_internal)),
            'W_in_max': float(np.abs(self.W_in).max()),
            'W_internal_max': float(np.abs(self.W_internal).max()),
        }

    def attractor_signature(self) -> np.ndarray:
        """Current attractor pattern — sorted phases (rotation-invariant).

        Используется для testing «cone control»: different inputs should
        produce different signatures (different attractors).
        """
        return np.sort(self.phases)

    # ── Persistence ──────────────────────────────────────────────────────

    def save_state(self) -> dict:
        """Snapshot всех arrays + flags для round-trip persistence."""
        return {
            'phases': self.phases.copy(),
            'prev_phases': self.prev_phases.copy(),
            'prev_channel_phases': self.prev_channel_phases.copy(),
            'W_in': self.W_in.copy(),
            'W_internal': self.W_internal.copy(),
            'intrinsic_velocity': self.intrinsic_velocity.copy(),
            'is_excitatory': self.is_excitatory.copy(),
            'sign': self._sign.copy(),
            'locality_mask': self.locality_mask.copy(),
            'first_step': bool(self._first_step),
        }

    def load_state(self, state: dict) -> None:
        """Restore от save_state output. State arrays applied in-place."""
        self.phases = np.asarray(state['phases']).copy()
        self.prev_phases = np.asarray(state['prev_phases']).copy()
        self.prev_channel_phases = np.asarray(state['prev_channel_phases']).copy()
        self.W_in = np.asarray(state['W_in']).copy()
        self.W_internal = np.asarray(state['W_internal']).copy()
        self.intrinsic_velocity = np.asarray(state['intrinsic_velocity']).copy()
        self.is_excitatory = np.asarray(state['is_excitatory']).copy()
        self._sign = np.asarray(state['sign']).copy()
        self.locality_mask = np.asarray(state['locality_mask']).copy()
        self._first_step = bool(state['first_step'])
