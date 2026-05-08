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
        if sync_to_now:
            import datetime as _dt
            now = _dt.datetime.now()
            secs_today = now.hour * 3600 + now.minute * 60 + now.second
            secs_week = now.weekday() * 86400 + secs_today
            self.t_seconds = float(secs_week)
        else:
            self.t_seconds = 0.0

    def step(self, dt_seconds: float) -> None:
        self.t_seconds += dt_seconds

    def phases(self) -> np.ndarray:
        """Returns 3 channel phases [circadian, ultradian, infradian]."""
        return np.array([
            (2 * np.pi * self.t_seconds / period) % (2 * np.pi)
            for period in self.PERIODS_SEC.values()
        ])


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

    def __init__(self, n_units: int, n_channels: int, seed: int | None = None):
        if seed is not None:
            np.random.seed(seed)
        self.n_units = n_units
        self.n_channels = n_channels

        # Phases — random initial spread (natural diversity от topology choice).
        self.phases = np.random.uniform(0, 2 * np.pi, n_units)

        # Previous-tick phases — для cross-time STDP-like plasticity.
        # Asymmetric Hebbian: «j leads i» когда j's prev_phase ≈ i's current_phase.
        # Initial = current (no spurious correlation на первом tick).
        self.prev_phases = self.phases.copy()
        self.prev_channel_phases = np.zeros(n_channels)
        self._first_step = True

        # Relation matrices — Xavier 1/√fan-in, topology-derived initial spread.
        self.W_in = np.random.randn(n_units, n_channels) / np.sqrt(n_channels)
        self.W_internal = np.random.randn(n_units, n_units) / np.sqrt(n_units)
        np.fill_diagonal(self.W_internal, 0)

        # Plasticity timescale ratio: 1/√N — separation of timescales
        # от topology size. Не magic rate, но architectural ratio.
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
        drive = ext_drive + int_drive

        # 3. collapse — phase advances by drive (стабилизация)
        #    No DT — single tick = single stabilization event
        self.phases = (self.phases + drive) % (2 * np.pi)

        # STDP-like asymmetric plasticity (cross-time correlation).
        # Pre = j's previous tick state, post = i's current state.
        # W_ij strengthens когда j's prev ≈ i's current → j caused i's pattern
        # (j leads causally). Естественно asymmetric — W_ij ≠ W_ji.
        # Это разрешает symmetric bifurcation в Hebbian — без асимметрии система
        # стопорится в anti-phase pairs канселя global collapse (`[4]` A≠A).
        if self._first_step:
            # No previous tick yet — skip plasticity update (avoid spurious init bias)
            self._first_step = False
        else:
            ch_corr = np.cos(self.prev_channel_phases[None, :] - self.phases[:, None])
            self.W_in += (ch_corr - self.W_in) * self._plasticity_scale

            int_corr = np.cos(self.prev_phases[None, :] - self.phases[:, None])
            dW_int = (int_corr - self.W_internal) * self._plasticity_scale
            np.fill_diagonal(dW_int, 0)
            self.W_internal += dW_int

        # Track для следующего tick'a STDP
        self.prev_channel_phases = channel_phases.copy()
        self.prev_phases = self.phases.copy()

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
