"""Cortical resonator — the N=64 phase field the modalities bind in.

Sits orthogonal to the N=3 body[] phases: the cortex takes the modalities as phase
channels — phonemic (the one cochlea: ear, inner mouth, own motor) ⊕ body broadcast ⊕
belief (the held portrait) ⊕ motor acts ⊕ vestibular ⊕ 3 time channels — and its
cross-time STDP learns what follows what across them. body[3] handles physical rhythms.

Ontology:
    distinct(A≠B): pairwise sin(phase_j - phase_i) on circle
    tension:       weighted sum of distincts (extdrive + intdrive + intrinsic)
    collapse:      phase advance proportional to tension
    plasticity:    cross-time STDP — W_ij tracks how j's prev maps к i's now

No magic strengths — только topology (n_units, n_channels) +
1/√fan-in scaling + Dale's law E/I sign columns; all-to-all internal coupling.
"""

from __future__ import annotations

import numpy as np


def cortical_input_width() -> int:
    """The cortical INPUT width = phonemic(form) ⊕ body ⊕ belief(meaning) ⊕ motor ⊕ vestibular.
    Text and sound share the one cochlear phonemic slot («как звучит»); meaning enters as the
    belief slot — the portrait the common core holds (adapters/phase_belief: a fixed subset of
    belief's own oscillators, whose phases carry distance). Vision has NO raw slot (09-09): the eye
    hands up only what SETTLED — a node of the common core, through the belief slot — and its acts
    through the motor slot. Single source of truth for `Substrate.fresh` and the bundle guard in
    `from_dict`; the runtime lays its slots out in the same order. Lazy adapter imports avoid an
    import cycle."""
    from adapters.phase_cochlear import PHONEMIC_DIM
    from adapters.phase_belief import BELIEF_DIM
    from adapters.phase_motor import MOTOR_DIM
    from adapters.vestibular import VESTIBULAR_DIM
    # ⊗ 09-09: зрительные слоты сырых мод (24 ⊕ 3) сняты — зрение входит в кору ТОЛЬКО осевшим,
    #   слотом ВЕРЫ (узел вещи, узел места), и актом — моторным слотом.
    return PHONEMIC_DIM + 3 + BELIEF_DIM + MOTOR_DIM + VESTIBULAR_DIM


class CorticalResonator:
    """N-unit phase resonator с Dale's law + all-to-all coupling + STDP plasticity.

    State:
      phases — (n_units,) angles ∈ [0, 2π)
      W_in — (n_units, n_channels) channel→unit relations (all positive)
      W_internal — (n_units, n_units) unit→unit relations (Dale columns)
      prev_phases / prev_channel_phases — для cross-time STDP

    Channel layout (the runtime allocates the slots in this order):
      [0 .. n_input_channels)         phonemic ⊕ body ⊕ belief ⊕ motor ⊕ vestibular
      [n_input_channels .. n_channels) time channels (circadian/ultradian/infradian)

    `n_input_channels` = `cortical_input_width()` — the one source of the layout.
    """

    def __init__(
        self,
        n_input_channels: int,
        n_units: int = 64,
        n_time_channels: int = 3,
        excitatory_ratio: float | None = None,
        seed: int = 42,
        baseline_activation: tuple[float, float] = (0.85, 1.0),
    ):
        """Кора: N осцилляторов, вычитательная парадигма (Koenig-Robert 2024) — базовый шум, нисходящие каналы
        тормозят несовпадающие юниты, образ есть когерентный узор неподавленного. Дейл 20E/80I: тормозные
        интернейроны доминируют."""
        if excitatory_ratio is None:
            excitatory_ratio = 0.2

        rng = np.random.default_rng(seed)
        self.n_units = n_units
        self.n_input_channels = n_input_channels
        self.n_time_channels = n_time_channels

        # Phases — random initial spread
        self.phases = rng.uniform(0, 2 * np.pi, n_units)

        # Intrinsic velocity per oscillator — moderate spread
        # 1/√(2π) ≈ 0.4 — physical convention для standard normal density peak height.
        self.intrinsic_velocity = rng.standard_normal(n_units) / np.sqrt(2 * np.pi)

        # Baseline activation — high noise default (subtractive paradigm:
        # baseline noise gets sculpted by inhibition).
        self.baseline_activation = rng.uniform(
            baseline_activation[0], baseline_activation[1], n_units,
        )
        # Current activation (gated by inhibition each tick в subtractive mode)
        self.activation = self.baseline_activation.copy()

        # Cross-time STDP tracking
        self.prev_phases = self.phases.copy()
        self.prev_channel_phases = np.zeros(self.n_channels)
        self.prev_channel_gain = np.ones(self.n_channels)   # r that fired at prev_channel_phases (STDP gate)
        self._first_step = True

        # Realized per-unit angular velocity last tick (rad/tick = the actual
        # phase advance incl. coupling, not just intrinsic). Read by the
        # resonance analyzer for the cortical «thinking» frequency band.
        self.last_velocity = np.zeros(n_units)

        # Dale's law — per-column consistent sign (E or I)
        self.is_excitatory = rng.uniform(0, 1, n_units) < excitatory_ratio
        self._sign = np.where(self.is_excitatory, 1.0, -1.0)

        # W_in — channel sensory drive
        self.W_in = (np.abs(rng.standard_normal((n_units, self.n_channels)))
                      / np.sqrt(self.n_channels))

        # W_internal — Dale per source column; all-to-all (no locality mask): cross-time STDP
        # must be able to link DISTANT units — causality links exactly the distant («дождь →
        # мокро» sit in different parts of the field); the homeostatic row-norm bounds runaway
        # (Igor 2026-06-17 — causal in the WAVE needs distant links). Zero diagonal: no self-coupling.
        self.W_internal = (np.abs(rng.standard_normal((n_units, n_units)))
                            / np.sqrt(n_units))
        self.W_internal = self.W_internal * self._sign[None, :]
        np.fill_diagonal(self.W_internal, 0)

        # Plasticity timescale ratio — 1/√N
        self._plasticity_scale = 1.0 / np.sqrt(n_units)
        # ⊙ ПАМЯТЬ ЛАГА (09-15, роадмап 40): та же EMA, что у `W_in`, но от e^{i(канал − юнит)} — синапс помнит, с каким
        #   сдвигом фазы канал стоял к юниту (STDP с задержкой). |Z| — постоянство лага, angle Z — сам лаг. Читается
        #   достройкой слота (`complete`); драйв идёт по величине (`W_in`), лаг в драйве — следующая форма.
        self.Z = np.zeros((n_units, self.n_channels), dtype=complex)
        self.clamped = False                     # 4-й критерий фальсификации: зажатая кора не учится
        self._conf_hist: dict = {}               # слот → история уверенности достройки (бар — из своего распределения)

    @property
    def n_channels(self) -> int:
        return self.n_input_channels + self.n_time_channels

    def step(self, channel_phases: np.ndarray,
             channel_gain: "np.ndarray | None" = None) -> None:
        """One tick — one stabilization event.

        Triadic: distinct (pairwise sin diff) → tension (weighted sum) →
        collapse (phase advance + Hebbian update).

        `channel_gain` — per-channel drive strength (the Gabor/chroma ENVELOPE: how
        strongly this channel actually fired this tick — the r of the θ⊕r input, where
        θ = channel_phases). None → all-ones: a pure phase channel (body / time / text
        is always «on», amplitude carries no meaning there). A channel that barely fired
        (gain≈0) neither drives the wave nor inhibits — biology's contrast response (weak
        stimulus → weak drive). NO threshold: the envelope IS the gate, so a near-dead
        channel silences its own noise-phase instead of pushing the field at full weight
        (the |c| that `encode()` drops before the cortex ever sees it).

        Raises ValueError if channel_phases / channel_gain shape mismatch.
        """
        if channel_phases.shape != (self.n_channels,):
            raise ValueError(
                f"Expected ({self.n_channels},), got {channel_phases.shape}"
            )
        if channel_gain is None:
            gain = np.ones(self.n_channels)
        else:
            gain = np.asarray(channel_gain, dtype=float)
            if gain.shape != (self.n_channels,):
                raise ValueError(
                    f"channel_gain expected ({self.n_channels},), got {gain.shape}"
                )

        # 1. distinct — pairwise differences A≠B на круге
        ch_distinct = np.sin(channel_phases[None, :] - self.phases[:, None])
        int_distinct = np.sin(self.phases[None, :] - self.phases[:, None])

        # 2. tension — weighted accumulation, no K constant — W matrices хранят effective coupling
        # each channel drives ∝ how strongly it fired (gain = envelope r); a channel that
        # didn't fire (gain≈0) adds ~0 drive instead of its noise-phase at full weight.
        ext_drive = (self.W_in * ch_distinct * gain[None, :]).sum(axis=1)
        int_drive = (self.W_internal * int_distinct).sum(axis=1)
        drive = self.intrinsic_velocity + ext_drive + int_drive

        # 2b. Subtractive paradigm (Koenig-Robert et al 2024):
        # Top-down channels INHIBIT non-matching units via misalignment.
        # activation = baseline_noise − inhibition (clipped к [0, 1]).
        # Phase advance gated by activation — silent units freeze.
        # «Image» = coherent activation pattern of unsuppressed units.
        #
        # Silent (zero) channels contribute zero inhibition — no top-down
        # signal означает no suppression. Biological: cortex idle when
        # higher centers quiet.
        channel_active = (np.abs(channel_phases) > 1e-9).astype(float)
        n_active = float(channel_active.sum())
        ch_diff = channel_phases[None, :] - self.phases[:, None]
        misalignment = (1.0 - np.cos(ch_diff)) / 2.0  # [0, 1] per pair
        inhibition_per_ch = np.abs(self.W_in) * misalignment
        # gain-weighted: a weakly-firing channel inhibits weakly (same r as the drive)
        inhibition_summed = (inhibition_per_ch * (channel_active * gain)[None, :]).sum(axis=1)
        # Normalize by active channel count — иначе много active channels
        # crush all units. Average means: per-channel scale invariant
        # of how many channels firing.
        if n_active > 0:
            inhibition = inhibition_summed / n_active
        else:
            inhibition = inhibition_summed
        self.activation = np.clip(
            self.baseline_activation - inhibition, 0.0, 1.0,
        )
        drive = drive * self.activation

        # 3. collapse — phase advances by drive (стабилизация). No dt — single tick = single event.
        self.last_velocity = drive
        self.phases = (self.phases + drive) % (2 * np.pi)

        # STDP-like asymmetric plasticity (cross-time).
        # Pre = j's previous tick state, post = i's current state.
        # W_ij strengthens когда j's prev ≈ i's current → j caused i's pattern.
        if self._first_step:
            self._first_step = False
        else:
            # W_in — channel drives all positive (sensory excitatory). Gated by prev_channel_gain: a
            # channel that didn't fire last tick (gain≈0) makes NO Hebbian change (its W_in is frozen),
            # so a near-dead sensory channel can't imprint its noise-phase and steal row-norm budget from
            # the live ones (probe: ungated, 7 dead channels held their FULL proportional 22.6% — not the
            # ~2.5% first guessed). Biology: no presynaptic firing → no plasticity.
            ch_diff_prev = self.prev_channel_phases[None, :] - self.phases[:, None]
            ch_corr = np.cos(ch_diff_prev)
            target_w_in = np.abs(ch_corr)
            self.W_in += (target_w_in - self.W_in) * self._plasticity_scale * self.prev_channel_gain[None, :]
            if not self.clamped:
                self.Z += (np.exp(1j * ch_diff_prev) - self.Z) * self._plasticity_scale * self.prev_channel_gain[None, :]

            # W_internal — Dale's law per source column, zero diagonal
            int_corr = np.cos(self.prev_phases[None, :]
                               - self.phases[:, None])
            target_w_int = np.abs(int_corr) * self._sign[None, :]
            dW_int = (target_w_int - self.W_internal) * self._plasticity_scale
            np.fill_diagonal(dW_int, 0)
            self.W_internal += dW_int

            # Homeostatic synaptic scaling — row L2 norm к 1
            # Without this, Hebbian saturates row norms к √fan_in, drive
            # magnitude grows → phase instability. Biological synaptic scaling.
            self._normalize_rows()

        # Track для next tick's STDP
        self.prev_channel_phases = channel_phases.copy()
        self.prev_channel_gain = gain.copy()
        self.prev_phases = self.phases.copy()

    def complete(self, start: int, end: int) -> "tuple[np.ndarray, np.ndarray]":
        """ДОСТРОЙКА СЛОТА [start, end) ПО ЮНИТАМ: каждый юнит голосует за фазу канала, с которой он привык стоять
        (лаг из Z), весом постоянства; → (фазы (end−start,), уверенность (end−start,) ∈ [0, 1]). Пустая память → нули."""
        z = self.Z[:, start:end] * np.exp(1j * self.phases)[:, None]
        vote = z.sum(axis=0)
        mass = np.abs(self.Z[:, start:end]).sum(axis=0)
        conf = np.where(mass > 1e-9, np.abs(vote) / np.maximum(mass, 1e-9), 0.0)
        return np.angle(vote) % (2 * np.pi), conf

    def completion_bar(self, slot: str, conf: float) -> bool:
        """Уверенность достройки против своей же истории (порог из распределения субстрата, а не константа):
        достройка засчитывается, когда она выступает над обычной для этого слота. Копит историю сама."""
        from core.phase_memory import adaptive_resonance_threshold
        h = self._conf_hist.setdefault(slot, [])
        h.append(float(conf))
        if len(h) > 600:
            del h[:len(h) - 600]
        bar = adaptive_resonance_threshold(np.asarray(h, dtype=float), sigma_k=2.0, robust=True)
        return bool(len(h) >= 30 and conf > bar)

    def _normalize_rows(self) -> None:
        """Homeostatic — row L2 norm → 1 (signs preserved)."""
        w_in_norms = np.linalg.norm(self.W_in, axis=1, keepdims=True)
        self.W_in = np.where(w_in_norms > 1e-6,
                              self.W_in / w_in_norms, self.W_in)
        w_int_norms = np.linalg.norm(self.W_internal, axis=1, keepdims=True)
        self.W_internal = np.where(w_int_norms > 1e-6,
                                    self.W_internal / w_int_norms,
                                    self.W_internal)

    # ── Observables ──────────────────────────────────────────────────────

    def coherence(self) -> float:
        """Global Kuramoto order parameter R = |⟨e^iφ⟩| ∈ [0, 1].

        1 = all phases converged ("collapse achieved").
        0 = uniform scatter.
        """
        return float(np.abs(np.exp(1j * self.phases).mean()))

    def active_unit_count(self, threshold: float = 0.3) -> int:
        """Number of units с activation > threshold (subtractive paradigm).

        Sparse output expected: только units that survive top-down inhibition.
        """
        return int(np.sum(self.activation > threshold))

    def active_coherence(self, threshold: float = 0.3) -> float:
        """Kuramoto order parameter computed only on active units.

        Subtractive paradigm: «image» is the coherent pattern of unsuppressed
        units. Activity-gated coherence ignores frozen (suppressed) phases.
        Returns 0 if no units active.
        """
        mask = self.activation > threshold
        if not mask.any():
            return 0.0
        return float(np.abs(np.exp(1j * self.phases[mask]).mean()))


    # ── Persistence ──────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """The learned structure only — the operating state re-settles on load (see `from_dict`)."""
        return {
            "n_units": int(self.n_units),
            "n_input_channels": int(self.n_input_channels),
            "n_time_channels": int(self.n_time_channels),
            "W_in": self.W_in.tolist(),
            "Z_re": self.Z.real.tolist(), "Z_im": self.Z.imag.tolist(),
            "W_internal": self.W_internal.tolist(),
            "intrinsic_velocity": self.intrinsic_velocity.tolist(),
            "is_excitatory": self.is_excitatory.tolist(),
            "baseline_activation": self.baseline_activation.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CorticalResonator":
        """Restore the learned structure (W_in, W_internal, intrinsic velocities, Dale signs,
        baseline activation); the operating state (phases, activation, STDP traces) re-settles
        from random — the state vector is not persisted either. A bundle whose input width
        differs from the live slot layout refuses aloud: nothing is re-seeded in silence."""
        n_input = int(d["n_input_channels"])
        if n_input != cortical_input_width():
            raise ValueError(
                f"cortical bundle width mismatch: file={n_input}, live={cortical_input_width()}"
            )
        inst = cls.__new__(cls)
        inst.n_units = int(d["n_units"])
        inst.n_input_channels = n_input
        inst.n_time_channels = int(d["n_time_channels"])
        inst.W_in = np.asarray(d["W_in"], dtype=float)
        inst.Z = np.asarray(d["Z_re"], dtype=float) + 1j * np.asarray(d["Z_im"], dtype=float)
        inst.clamped = False
        inst._conf_hist = {}
        inst.W_internal = np.asarray(d["W_internal"], dtype=float)
        inst.intrinsic_velocity = np.asarray(d["intrinsic_velocity"], dtype=float)
        inst.is_excitatory = np.asarray(d["is_excitatory"], dtype=bool)
        inst._sign = np.where(inst.is_excitatory, 1.0, -1.0)
        inst.baseline_activation = np.asarray(d["baseline_activation"], dtype=float)
        rng = np.random.default_rng()
        inst.phases = rng.uniform(0, 2 * np.pi, inst.n_units)
        inst.activation = inst.baseline_activation.copy()
        inst.prev_phases = inst.phases.copy()
        inst.prev_channel_phases = np.zeros(inst.n_channels)
        inst.prev_channel_gain = np.ones(inst.n_channels)
        inst._first_step = True
        inst.last_velocity = np.zeros(inst.n_units)
        inst._plasticity_scale = 1.0 / np.sqrt(inst.n_units)
        return inst
