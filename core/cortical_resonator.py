"""V1 RelationalResonator port — N=64 multi-modal phase substrate.

Port of v1/src/wave_engine/resonator.py (321 LOC, 1:1 math fidelity).
Sits orthogonal to existing N=3 body[] phases: cortical_resonator handles
**multi-modal phase encoding** (text + HRV + audio + future video через
24 input channels + 3 time channels). body[3] handles physical rhythms.

V1 ontology:
    distinct(A≠B): pairwise sin(phase_j - phase_i) on circle
    tension:       weighted sum of distincts (extdrive + intdrive + intrinsic)
    collapse:      phase advance proportional to tension
    plasticity:    cross-time STDP — W_ij tracks how j's prev maps к i's now

No magic strengths — только topology (n_units, n_channels) +
1/√fan-in scaling + Dale's law E/I sign columns + ring locality mask.
"""

from __future__ import annotations

import numpy as np


def cortical_input_width() -> int:
    """The cortical INPUT width = phonemic(form) + semantic(meaning) + body + RAG + visual.
    Text rides two pathways (todo-32): cochlear phonemic (21, «как звучит» — form/timbre) AND
    PhaseTextAdapter (64, «что значит» — meaning), so cross-time STDP learns causal MEANING, not
    just form-transitions. Vision rides two pathways too: the Gabor retina (VISUAL_DIM, magno —
    achromatic edges/motion/pose, adapters/phase_visual) AND colour opponency (CHROMATIC_DIM, parvo
    — «what is it» category, adapters/phase_chromatic). Each modality on its own slot — same binding
    machinery, more channels. Single source of truth for soul.create_default + from_dict migration +
    runtime slot layout. Lazy adapter imports avoid an import cycle."""
    from adapters.phase_text_phonemic import PHONEMIC_DIM
    from adapters.phase_text import TEXT_PHASE_DIM
    from adapters.phase_rag import RAG_DIM
    from adapters.phase_visual import VISUAL_DIM
    from adapters.phase_chromatic import CHROMATIC_DIM
    from adapters.phase_motor import MOTOR_DIM
    return PHONEMIC_DIM + TEXT_PHASE_DIM + 3 + RAG_DIM + VISUAL_DIM + CHROMATIC_DIM + MOTOR_DIM


class CorticalResonator:
    """N-unit phase resonator с Dale's law + ring locality + STDP plasticity.

    State:
      phases — (n_units,) angles ∈ [0, 2π)
      W_in — (n_units, n_channels) channel→unit relations (all positive)
      W_internal — (n_units, n_units) unit→unit relations (Dale columns)
      prev_phases / prev_channel_phases — для cross-time STDP

    Multi-modal channels layout (caller orchestrates slot allocation):
      [0 .. n_input_channels)         input modalities (phonemic / body / RAG)
      [n_input_channels .. n_channels) time channels (circadian/ultradian/infradian)

    Default 28 input channels = 21 phonemic (text+audio shared cochlear path) +
    3 body broadcast (breath/hr/typing) + 4 RAG (top-K retrieval node phases).
    Каller orchestrates the slot allocation via api/runtime.py's CORTICAL_*_SLOTS.
    """

    def __init__(
        self,
        n_units: int = 64,
        n_input_channels: int = 28,
        n_time_channels: int = 3,
        excitatory_ratio: float | None = None,
        seed: int = 42,
        subtractive: bool = False,
        baseline_activation: tuple[float, float] = (0.85, 1.0),
    ):
        """Build cortical resonator.

        `subtractive=True` — Koenig-Robert et al (2024) paradigm. Substrate
        starts с high baseline noise (default activation ~0.6-1.0). Top-down
        channels INHIBIT non-matching units (via channel-phase misalignment).
        «Image» = coherent activation pattern of unsuppressed units.

        В subtractive mode default `excitatory_ratio` flips к 0.2 (20E/80I —
        cortical reality: inhibitory interneurons dominate). User override
        via explicit excitatory_ratio kwarg.
        """
        self.subtractive = bool(subtractive)
        if excitatory_ratio is None:
            excitatory_ratio = 0.2 if self.subtractive else 0.8

        rng = np.random.default_rng(seed)
        self.n_units = n_units
        self.n_input_channels = n_input_channels
        self.n_time_channels = n_time_channels

        # Phases — random initial spread
        self.phases = rng.uniform(0, 2 * np.pi, n_units)

        # Intrinsic velocity per oscillator — moderate spread (V1 convention)
        # 1/√(2π) ≈ 0.4 — physical convention для standard normal density peak height.
        self.intrinsic_velocity = rng.standard_normal(n_units) / np.sqrt(2 * np.pi)

        # Baseline activation — high noise default (subtractive paradigm:
        # baseline noise gets sculpted by inhibition). In additive mode unused.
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

        # W_internal — Dale per source column
        self.W_internal = (np.abs(rng.standard_normal((n_units, n_units)))
                            / np.sqrt(n_units))
        self.W_internal = self.W_internal * self._sign[None, :]
        np.fill_diagonal(self.W_internal, 0)

        # All-to-all internal coupling (no ring locality). The old ring/Gaussian mask
        # (char_length ≈ √N·2π/N) drove distant units' coupling to ~exp(−8) ≈ 0, which BARRED
        # cross-time STDP from linking DISTANT semantic units — and causality links exactly the
        # distant («дождь → мокро» sit in different parts of the field). With all-to-all, cross-time
        # STDP learns causal structure (probe causal_stdp_probe: separation −0.07 → +0.26). The
        # homeostatic row-norm still bounds runaway, so dropping locality doesn't destabilise
        # (Igor 2026-06-17 — causal in the WAVE needs distant links).
        self.locality_mask = np.ones((n_units, n_units))
        np.fill_diagonal(self.locality_mask, 0)
        self.W_internal = self.W_internal * self.locality_mask

        # Plasticity timescale ratio — 1/√N
        self._plasticity_scale = 1.0 / np.sqrt(n_units)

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
        if self.subtractive:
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
            ch_corr = np.cos(self.prev_channel_phases[None, :]
                              - self.phases[:, None])
            target_w_in = np.abs(ch_corr)
            self.W_in += (target_w_in - self.W_in) * self._plasticity_scale * self.prev_channel_gain[None, :]

            # W_internal — Dale's law per source column + locality mask
            int_corr = np.cos(self.prev_phases[None, :]
                               - self.phases[:, None])
            target_w_int = np.abs(int_corr) * self._sign[None, :]
            dW_int = ((target_w_int - self.W_internal)
                       * self._plasticity_scale * self.locality_mask)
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

    def distinctness(self) -> float:
        """Mean off-diagonal sin²(phase_j - phase_i) — pairwise relations.

        0 = identical phases (collapse to one state).
        ~0.5 = uniform random scatter.
        High = rich pattern of relations.
        """
        diff = self.phases[None, :] - self.phases[:, None]
        sin_diff = np.sin(diff)
        n = self.n_units
        mask = ~np.eye(n, dtype=bool)
        return float((sin_diff[mask] ** 2).mean())

    def efferent(self) -> np.ndarray:
        """What this area PROJECTS — its bound state, as a real vector (cos ⊕ sin of the unit phases).

        A cortical area with afferents and no efferents does not exist. This field had `W_in`
        (channels → units) and `W_internal` (units → units) and NO output at all, so nothing
        downstream could read what it bound: measured, a sustained perturbation of the field reached
        belief_core 0.000 over 280 ticks, and at the settle edge the substrate could report THAT a
        thought had settled while taking WHAT it settled on from the graph instead.

        cos ⊕ sin is how phase is read everywhere else here, and it deliberately keeps this out of a
        linear phase MIX: mixing phases destroys their metric (measured — a Gaussian 256→K projection
        of a phase code scored WORSE than simply sampling K of its channels, at every K). The
        receiving organ re-projects this real vector through its own input path, the way it ingests
        any other content.
        """
        return np.concatenate([np.cos(self.phases), np.sin(self.phases)])

    def attractor_signature(self) -> np.ndarray:
        """Sorted phases — rotation-invariant attractor pattern fingerprint.

        Different inputs should produce different signatures (cone control).
        """
        return np.sort(self.phases)

    def active_unit_count(self, threshold: float = 0.3) -> int:
        """Number of units с activation > threshold (subtractive paradigm).

        Sparse output expected: только units that survive top-down inhibition.
        In additive mode (subtractive=False), activation stays at baseline →
        most units active.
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

    def relation_strength(self) -> dict:
        """Holography signal: ||W|| показывает накопленную связность."""
        return {
            "W_in_norm": float(np.linalg.norm(self.W_in)),
            "W_internal_norm": float(np.linalg.norm(self.W_internal)),
            "W_in_max": float(np.abs(self.W_in).max()),
            "W_internal_max": float(np.abs(self.W_internal).max()),
        }

    # ── Persistence ──────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "n_units": int(self.n_units),
            "n_input_channels": int(self.n_input_channels),
            "n_time_channels": int(self.n_time_channels),
            "subtractive": bool(self.subtractive),
            "phases": self.phases.tolist(),
            "prev_phases": self.prev_phases.tolist(),
            "prev_channel_phases": self.prev_channel_phases.tolist(),
            "W_in": self.W_in.tolist(),
            "W_internal": self.W_internal.tolist(),
            "intrinsic_velocity": self.intrinsic_velocity.tolist(),
            "is_excitatory": self.is_excitatory.tolist(),
            "sign": self._sign.tolist(),
            "locality_mask": self.locality_mask.tolist(),
            "baseline_activation": self.baseline_activation.tolist(),
            "activation": self.activation.tolist(),
            "first_step": bool(self._first_step),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CorticalResonator":
        """Restore from saved dict — load structural / learned fields,
        **re-init operating state**.

        Paradigm rule: «State не persisted — substrate re-settles в
        landscape after load». StateVector honours this (нет в bundle);
        cortical operating state must too. So `phases` / `activation`
        / `prev_phases` / `prev_channel_phases` / `_first_step` are
        re-initialised from random + baseline, NOT restored от dict,
        even though to_dict still records them (backward-compat для
        old bundles).

        Restored (structural / learned):
        - W_in, W_internal, intrinsic_velocity, is_excitatory, _sign,
          locality_mask, baseline_activation.
        """
        # Layout-change guard (todo-32): a bundle saved before the semantic input channel has a
        # NARROWER W_in — it can't be restored into the new width. Re-init the cortex fresh at the
        # current layout; graph + phase_memory still load, the cortex relearns its couplings from
        # experience (its learned W was thin anyway). No silent shape crash.
        if int(d["n_input_channels"]) != cortical_input_width():
            return cls(
                n_units=int(d["n_units"]), n_input_channels=cortical_input_width(),
                n_time_channels=int(d.get("n_time_channels", 3)),
                subtractive=bool(d.get("subtractive", False)), seed=42,
            )
        inst = cls.__new__(cls)
        inst.n_units = int(d["n_units"])
        inst.n_input_channels = int(d["n_input_channels"])
        inst.n_time_channels = int(d["n_time_channels"])
        inst.subtractive = bool(d.get("subtractive", False))
        inst.W_in = np.asarray(d["W_in"], dtype=float)
        inst.W_internal = np.asarray(d["W_internal"], dtype=float)
        inst.intrinsic_velocity = np.asarray(d["intrinsic_velocity"], dtype=float)
        inst.is_excitatory = np.asarray(d["is_excitatory"], dtype=bool)
        inst._sign = np.asarray(d["sign"], dtype=float)
        inst.locality_mask = np.asarray(d["locality_mask"], dtype=float)
        base = d.get("baseline_activation")
        inst.baseline_activation = (
            np.asarray(base, dtype=float)
            if base is not None
            else np.ones(inst.n_units) * 0.8
        )
        # Operating state — re-init, не restore. Substrate re-settles
        # от random phases + baseline activation. Saved values в dict
        # ignored (paradigm-purity, см. memory project_wave_persistence_
        # violation_20260515).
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
