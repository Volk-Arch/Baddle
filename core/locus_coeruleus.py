"""LocusCoeruleus — NE-modulated slow pacemaker layer.

Biology: when surprise (prediction error) hits, the Locus Coeruleus releases
norepinephrine system-wide — Bouret-Sara «network reset». In Kuramoto terms,
a slow high-amplitude wave appears that, через destructive interference,
rips apart the fast cluster that produced the wrong prediction. The substrate
does not «decide» to reset — the new pacemaker simply outcompetes the old
coherence pattern.

Architecture:
  - `hub_phases` — N independent slow oscillators (~10× slower than body
    Kuramoto ω). Asleep, they drift silently.
  - **Amplitude IS a Hill dose-response on NE excess** (`chem[2] − 0.5`). No
    separate `hub_amplitude` scalar — paradigm-clean: substrate's chem state IS
    the behaviour controller. Hub ignites cooperatively (Hill n>1) когда surprise
    spikes NE above baseline — receptor-honest, not a linear ramp + hard cutoff.
  - Decay через existing chem mean-reversion (γ=0.5 → ~2s back к baseline).
    No new decay mechanism.
  - Forcing added к Kuramoto coupling term в `phase_dynamics.step` —
    `amplitude · mean_k(sin(hub_k − body_i))`. Mathematically symmetric к
    a strong external oscillator entering coupling at rate proportional to
    NE excess.

Trigger paths (substrate's prediction errors):
  - Dialog RPE (api/runtime.py:_apply_dialog_feedback) — substrate predicts
    user response, miss = surprise.
  - Task RPE (api/runtime.py:_attribute_task_rpe) — task outcome ≠ expected.
  - Substrate self-prediction RPE (★ open — future chunk).

Hub-волна passes — substrate finds new resonance pattern bottom-up
(cortical input still flowing). Old coherence cluster gone, new one settles.
Closing ★ confidence-from-cycle (Igor 2026-05-27).

См. chat-Волновые-Системы-и-Ошибки.txt (Igor 2026-05-28) для biology refs:
Bouret-Sara network reset hypothesis · Yu-Dayan two-uncertainties.
"""

from __future__ import annotations

import numpy as np


# Biology — NE axis index in chem vector.
NE_AXIS: int = 2

# NE baseline (max-entropy chem default 0.5). Hub silent at baseline;
# excess above this drives forcing.
NE_BASELINE: float = 0.5

# Display-only «hub active» cutoff — the UI shows the hub as firing when its
# Hill amplitude exceeds this (process/state_snapshot.hub_active). NOT a
# behavioural gate anymore: the old hard `amp < FORCING_NE_THRESHOLD → silent`
# switch is replaced by the Hill toe (smooth cooperative onset) — see `hill`.
FORCING_NE_THRESHOLD: float = 0.05

# NE→forcing dose-response — the Hill equation (cooperative ligand binding,
# Hill 1910): the biologically literal form of a chem level driving a saturating
# response. Replaces the old `excess*2` linear scale + the hard threshold gate
# (two magic constants) with K,n that carry physical meaning — K = NE excess at
# half-max forcing, n = cooperativity of the LC ignition (the Bouret-Sara network
# reset is a switch-like cooperative burst, not a linear ramp). Both measurable.
NE_FORCING_K: float = 0.25      # half-max forcing at chem[2] ≈ 0.75
NE_FORCING_N: float = 2.5       # Hill coefficient (>1 = cooperative / sigmoidal)


def hill(x: float, k: float, n: float) -> float:
    """Hill equation  xⁿ / (Kⁿ + xⁿ) ∈ [0, 1] — cooperative dose→response.

    A «dose» is non-negative → x is clamped к ≥0 (here NE *excess* over baseline;
    reduced NE doesn't drive forcing). n=1 → Michaelis-Menten hyperbola, n→∞ →
    step at K. One primitive with physical parameters (K half-saturation, n
    cooperativity) — vs a sigmoid's parameter-free math form.
    """
    x = max(0.0, float(x))
    if x <= 0.0:
        return 0.0
    xn = x ** float(n)
    return float(xn / (float(k) ** float(n) + xn))

# Hub frequency range. Body Kuramoto ω ~ N(0, 1/√(2π)) ≈ 0.4 rad/s typical
# magnitude; hubs at 0.02-0.06 rad/s are ~10× slower (theta-vs-gamma
# biological analogue). Wide gap prevents entrainment (body locking onto
# hub rhythm instead of being disrupted by it).
HUB_FREQ_LO: float = 0.02
HUB_FREQ_HI: float = 0.06

# Inter-hub Kuramoto coupling — hubs synchronize amongst themselves over
# ~50 ticks after trigger. Without this, independent hubs with uniform
# phases mean-field-cancel к ~0 forcing on body. K=0.5 calibrated empirically
# so the 3-phase reset emerges natural: ignition (10-20 ticks, chaotic),
# interference (50-100 ticks, sync emerging — forcing rises к ~0.3-0.4),
# dissolution (after NE decays back к baseline через chem mean-reversion).
INTER_HUB_COUPLING: float = 0.5

# Number of hub oscillators. Body has 3 phases — 8 hubs gives the hub
# layer enough internal coherence dynamics (ignition → sync → forcing →
# decay) for the LLM-described 3-phase reset to emerge naturally.
DEFAULT_N_HUBS: int = 8


class LocusCoeruleus:
    """NE-modulated slow pacemaker.

    Sleeps at chem[2] baseline. Surprise → NE up → forcing emerges in
    Kuramoto coupling → fast cluster ripped apart. Decay via chem mean-
    reversion (γ=0.5).
    """

    def __init__(
        self,
        n_hubs: int = DEFAULT_N_HUBS,
        seed: int = 42,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.n_hubs = int(n_hubs)
        self.hub_phases = self._rng.uniform(0.0, 2.0 * np.pi, self.n_hubs)
        self.hub_freqs = self._rng.uniform(
            HUB_FREQ_LO, HUB_FREQ_HI, self.n_hubs,
        )
        # Last trigger event — one of the 3 RPE sources fired NE bump. UI
        # surface via state_snapshot. Transient — не persisted across loads.
        self.last_trigger: dict | None = None

    def step_phases(self, dt: float) -> None:
        """Advance hub phases by dt — slow oscillators с small inter-hub
        Kuramoto coupling. After a trigger() randomizes phases, the
        coupling drags them к common phase over ~20 ticks (ignition phase
        from the 3-phase reset). Without inter-coupling, uniform phases
        would mean-field-cancel to ~0 forcing on body.
        """
        diff = self.hub_phases[None, :] - self.hub_phases[:, None]
        mean_field = np.sin(diff).sum(axis=1) / self.n_hubs
        drive = self.hub_freqs + INTER_HUB_COUPLING * mean_field
        self.hub_phases = (
            self.hub_phases + drive * float(dt)
        ) % (2.0 * np.pi)

    def amplitude(self, chem: np.ndarray) -> float:
        """Hub amplitude = a Hill dose-response on NE excess over baseline ∈ [0,1].

        chem[2] ≤ 0.5 → 0 (decreased / normal NE doesn't drive forcing — only
        excess). Above baseline the excess drives a cooperative (Hill) rise toward
        1, half-max at excess = NE_FORCING_K (chem[2] ≈ 0.75). Receptor-honest:
        LC ignition is cooperative binding, not the old linear `excess*2` + cutoff.
        """
        excess = float(chem[NE_AXIS]) - NE_BASELINE
        return hill(excess, NE_FORCING_K, NE_FORCING_N)

    def forcing(
        self, body_phases: np.ndarray, chem: np.ndarray,
    ) -> "np.ndarray | None":
        """Hub forcing term to add к Kuramoto drive для each body phase.

        Returns None when NE excess below threshold (hub silent — caller
        skips the add). Otherwise:
            forcing_i = amplitude · mean_k(sin(hub_k − body_i))

        Sign-aware: hubs pull body phases toward hub mean; destructive
        interference with body's own coupling emerges from the difference.
        """
        amp = self.amplitude(chem)
        if amp <= 0.0:                      # no NE excess → hub silent (Hill toe → 0)
            return None
        body = np.asarray(body_phases, dtype=float)
        diff = self.hub_phases[None, :] - body[:, None]  # (n_body, n_hubs)
        return amp * np.sin(diff).mean(axis=1)

    def trigger(
        self,
        chem: np.ndarray,
        error_magnitude: float,
        gain: float = 0.3,
        source: str = "unknown",
        ts: float | None = None,
    ) -> None:
        """Surprise → bump NE up + randomize hub phases. Body phases NOT
        touched — forcing arrives через next phase_dynamics.step.

        Hub phase randomization gives the «ignition» phase from the 3-phase
        reset: hubs start chaotic, sync over ~20 ticks через inter-coupling,
        then start forcing body. Без randomization hub phase pattern persists
        across triggers, so successive errors hit same hub configuration —
        less «fresh» reset. Biologically: each LC burst is a coordinated
        firing event, не continuation of previous burst's phase.

        `error_magnitude` ≥ 0 (магнитуда, не signed RPE — direction is
        irrelevant for arousal, only size of mismatch). `source` labels
        which RPE channel fired (dialog / task / self) for UI surface.
        """
        magnitude = float(max(0.0, error_magnitude))
        bump = float(gain) * magnitude
        new_ne = float(chem[NE_AXIS]) + bump
        chem[NE_AXIS] = float(max(0.05, min(1.45, new_ne)))
        self.hub_phases = self._rng.uniform(0.0, 2.0 * np.pi, self.n_hubs)
        self.last_trigger = {
            "source": str(source),
            "ts": float(ts) if ts is not None else None,
            "magnitude": round(magnitude, 4),
            "ne_after": round(float(chem[NE_AXIS]), 3),
        }

    def to_dict(self) -> dict:
        return {
            "n_hubs": self.n_hubs,
            "hub_phases": self.hub_phases.tolist(),
            "hub_freqs": self.hub_freqs.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LocusCoeruleus":
        instance = cls.__new__(cls)
        instance.n_hubs = int(d.get("n_hubs", DEFAULT_N_HUBS))
        instance.hub_phases = np.asarray(
            d.get("hub_phases", []), dtype=float,
        )
        instance.hub_freqs = np.asarray(
            d.get("hub_freqs", []), dtype=float,
        )
        # RNG state не persisted — trigger phase randomization stochastic
        # by design (each LC burst is fresh, не reproducible).
        instance._rng = np.random.default_rng()
        instance.last_trigger = None
        return instance
