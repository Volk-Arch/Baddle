"""PhonemeEnsemble — multi-scale Kuramoto ensemble for cochlear input.

Twenty-four phase oscillators tiered across audio-scale natural frequencies —
6 each at theta (6 Hz, prosodic span), alpha (10 Hz, transition span),
beta (20 Hz, syllable span), gamma (40 Hz, phoneme span). Frame-by-frame
cochlear input drives each oscillator via amplitude-weighted phase pull;
internal coupling is the existing `PhaseDynamics` Kuramoto step.

Why multi-scale: a 300 ms word naturally spans ~2 theta cycles and ~12 gamma
cycles. Time ENCODES in the natural frequencies themselves — we never slice
the audio into equal-length frames, so words of different durations align by
their natural rhythm phase, not by sample index. This is the TimeWaves trick
(circadian / ultradian / infradian → biological-scale time as phase channels)
moved down five orders of magnitude to audio scale.

Output: 24-dim final phase pattern + per-tier order parameter Z = mean(e^iφ)
(four complex numbers — coherence × dominant phase per tier).

Pre-integration scaffold — currently lives in scripts/ experiments; will be
wired into substrate proper after the probe set confirms the full pipeline
(text→IPA→pseudo-audio→cochlear→ensemble) carries phonetic geometry.
"""

from __future__ import annotations

import numpy as np

from .phase_dynamics import PhaseDynamics


# Audio-scale tier frequencies (Hz). One oscillator group per tier, six each →
# 24 oscillators total (matches CochlearPhaseAdapter's default n_channels=24).
# Tiers chosen from speech-EEG literature: gamma encodes phonemes, beta syllables,
# alpha transitions, theta prosody. Real cochlear traffic spans all four.
TIER_HZ = (("theta", 6.0), ("alpha", 10.0), ("beta", 20.0), ("gamma", 40.0))
PER_TIER = 6
N_OSCILLATORS = len(TIER_HZ) * PER_TIER  # 24


def _natural_frequencies(seed: int = 7) -> np.ndarray:
    """24-dim rad/sec — six oscillators per tier, small jitter around tier centre.

    Slight heterogeneity (±10 %) breaks pathological degeneracy and matches the
    classical Kuramoto convention of N(0, σ) intrinsic spread (PhaseDynamics
    uses DEFAULT_INTRINSIC_SCALE = 1/√(2π); we override with biologically
    motivated centres + small jitter).
    """
    rng = np.random.default_rng(seed)
    out = np.zeros(N_OSCILLATORS)
    for i, (_, hz) in enumerate(TIER_HZ):
        jitter = 1.0 + 0.10 * rng.standard_normal(PER_TIER)
        out[i * PER_TIER:(i + 1) * PER_TIER] = 2.0 * np.pi * hz * jitter
    return out


class PhonemeEnsemble:
    """Multi-scale driven Kuramoto network over cochlear input.

    Reuses `PhaseDynamics` for the coupling step. The per-frame drive added on
    top is the substrate's «input forcing» — amplitude_i · sin(input_phase_i − φ_i),
    a Kuramoto-style pull toward the cochlear channel's instantaneous phase
    when that band has energy.

    Note on dt: ensemble dt is the frame rate of the cochlear input (10 ms by
    default). Natural frequencies are in rad/sec so the per-step phase advance
    is `omega * dt`. Don't conflate with audio sample rate (22050 Hz) — the
    ensemble lives at frame rate, two orders of magnitude slower.
    """

    def __init__(
        self,
        n_oscillators: int = N_OSCILLATORS,
        seed: int = 7,
        coupling_scale: float = 0.05,
        drive_strength: float = 30.0,
        frame_dt: float = 0.01,
    ):
        assert n_oscillators == N_OSCILLATORS, (
            f"PhonemeEnsemble is tiered (theta/alpha/beta/gamma × {PER_TIER}); "
            f"only n_oscillators={N_OSCILLATORS} supported in this scaffold."
        )
        self.N = n_oscillators
        self.frame_dt = float(frame_dt)
        self.drive_strength = float(drive_strength)
        self.dyn = PhaseDynamics(
            n_phases=n_oscillators,
            seed=seed,
            coupling_scale=coupling_scale,
        )
        # Override natural frequencies with multi-scale tiers.
        self.dyn.omega = _natural_frequencies(seed=seed)
        # Deterministic initial phases — every signal starts from the same state
        # so HOMOPHONE pairs (identical pseudo-audio) end at identical phases.
        self.phases = np.zeros(n_oscillators)
        # Per-tier trajectory snapshot, populated in process() for stat collection.
        self._tier_trajectory: list[np.ndarray] = []
        # Initial coupling matrix — used by reset_K() so each training run can
        # start fresh (we want to measure what learning adds, not the random init).
        self._K_initial = self.dyn.K.copy()

    def reset(self) -> None:
        """Restore initial deterministic phases for a fresh signal."""
        self.phases = np.zeros(self.N)
        self._tier_trajectory = []

    def reset_K(self) -> None:
        """Reset the coupling matrix to its initial random state. Use between
        training experiments to A/B compare a fresh vs trained ensemble."""
        self.dyn.K = self._K_initial.copy()

    def step(
        self,
        cochlear_complex: np.ndarray,
        learn: bool = False,
        lr: float = 0.001,
    ) -> np.ndarray:
        """One frame: apply input drive + Kuramoto coupling step.

        cochlear_complex: (n_oscillators,) complex — per-channel envelope · e^iφ
        from one cochlear frame. Envelope is normalised by its frame mean so
        the drive force is proportion-of-band-energy, not absolute (loud and
        quiet signals are pulled equivalently).

        learn: if True, apply Hebbian update to the coupling matrix K after the
            phase step — ΔK_ij = lr · cos(φ_i − φ_j) · env_i · env_j. Pairs of
            oscillators that are both ACTIVE (band has energy) and SYNCHRONISED
            strengthen their link; active-but-anti-phase pairs weaken. Standard
            phase-oscillator Hebbian (Hopfield-Wilson 1980s, modern resurgence
            in oscillatory neural networks). K bounded [-1, +1] для stability.
        """
        env = np.abs(cochlear_complex)
        env_mean = float(env.mean())
        if env_mean > 1e-9:
            env_n = env / env_mean   # frame-normalised, mean = 1
        else:
            env_n = env
        input_phase = np.angle(cochlear_complex)
        # Strong amplitude-weighted phase pull. drive_strength has units of
        # rad/sec; with strength=30 and frame_dt=0.01 the per-step phase nudge
        # is ~0.3 rad — enough to actually entrain against natural drift.
        drive = self.drive_strength * env_n * np.sin(input_phase - self.phases)
        self.phases = self.dyn.step(self.phases, dt=self.frame_dt)
        self.phases = (self.phases + drive * self.frame_dt) % (2.0 * np.pi)

        if learn and env_mean > 1e-9:
            # Oja-modified Hebbian: ΔK_ij = lr · activity · (cos(Δφ) − K_ij).
            # The −K_ij decay term makes K self-normalising — pairs that
            # stay co-synchronised approach cos(Δφ) ≈ 1, K saturates near +1
            # naturally; pairs that don't co-sync get pulled toward 0 instead
            # of indefinite Hebbian growth. Equilibrium K_ij = <cos(Δφ)>, the
            # signal we actually want. Avoids the runaway that plain Hebb hits.
            phase_diff = self.phases[None, :] - self.phases[:, None]
            coherence = np.cos(phase_diff)
            activity = np.outer(env_n, env_n)
            delta = lr * activity * (coherence - self.dyn.K)
            np.fill_diagonal(delta, 0.0)
            delta = 0.5 * (delta + delta.T)
            self.dyn.K = np.clip(self.dyn.K + delta, -1.0, 1.0)
        return self.phases

    def process(
        self,
        framed_cochlear: np.ndarray,
        learn: bool = False,
        lr: float = 0.001,
    ) -> dict:
        """Run the ensemble over a sequence of cochlear frames.

        framed_cochlear: (n_frames, n_oscillators) complex.
        learn: if True, K is updated on every frame (Hebbian) — use this when
            training; leave False when measuring signatures (frozen K).

        Returns dict with:
          final_phases     — (N,) ∈ [0, 2π)
          tier_order       — (4,) complex Z per tier, time-averaged trajectory
                             (mean over frames, not just final — robust to drift)
          mean_coherence   — scalar mean |Z| across tiers (0 = chaos, 1 = total sync)
        """
        self.reset()
        for frame in framed_cochlear:
            self.step(frame, learn=learn, lr=lr)
            self._tier_trajectory.append(self._tier_order_now())
        if not self._tier_trajectory:
            return {
                "final_phases": self.phases.copy(),
                "tier_order": np.zeros(len(TIER_HZ), dtype=np.complex128),
                "mean_coherence": 0.0,
            }
        traj = np.stack(self._tier_trajectory, axis=0)  # (n_frames, 4) complex
        tier_avg = traj.mean(axis=0)
        return {
            "final_phases": self.phases.copy(),
            "tier_order": tier_avg,
            "mean_coherence": float(np.mean(np.abs(tier_avg))),
        }

    def _tier_order_now(self) -> np.ndarray:
        out = np.zeros(len(TIER_HZ), dtype=np.complex128)
        for i in range(len(TIER_HZ)):
            block = self.phases[i * PER_TIER:(i + 1) * PER_TIER]
            out[i] = np.mean(np.exp(1j * block))
        return out

