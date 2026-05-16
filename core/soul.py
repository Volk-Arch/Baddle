"""Substrate soul file — single JSON persistence для всех structural params.

Soul = что persists across sessions (slow-learned params): posteriors,
couplings, phase dynamics K, observer history, phase memory, time.
State vector S не persisted — re-settles в landscape each tick.

Item 11 cleanup (v2 wishlist): single file vs v1 multi-file wave_state/.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .cortical_resonator import CorticalResonator
from .couplings import CouplingMatrix
from .phase_dynamics import PhaseDynamics
from .phase_memory import PhaseMemory
from .posteriors import BaddleAxisPosterior, make_default_posteriors
from .state_vector import StateVector
from .timewaves import TimeWaves
from .wave_observer import WaveObserver


SOUL_VERSION = "0.3"  # bumped — added cortical_resonator section (V1 N=64 port)


@dataclass
class Substrate:
    """Все substrate structural params — single source of truth для soul file."""

    posteriors: dict[str, BaddleAxisPosterior]
    couplings: CouplingMatrix
    phase_dynamics: PhaseDynamics
    wave_observer: WaveObserver
    timewaves: TimeWaves
    phase_memory: PhaseMemory
    cortical_resonator: CorticalResonator
    # Workstream c flag (reserved 2026-05-16 per c.1 of diffusion-paradigm.md).
    # Default False — chem evolution stays additive. When True (c.3+), chem
    # dynamics switch к subtractive (denoising of baseline toward inhibition-
    # weighted equilibrium) and posteriors к SuppressionPosterior bank (c.2).
    # **Currently a no-op marker** — no code reads it yet. Reserved early so
    # c.2-c.10 work can branch off без constructor signature churn.
    subtractive_chem: bool = False

    @classmethod
    def fresh(
        cls,
        seed: int = 42,
        sync_time_to_now: bool = False,
        biology_couplings: bool = True,
        subtractive_cortex: bool = False,
        subtractive_chem: bool = False,
    ) -> "Substrate":
        """Cold-start substrate. WaveObserver wired к PhaseMemory.

        biology_couplings=True (default) → CouplingMatrix.biology_init() —
        neurotransmitter interactions encoded в w_ij (DA-5HT antagonism etc.).
        False → random Gaussian baseline.

        cortical_resonator (V1 N=64 port) — multi-modal phase substrate
        parallel to body[3]. 24 input channels + 3 time channels.

        subtractive_cortex=True → Koenig-Robert et al (2024) paradigm POC:
        baseline noise активность, top-down inhibition sculpts coherent pattern.
        Flips Dale's law к 20E/80I (cortical reality). См. core/cortical_resonator.

        subtractive_chem=False (default) — RESERVED flag для workstream c
        в `docs/diffusion-paradigm.md`. Switches chem dynamics + posteriors
        к suppression-kernel paradigm. Currently no-op; c.2-c.10 will gate
        behaviour off this flag.
        """
        memory = PhaseMemory()
        if biology_couplings:
            couplings = CouplingMatrix.biology_init()
        else:
            couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=seed)
        return cls(
            posteriors=make_default_posteriors(),
            couplings=couplings,
            phase_dynamics=PhaseDynamics(seed=seed),
            wave_observer=WaveObserver(memory=memory),
            timewaves=TimeWaves(sync_to_now=sync_time_to_now),
            phase_memory=memory,
            cortical_resonator=CorticalResonator(
                seed=seed, subtractive=subtractive_cortex,
            ),
            subtractive_chem=subtractive_chem,
        )

    def to_dict(self) -> dict:
        return {
            "version": SOUL_VERSION,
            "posteriors": {name: p.to_dict() for name, p in self.posteriors.items()},
            "couplings": self.couplings.to_dict(),
            "phase_dynamics": self.phase_dynamics.to_dict(),
            "wave_observer": self.wave_observer.to_dict(),
            "timewaves": self.timewaves.to_dict(),
            "phase_memory": self.phase_memory.to_dict(),
            "cortical_resonator": self.cortical_resonator.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Substrate":
        version = d.get("version")
        if version != SOUL_VERSION:
            raise ValueError(
                f"Soul version mismatch: file={version!r}, current={SOUL_VERSION!r}"
            )
        posteriors = {
            name: BaddleAxisPosterior.from_dict(p_data)
            for name, p_data in d.get("posteriors", {}).items()
        }
        phase_memory = PhaseMemory.from_dict(d.get("phase_memory", {}))
        # WaveObserver гets memory wired post-init
        wave_observer = WaveObserver.from_dict(
            d["wave_observer"], memory=phase_memory,
        )
        return cls(
            posteriors=posteriors,
            couplings=CouplingMatrix.from_dict(d["couplings"]),
            phase_dynamics=PhaseDynamics.from_dict(d["phase_dynamics"]),
            wave_observer=wave_observer,
            timewaves=TimeWaves.from_dict(d["timewaves"]),
            phase_memory=phase_memory,
            cortical_resonator=CorticalResonator.from_dict(d["cortical_resonator"]),
        )

    def save(self, path: Path | str) -> None:
        """Atomic JSON write: tmp file в same dir + os.replace rename."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8",
            dir=path.parent, delete=False, suffix=".tmp",
        ) as tmp:
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp_path = tmp.name
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, path: Path | str) -> "Substrate":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
