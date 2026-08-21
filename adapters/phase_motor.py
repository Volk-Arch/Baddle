"""MotorPhaseAdapter — a motor command → phase: the motor cortical slot, the OUTPUT analog of the retina.

Where phase_visual turns light into phase, this turns a COMMAND (steer, throttle, … a configurable list
of degrees of freedom) into phase on its own cortical slot — so the substrate FEELS its own act as part
of the field, not as an external number. Then the SAME cross-time STDP / belief_core that binds view→view
binds command→outcome: the command sits in the phase signature, so «this command AT this view → crash»
becomes learnable, not just «this felt-state is dangerous».

Configurable N (Igor 2026-07-01: каждую степень свободы субстрат нащупывает САМ) — add a channel to
MOTOR_CHANNELS (e.g. "head" for a head-turn) and it gets its own slot + is nascented by the same loop,
no new mapping. MOTOR_CHANNELS/MOTOR_DIM is the single source of truth for cortical_input_width + the
runtime slot layout (like PHONEMIC_DIM / BODY_PHASES). A width change re-seeds W_in once (from_dict), as
adding vision did — the graph/memory survive, the cortex relearns the motor couplings.

API parity with phase_visual / phase_chromatic:
  encode(command) → (n_channels,) phases ∈ [0, 2π)   — the cortical-input form
"""
from __future__ import annotations

import numpy as np

# Degrees of freedom. Add a channel and the substrate feels + learns it on its own slot with no new
# mapping (steer → throttle → head-turn → …). Single source of truth for width + slot layout.
# ⊙⊙⊙⊙ И ГОЛОВА ЗАНЯЛА СВОИ ДВА, РАДИ ЧЕГО СЛОТ И ПРОЕКТИРОВАЛСЯ (08-18). Она даёт ДВА разных
# акта, и путать их нельзя: `gaze` — ПОВОРОТ (меняет, куда смотрю; базы не даёт вовсе, потому что
# точка съёмки та же), `sway` — БОКОВАЯ СТОЙКА (меняет только РАЗНОС точек съёмки, то есть базу
# триангуляции; куда смотрю — не меняет). Оба были построены и оба СОВЕРШАЛИСЬ, не будучи
# почувствованными: акт без своего слота есть внешняя ручка, а не степень свободы субстрата.
# ⊙ Каждый канал безразмерен СВОИМ пределом (половина поля зрения · габарит тела), а не масштабом.
# ⊙⊙ И ТРЕТИЙ АКТ ГОЛОВЫ — `verge`, СВЕДЕНИЕ: он не меняет ни направления, ни базы, он двигает
# НОЛЬ ДИСПАРИТЕТА. Слот ему нужен по той же причине, что и двум первым: акт без своего слота
# есть внешняя ручка, а не степень свободы — субстрат его совершает и не чувствует.
MOTOR_CHANNELS = ("steer", "throttle", "gaze", "sway", "verge")
MOTOR_DIM = len(MOTOR_CHANNELS)


class MotorPhaseAdapter:
    """A command vector ∈ [−1, 1]^N → (N,) phases ∈ [0, 2π). Each DOF's value IS its phase (−1→0,
    neutral 0→π, +1→2π), so the act sits in the field like any sensory modality — the substrate's own
    command becomes something the cortex can bind to its outcome."""

    def __init__(self, n_channels: int = MOTOR_DIM):
        self.n_channels = int(n_channels)

    def encode(self, command) -> np.ndarray:
        """(n_channels,) phases for a command ∈ [−1,1]^N. Short/absent → padded with neutral 0 (→ π)."""
        c = np.asarray(command, dtype=float).ravel()
        if c.size < self.n_channels:
            c = np.concatenate([c, np.zeros(self.n_channels - c.size)])
        c = np.clip(c[:self.n_channels], -1.0, 1.0)
        return ((c + 1.0) * np.pi) % (2 * np.pi)     # [−1, 1] → [0, 2π]
