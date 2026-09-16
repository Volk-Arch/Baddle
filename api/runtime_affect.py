"""The felt moment of `Runtime` (`AffectMixin`): the stamp a memory is laid with, and how strongly a resonance
re-awakens what was felt (`_evoked_affect`)."""
from __future__ import annotations


class AffectMixin:
    def _felt_context(self) -> dict:
        """The felt moment as snapshot context — the valence it was lived in; recall reads it back (the charge a
        resonance re-awakens, the recall line's felt tag)."""
        return {"valence": float(self.loop.state.valence)}

    def _evoked_affect(self, text_phases) -> float:
        """How strongly the content re-awakens felt-bound memories ∈ [0, 1] (limbic association, not computed): it
        resonates (`circular_similarity`) with them, and each memory pulls by its excess over the mean resonance,
        normalized by the total (lateral inhibition) — graded, not a mean+kσ cutoff, so a neutral fragment near the
        mundane bulk stays flat. 0 when nothing charged resonates. Pure wave, no LLM."""
        import numpy as _np
        mem = self.substrate.phase_memory
        # одно чтение вместилища: своей формы ⊕ только чувственные (valence) — остальное дом не спрашивает
        snaps, s = mem.resonance(text_phases, keep=lambda sn: (sn.context or {}).get("valence") is not None)
        if not snaps:
            return 0.0
        vals = [float((sn.context or {})["valence"]) for sn in snaps]
        excess = _np.maximum(0.0, s - float(s.mean()))
        tot = float(excess.sum())
        if tot <= 0:
            return 0.0
        return max(0.0, min(1.0, float((excess * _np.abs(_np.asarray(vals))).sum() / tot)))
