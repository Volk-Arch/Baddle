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
        from core.phase_memory import circular_similarity
        mem = self.substrate.phase_memory
        if len(mem) < 1:
            return 0.0
        tp = _np.asarray(text_phases, dtype=float)
        sims: list[float] = []
        vals: list[float] = []
        for snap in mem._snapshots:
            v = (snap.context or {}).get("valence")
            if v is None:                      # only felt-bound memories carry affect
                continue
            sp = _np.asarray(snap.phases, dtype=float)
            if sp.shape != tp.shape:
                continue
            sims.append(circular_similarity(tp, sp))
            vals.append(float(v))
        if not sims:
            return 0.0
        s = _np.asarray(sims)
        excess = _np.maximum(0.0, s - float(s.mean()))
        tot = float(excess.sum())
        if tot <= 0:
            return 0.0
        return max(0.0, min(1.0, float((excess * _np.abs(_np.asarray(vals))).sum() / tot)))
