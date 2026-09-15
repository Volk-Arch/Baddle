"""Felt/affect mixin of `Runtime`: the substrate's felt moment and its re-evocation.

- `_state_phase_signature` / `_felt_context` — the felt moment as a phase address / snapshot stamp.
- `_evoked_affect` — emotion re-evoked by resonance with felt-bound memories (divisive normalization).
"""
from __future__ import annotations

import numpy as np

from utils.swallow import swallowed


def affect_phase(chem: np.ndarray, aux: np.ndarray) -> np.ndarray:
    """The affective slice of the felt moment as phases [valence, arousal, agency, burnout] ∈ [0, 2π] —
    the non-cyclic part of `_state_phase_signature`. Body phases are excluded on purpose: an oscillator's
    phase is cyclic and has no characteristic position; the affect axes are slow values mapped to angles."""
    val = max(-1.0, min(1.0, float(aux[0])))
    aro = max(-1.0, min(1.0, (float(chem[2]) - 0.5) * 2.0))
    agency = max(-1.0, min(1.0, float(aux[1])))
    burnout = max(0.0, min(1.0, float(aux[2])))
    return np.array([(val + 1.0) * np.pi, (aro + 1.0) * np.pi, (agency + 1.0) * np.pi, burnout * 2.0 * np.pi])


class AffectMixin:
    def _state_phase_signature(self) -> "np.ndarray":
        """The felt moment as 7 phases for state-resonance recall (`phase_proximity`): body[0..2] oscillator
        phases ⊕ the slow affect (`affect_phase`: valence, arousal, agency, burnout mapped to [0, 2π]).
        Store and query both call this, so they share one space."""
        st = self.loop.state
        body = np.asarray(st.body, dtype=float)[:3]
        return np.concatenate([body, affect_phase(st.chem, st.aux)]) % (2 * np.pi)

    def _felt_context(self) -> dict:
        """The felt moment as snapshot context — chem + valence + state_phases — bound to a phase_memory snap so
        recall can tell a lived trace from decontextualised info. One stamp for every reading, chat and book alike
        (`process.chat.read_into_field`). Empty dict on failure (the snap still stores)."""
        try:
            st = self.loop.state
            return {
                "chem": [float(x) for x in st.chem],
                "valence": float(st.aux[0]),
                "state_phases": [float(p) for p in self._state_phase_signature()],
            }
        except Exception:
            return {}

    def _evoked_affect(self, text_phases: "np.ndarray") -> "tuple[float, float]":
        """Emotion re-evoked by resonance (limbic association), not computed: the content resonates
        (`circular_similarity`) with felt-bound memories and re-awakens their stored affect. Returns
        (valence, intensity ∈ [0, 1]); (0, 0) when nothing charged resonates — the substrate feels content only
        through what it has lived. Pure wave, no LLM."""
        import numpy as _np
        from core.phase_memory import circular_similarity
        mem = self.substrate.phase_memory
        if len(mem) < 1:
            return 0.0, 0.0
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
            return 0.0, 0.0
        s = _np.asarray(sims)
        v = _np.asarray(vals)
        # Divisive normalization against the background hum (lateral inhibition): each memory pulls by its excess
        # over the mean resonance, normalized by the total. Graded, not a mean+kσ cutoff — a milder match still
        # counts, while a neutral fragment (nearest the mundane bulk, valence ~0) stays flat.
        excess = _np.maximum(0.0, s - float(s.mean()))
        tot = float(excess.sum())
        if tot <= 0:
            return 0.0, 0.0
        evoked_valence = float((excess * v).sum() / tot)
        evoked_intensity = float((excess * _np.abs(v)).sum() / tot)   # charged ∈ [0,1]
        return evoked_valence, max(0.0, min(1.0, evoked_intensity))
