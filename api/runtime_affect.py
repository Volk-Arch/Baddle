"""Felt/affect organ — the substrate's felt MOMENT and its re-evocation
(AffectMixin, extracted verbatim from the Runtime god-object).

- `_state_phase_signature` / `_felt_context` — the felt moment as a phase
  address / snapshot stamp («как/когда я это пережил»).
- `_evoked_affect` — emotion RE-EVOKED by resonance with felt-bound memories
  (divisive normalization; «прожитое» arc, f2e45f6).
- `_daydream_drift` — wave-only default-mode wander (reinstatement).

Composed back via `class Runtime(AffectMixin, ...)`. Only self.* + in-method
imports — no module-level deps beyond the gain constant below.
"""
from __future__ import annotations

# Daydream re-evocation gain — a RECALLED feeling is fainter than a LIVED one.
# The wave-only daydream (_daydream_drift) re-evokes a surfaced memory's mood at
# this fraction of its stored valence, so wandering colours the mood without
# re-living each memory at full force (rumination would otherwise run the mood
# away). «The echo, not the event.»
_DAYDREAM_AFFECT_GAIN = 0.35


class AffectMixin:
    def _state_phase_signature(self) -> "np.ndarray":
        """The substrate's felt MOMENT as PHASES — body rhythm ⊕ affect, so
        state-resonance recall uses native `phase_proximity` («what surfaced when
        I felt like NOW»). body[0..2] are oscillator phases; the felt-sense
        (aux = valence/agency/burnout) plus arousal (chem[2]) are the slow affect,
        each mapped to [0,2π]. 7-d — the WHOLE felt-sense is now part of the recall
        address, so «when I felt like this» includes how depleted / in-control I
        felt, not just valence. Same space store↔query (both call this)."""
        import numpy as _np
        from core.self_signature import affect_phase
        st = self.loop.state
        body = _np.asarray(st.body, dtype=float)[:3]
        # affect = valence/arousal/agency/burnout as phases (shared with the
        # self-signature — one mapping, one phase space).
        return _np.concatenate([body, affect_phase(st.chem, st.aux)]) % (2 * _np.pi)

    def _felt_context(self) -> dict:
        """The substrate's felt MOMENT as snapshot context — chem + valence +
        state_phases («как/когда я это пережил»). Bound to a phase_memory snap so
        recall can tell a LIVED/felt trace from decontextualised info. ONE stamp,
        shared by chat ingest (process.chat.ingest_text_to_wave) and book ingest —
        both mark the moment identically. Empty dict on failure (snap still stores)."""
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
        """Emotion RE-EVOKED by resonance (limbic association) — NOT computed. The
        content resonates (circular_similarity) with the substrate's felt-bound
        memories and re-awakens THEIR stored affect: «огонь, крик» resonant with a
        lived fear re-fires the fear; «стол, ваза» resonant with nothing charged →
        flat. Resonance-weighted, kept to substrate-relative outliers
        (adaptive_resonance_threshold). Returns (valence, intensity) — (0, 0) when
        nothing charged resonates (cold / neutral → honestly flat). Pure wave, no LLM.

        Bootstrap-honest: the substrate feels content only through what it has LIVED;
        a substrate with no charged memories stays flat (can't feel what it never felt)."""
        import numpy as _np
        from core.phase_memory import circular_similarity
        mem = getattr(self.substrate, "phase_memory", None)
        if mem is None or len(mem) < 1:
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
        # CONTRAST against the background resonance: a memory contributes in
        # proportion to how much it stands out above the mean hum (center-surround /
        # lateral inhibition). Soft, not a hard mean+kσ cutoff — that catches a strong
        # match but drops a milder one; graded excess catches both, while a neutral
        # fragment (closest to the mundane bulk → valence ~0) stays flat. Substrate-
        # relative, works from few memories up.
        # Divisive normalization (canonical neural computation): each memory's pull =
        # its excess over the background hum, normalized by the total. A charged
        # fragment re-fires the resonant charge; a neutral one (closest to the mundane
        # bulk → valence ~0) stays ~flat (a faint spurious match leaks weakly, but at
        # low intensity = «barely felt»). Substrate-relative, works from few memories up.
        excess = _np.maximum(0.0, s - float(s.mean()))
        tot = float(excess.sum())
        if tot <= 0:
            return 0.0, 0.0
        evoked_valence = float((excess * v).sum() / tot)
        evoked_intensity = float((excess * _np.abs(v)).sum() / tot)   # charged ∈ [0,1]
        return evoked_valence, max(0.0, min(1.0, evoked_intensity))

    def _daydream_drift(self, emission: dict) -> None:
        """Wave-only daydream — a surfaced memory REINSTATES itself so the next
        spontaneous recall (~2s) surfaces a NEIGHBOUR. The associative walk is
        not an engine: it emerges from the per-tick recall that already runs,
        once a memory is allowed to pull the state toward its own signature
        (hippocampal replay reinstatement, no LLM).

        Both channels, like a real default-mode wander:
          - felt — slerp body toward the memory's rhythm + re-evoke its mood, so
            the walk drifts by FEELING (mood-congruent association).
          - semantic — re-hear the recalled text into the cortical phonemic slot
            (same path as chat text); the cortex resonates with the topic and
            the cortex→body tone loop carries it into the next felt signature, so
            the walk drifts by MEANING too (физика→физика).

        Pull strength ∝ how sharply the memory resonated (z) × ACh plasticity —
        a vivid memory in a learning-open state reinstates harder, a faint one
        barely moves the state. Caller gates this to rest (no mid-dialogue hijack)
        and the walk self-terminates when nothing resonates sharply enough
        (spontaneous_recall returns None → no drift → the state stops moving)."""
        import numpy as _np
        # ── felt channel ──
        sp = emission.get("state_phases")
        if sp:
            target = _np.asarray(sp, dtype=float)
            body = _np.asarray(self.loop.state.body, dtype=float)
            n = min(3, target.shape[0], body.shape[0])
            if n > 0:
                z = float(emission.get("z", 0.0))
                ach = float(self.loop.state.chem[3])     # plasticity gate (Hasselmo)
                blend = max(0.0, min(0.3, 0.06 * z * ach))
                tx = (1 - blend) * _np.cos(body[:n]) + blend * _np.cos(target[:n])
                ty = (1 - blend) * _np.sin(body[:n]) + blend * _np.sin(target[:n])
                body[:n] = _np.arctan2(ty, tx) % (2 * _np.pi)
                self.loop.state.body = body
        val = emission.get("valence")
        if val is not None:
            # A RECALLED feeling is FAINTER than a LIVED one — re-evoke at reduced
            # gain so wandering only COLOURS the mood; at full force a walk through
            # charged memories re-lives each one and the mood runs away (rumination
            # → «выгорание» from mere wandering). ~⅓ of lived = «the echo, not the
            # event»; the felt-update decay then settles it to a gentle equilibrium.
            self.loop._pending_felt_valence = _DAYDREAM_AFFECT_GAIN * float(val)
        # ── semantic / causal channel ──
        text = emission.get("text") or ""
        if text:
            drift_text = text
            # CAUSAL wander (belief_core world-model): the surfaced thought PREDICTS its effect, and the
            # walk drifts toward what FOLLOWS from it («раз эта мысль — то к этой») — reasoning ALONG the
            # causal chain, not only associating by feeling/meaning. Falls back to the thought itself when
            # the wave has no learned effect (plain semantic re-hear). A DMN that reasons, not just drifts.
            try:
                bc = getattr(self.substrate, "belief_core", None)
                if bc is not None:
                    import numpy as _np
                    emb = _np.asarray(self.text_encoder.encode(text), dtype=float)
                    from process.open_question import _load_belief_window
                    _load_belief_window(self, emb)
                    if bc.n_nodes >= 2:
                        nxt, ov = bc.predict(bc._project(emb))
                        if nxt is not None and float(ov) > 0.5:
                            eff = self.graph.get_node(int(nxt))
                            if eff and eff.text:
                                drift_text = eff.text     # follow the causal chain to the effect
            except Exception:
                pass
            ph = self._cortical_text_adapter.encode(drift_text)
            self._set_cortical_input_slot(*self.CORTICAL_PHONEMIC_SLOTS, ph)
