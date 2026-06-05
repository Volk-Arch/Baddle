"""Recall / cross-subsystem resonance queries - extracted from Runtime (RecallMixin)."""
from __future__ import annotations


class RecallMixin:
    def find_resonant(
        self,
        query_text: str | None = None,
        probe_phases: "np.ndarray | None" = None,
        top_k: int = 10,
        sources: list[str] | None = None,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """Cross-subsystem phase coherence query.

        If `probe_phases` provided — use directly. Else если `query_text`
        provided — encode → 21-d phonemic phases via PhoneticTextAdapter (text
        → IPA → cochlear). Otherwise fall back к current substrate's 5-d felt
        signature (`_current_phase_signature` → `_state_phase_signature`).

        Returns ranked list with cross-source items per WaveBridge contract.
        WaveBridge filters sources by matching shape — a probe matches only
        sources registered at the same dimension.
        """
        import numpy as _np
        if probe_phases is not None:
            probe = _np.asarray(probe_phases, dtype=float)
        elif query_text is not None and query_text.strip():
            try:
                # PhoneticTextAdapter.encode signature: (text,). text → IPA →
                # pseudo-audio → cochlear → 21-d phases. Same shape as the
                # cortical_resonator's phonemic slot so the probe can be
                # compared apples-to-apples с stored phase signatures.
                probe = self._cortical_text_adapter.encode(query_text)
            except Exception:
                probe = self._current_phase_signature()
        else:
            probe = self._current_phase_signature()
        return self.wave_bridge.find_resonant(
            probe_phases=probe, sources=sources, top_k=top_k,
            min_similarity=min_similarity,
        )

    def recall_audio(
        self,
        waveform: "np.ndarray",
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """Audio→audio recall — the past sounds a heard one resembles, with their
        felt context. Delegates to the sound-memory organ (process/sound_memory)."""
        return self.sound_memory.recall(
            waveform, top_k=top_k, min_similarity=min_similarity)

    def resonant_at_time(
        self,
        week_offset_seconds: float | None = None,
        top_k: int = 10,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """Time-keyed recall (Phase 3g) — graph nodes created at a similar
        point in the circadian / weekly cycles. Useful for «оценка
        динамики» — what was the substrate doing at this time-of-day
        before. `week_offset_seconds` None → the current moment.

        Probes the WaveBridge `timewaves` source with a 3-d timewave
        signature (weighted phase_proximity, NOT circular_similarity).
        """
        from core.timewaves import TimeWaves, week_seconds_from_iso
        if week_offset_seconds is None:
            import datetime as _dt
            week_offset_seconds = week_seconds_from_iso(
                _dt.datetime.now(_dt.timezone.utc).isoformat()
            ) or 0.0
        probe = TimeWaves.phases_at(week_offset_seconds)
        return self.wave_bridge.find_resonant(
            probe_phases=probe, sources=["timewaves"],
            top_k=top_k, min_similarity=min_similarity,
        )

