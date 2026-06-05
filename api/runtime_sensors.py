"""Sensor input adapters (live text, heard audio, HRV) вЂ” extracted from Runtime."""
from __future__ import annotations


class SensorsMixin:
    def feed_live_text(self, buffer: str) -> dict:
        """Live-typing presence signal — flag + activity mark only.

        In the phonemic-channel layout the cortical input is written ONLY on
        commit (Enter): substrate hears the message as a single audio-like
        event, the way ears do, not letter-by-letter. Live typing still
        registers PRESENCE — typing cadence flows separately into body[2] via
        the typing_phase adapter (POST /api/sensor/keystroke) — and gates
        cortical-tone coupling on a real user being there. Backspace / edits
        don't have to self-correct anymore because nothing is being written
        к cortical slots from the buffer.
        """
        text = (buffer or "").strip()
        if not text:
            self._live_typing_active = False
            self._last_cortical_tone = None
            return {"ok": True, "cleared": True}
        self._live_typing_active = True   # tick pre-tunes the cone while typing
        self._mark_user_activity()        # typing = presence (gates DMN + tone)
        return {"ok": True}

    def _prosodic_arousal(self, wf: "np.ndarray") -> float:
        """Heard PROSODY → arousal (NOT valence). Real voice carries arousal in its
        ENVELOPE DYNAMICS — agitated/exclamatory speech swings loud↔soft fast, calm
        speech is steady. Coefficient of variation of short-frame energy = gain-
        INVARIANT (a ratio, blind to mic volume). Subcortical, pre-semantic (the
        startle path). READ text can't have this (flat TTS carries no prosody) — this
        is the heard-audio channel. Returns ∈ [0,1]; 0 on silence / too-short."""
        import numpy as _np
        x = _np.asarray(wf, dtype=float).reshape(-1)
        F = 512                                       # ~23 ms at 22050 Hz
        n = x.size // F
        if n < 2:
            return 0.0
        frames = x[:n * F].reshape(n, F)
        rms = _np.sqrt((frames * frames).mean(axis=1) + 1e-12)
        mean = float(rms.mean())
        if mean < 1e-5:                               # silence
            return 0.0
        return max(0.0, min(1.0, float(rms.std()) / mean))   # gain-invariant dynamism

    def feed_audio(
        self, waveform: "np.ndarray",
        store_memory: bool = False, streaming: bool = False,
    ) -> dict:
        """Audio path — the substrate HEARS a sound. Perception (the cochlear
        phonemic cortical slot, shared with text) + presence; REMEMBERING it is the
        sound-memory organ — this delegates to `self.sound_memory`
        (process/sound_memory.py), which holds the whole hear → remember → recognise
        flow. One place, one flow.

        - default — perceive only (the mic feeding the cortex, nothing stored).
        - store_memory=True — a whole CLIP is one event; remember it (/api/sensor/audio).
        - streaming=True — the live mic's overlapping frames are segmented into
          events and remembered on each offset (/ws/audio). A frame is not a memory.
        """
        import numpy as _np
        wf = _np.asarray(waveform)
        # Presence — voice IS presence (parity with typing); the mic is a
        # user-stimulated input path `_apply_cortical_tone` honours.
        try:
            self._last_audio_ts = float(self.loop.ts)
            self._mark_user_activity()
        except Exception:
            pass
        stored = False
        try:
            if streaming or store_memory:
                stored = self.sound_memory.hear(wf, streaming=streaming)
            else:
                self.sound_memory.perceive(wf)   # perceive only — no memory
        except Exception:
            stored = False
        # Heard PROSODY → arousal (NOT valence): real voice carries arousal in its
        # envelope dynamics (gain-invariant). This is the heard-audio channel read
        # text lacks (flat TTS) — subcortical, pre-semantic. Drives NE/ACh (same
        # arousal_offsets the appraisal uses) so the heard moment felt-binds aroused;
        # valence still comes from meaning/resonance, never from prosody.
        try:
            ar = self._prosodic_arousal(wf)
            if ar > 0.0:
                from core.appraisal import arousal_offsets
                ne, ach = arousal_offsets(ar)
                stA = self.loop.state
                stA.chem[2] = float(_np.clip(stA.chem[2] + ne, 0.05, 1.45))
                stA.chem[3] = float(_np.clip(stA.chem[3] + ach, 0.05, 1.45))
                self.loop._pending_felt_thaw = float(ach)
        except Exception:
            pass
        start, end = self.CORTICAL_PHONEMIC_SLOTS
        return {"slot_start": start, "slot_end": end, "stored_memory": stored}

    def _latest_hrv(self) -> dict:
        """Most recent HRV snapshot metrics (coherence / rmssd / stress).

        HRVSimulator / Polar push `hrv_snapshot` readings к the sensor
        stream; this surfaces the latest one as a runtime observable.
        Returns {} when no HRV snapshot has arrived yet.
        """
        snapshots = self.sensor_stream.recent(kinds={"hrv_snapshot"})
        return dict(snapshots[-1].metrics) if snapshots else {}

    def _latest_rr_buffer(self) -> list:
        """Raw RR intervals (ms) — the human's heart signal for the resonance
        analyzer. Prefers a connected Polar adapter; falls back to the HRV
        simulator buffer (the H10-free test driver)."""
        adapter = getattr(self, "_polar_adapter", None)
        if adapter is not None and getattr(adapter, "is_connected", False):
            buf = adapter.rr_buffer
            if buf:
                return list(buf)
        return list(getattr(self.hrv_sim, "_rr_buffer", []))

    def _maybe_feed_hrv_surprise(self) -> None:
        """Fold a fresh HRV snapshot into the time-of-day baseline tracker.

        Fed once per snapshot (guarded by ts) — feeding every tick would
        over-weight the EMA. Failures isolated — never break the tick chain.
        """
        try:
            snapshots = self.sensor_stream.recent(kinds={"hrv_snapshot"})
            if not snapshots:
                return
            latest = snapshots[-1]
            if latest.ts <= self._last_hrv_snapshot_ts:
                return
            self._last_hrv_snapshot_ts = latest.ts
            coherence = latest.metrics.get("hrv_coherence")
            if coherence is not None:
                self.hrv_surprise_tracker.feed(
                    float(coherence), self._current_hour(),
                )
        except Exception:
            pass

