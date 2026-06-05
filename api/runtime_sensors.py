"""Sensor input adapters (live text, heard audio, HRV) + book ingestion -
input-family methods extracted from the Runtime god-object (SensorsMixin)."""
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

    def ingest_book(
        self, text: str, source: str = "book", max_sentences: int = 500,
        ticks_per_fragment: int = 1,
        hebbian_boost_lr: float = 0.005,
        node_type: str = "book_text",
    ) -> list[int]:
        """V1-style text↔wave ingestion. Each sentence is a phase rhythm
        presented к substrate alongside the current time wave.

        Pipeline per fragment:
          1. ActionGraph node с embedding (semantic memory / neocortex)
          2. PhaseTextAdapter: embedding → text_phases (semantic signature)
          2b. LIVE it emotionally — affect RE-EVOKED by resonance with the
             substrate's felt-bound memories (`_evoked_affect`): re-evoked VALENCE
             (signed) + INTENSITY (→ NE/ACh arousal via `_appraise_and_apply`).
             Charged content re-fires its charge, neutral stays flat — the «прожитое
             vs info» gradient, by recognition, no LLM, no flag.
          3. tick(ticks_per_fragment) — substrate responds + CONSUMES the pending
             felt, so the snapshot captures the felt response to this fragment.
          4. snapshot (text_phases, ts=loop.ts) → PhaseMemory, bound к sentence text
             + the felt MOMENT (`_felt_context`) — felt-bound iff it moved the
             substrate. Wave observer recall surfaces it; provenance reads the binding.
          5. Boosted Hebbian update — visible W + K changes during ingestion.

        Fragments end up with distinct phase patterns (different text → different
        adapter output) and distinct timestamps (each tick advances time wave) —
        Top resonance + W heatmap visibly change as content streams.

        Args:
            text: long-form input.
            source: tag for snapshot context.
            max_sentences: clamp on fragment count.
            ticks_per_fragment: substrate ticks between fragments (≥0). Default 1.
            hebbian_boost_lr: extra Hebbian learning rate applied per fragment
                (on top of the normal in-tick lr). 0 disables boost.
            node_type: graph node type for the fragments. Default "book_text" (a
                KNOWN fork-source). Pass `analogy.SELF_CORPUS_NODE_TYPE` for the
                substrate's own physics corpus → excluded from `find_tuning_forks`
                (no physics→physics bridging) but still in RAG.

        Returns new graph node ids.
        """
        import numpy as _np

        from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
        from process.book_ingest import split_sentences

        self._mark_origin("autonomous")
        sentences = split_sentences(text, max_sentences=max_sentences)
        if not sentences:
            return []

        # 8-d text encoding — wider semantic resolution than 3-d (raised от
        # body shape). 384-d → 8 phases via QR-orthonormal — Russian-Russian
        # poetry lines теперь различимы (раньше collapsed в 3-d cluster).
        adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
        new_ids: list[int] = []

        for idx, sentence in enumerate(sentences):
            # 1. Semantic memory node. node_type defaults to "book_text" (a KNOWN
            # fork-source); pass SELF_CORPUS_NODE_TYPE for the self-physics corpus so
            # is_known_node excludes it from the analogy forks (still RAG-retrievable).
            nid = self.text_encoder.to_graph_node(
                self.graph, sentence,
                node_type=node_type, topic="book", confidence=0.6,
                extras={
                    "source": source,
                    "sentence_idx": idx,
                    "char_count": len(sentence),
                },
            )
            new_ids.append(nid)

            # 2. Text → 8-d phase signature (semantic content, direct storage)
            text_phases = adapter.encode(sentence, self.text_encoder)
            text_phases = _np.asarray(text_phases, dtype=float) % (2 * _np.pi)

            # 2b. LIVE the fragment emotionally (Igor's «прожитое» = что тронуло).
            # Emotion is NOT computed — it is RE-EVOKED by resonance: the fragment
            # resonates with the substrate's felt-bound memories and re-awakens THEIR
            # affect (limbic association). «огонь, крик» resonant with a lived fear →
            # the fear re-fires → THIS fragment felt-binds with it; «стол, ваза»
            # resonant with nothing charged → flat. Pure wave, no LLM, no statistics.
            # The re-evoked INTENSITY drives arousal (via the appraisal's NE/ACh +
            # thaw, so the felt-sense opens to register it) + novelty drives DA, then
            # the re-evoked VALENCE overrides the appraisal's ΔF-valence — the felt
            # content IS the evoked emotion. Cold/neutral → flat, honestly.
            try:
                ev_val, ev_int = self._evoked_affect(text_phases)
                novelty = 0.0
                try:
                    _emb = self.graph.get_node(nid).embedding
                    if _emb is not None:
                        _hits = self.graph.retrieve_similar(
                            _emb, top_k=1, min_similarity=0.0, exclude_ids={nid})
                        novelty = max(0.0, min(
                            1.0, 1.0 - (float(_hits[0][1]) if _hits else 0.0)))
                except Exception:
                    novelty = 0.0
                self._appraise_and_apply(
                    ev_int, novelty, self._novelty_mean,
                    self._form_learnability(sentence))
                self.loop._pending_felt_valence = float(ev_val)
            except Exception:
                pass

            # 3. Substrate advances time (Hebbian, posteriors), NO body hijack —
            # also CONSUMES the pending felt (valence/thaw) the appraisal just set,
            # so the snap below captures the felt response to THIS fragment.
            if ticks_per_fragment > 0:
                try:
                    self.tick(ticks_per_fragment)
                except Exception:
                    pass

            # 4. Store text encoding directly как snapshot signature.
            # No body+timewaves mix — body остаётся physiology (breath/hr/typing),
            # text-bound retrieval works on pure text semantic similarity.
            try:
                self.substrate.phase_memory.add(
                    text_phases, ts=float(self.loop.ts),
                    context={
                        "text": sentence[:300],
                        "source": source,
                        "fragment_idx": idx,
                        "graph_node_id": nid,
                        # felt MOMENT of reading this fragment — present iff it moved
                        # the substrate (charged → strong, dry → flat). Recall reads
                        # this to tell «прожитое/тронуло» from decontextualised info.
                        **self._felt_context(),
                    },
                )
            except Exception:
                pass

            # 6. Boosted Hebbian — ingest event = stronger learning signal
            if hebbian_boost_lr > 0:
                units = self.loop.state.units
                unit_norm = float(_np.linalg.norm(units))
                if _np.isfinite(unit_norm) and unit_norm > 0:
                    self.substrate.couplings.hebbian_update(
                        units, lr=hebbian_boost_lr,
                    )
                    _np.clip(
                        self.substrate.couplings.w, -2.0, 2.0,
                        out=self.substrate.couplings.w,
                    )
                self.substrate.phase_dynamics.hebbian_update(
                    self.loop.state.body, lr=hebbian_boost_lr,
                )

            # V1-style streaming: push words к streaming adapter — substrate
            # will hear them one-by-one over subsequent consume_streaming() steps
            # (driven by background poll или explicit drain below).
            try:
                self.streaming_adapter.push_text(sentence)
            except Exception:
                pass

        # Ingest is autonomous overall; subsequent tick() calls may have shifted
        # origin — re-mark.
        self._mark_origin("autonomous")
        return new_ids
