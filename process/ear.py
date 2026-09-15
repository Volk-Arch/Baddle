"""УХО — ОРГАН СЛУХА ЦЕЛИКОМ: слышимое ⊕ радио ⊕ свой голос ⊕ чей голос ⊕ книга, входящая речью.

⊙ Здесь нет ни одного нового механизма: всё перенесено из `api/runtime_sensors` как есть. Смысл
переноса один — орган держит СВОЁ состояние (портрет своего голоса, профили говорящих, когда
последний раз звучало, кормит ли себя радио), а не раскладывает его по рантайму, где его нельзя
отличить от чужого. Восприятие звука как эпизода — по-прежнему `process/sound_memory`, слова — ухо
(`process/hearing`); здесь их встреча.
"""
from __future__ import annotations

from utils.swallow import swallowed


class Ear:
    """Слух одного дома. Рантайм даёт кору, химию и рот; ухо — всё остальное."""

    def __init__(self, rt):
        self.rt = rt
        self._radio_feed = None
        self._radio_error: "str | None" = None
        # чей голос — профили людей по тембру (core/voice_identity): портрет ⊕ сколько раз слышан ⊕ ПРОЖИТАЯ близость
        #   голоса к своему портрету (`Lived`, хвост снизу): свой — в своей ширине, чужой — из ряда вон ниже её.
        #   ⊗ 09-16: EMA незнакомости с α 0.5 и два бара 0.15/0.30 «из головы» сняты — ширину даёт орган сам.
        self._identity_profiles: list[dict] = []
        self._active_profile: "int | None" = None
        self._last_voice_identity: "dict | None" = None
        from process.hearing import LearnedHearing
        self._hearing = LearnedHearing(succession=rt._word_after)   # ухо есть с рождения: текст читается им, рот учит его
        self._speaking_until: float = 0.0
        self._own_voice_sig = None
        self._own_voice_n: float = 0.0
        self._own_prox = self._prox_lived()       # как близок мой собственный голос к своему же портрету — эхо в этой ширине

    @staticmethod
    def _prox_lived():
        """Прожитая близость голоса к портрету: окно 64 говорений, зрелость с четырёх, хвост снизу."""
        from core.primitives import Lived
        return Lived(64, 4, 2.0, robust=True, lower=True)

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
        """Audio path — the substrate HEARS a sound: prosody ⊕ whose voice ⊕ the listening turn.
        REMEMBERING it is the sound-memory organ — this delegates to `self.rt.sound_memory`
        (process/sound_memory.py), which holds the whole hear → remember → recognise
        flow. One place, one flow.

        - default — prosody and the turn only, nothing stored.
        - store_memory=True — a whole CLIP is one event; remember it (radio, probes).
        - streaming=True — the live mic's overlapping frames are segmented into
          events and remembered on each offset (/ws/audio). A frame is not a memory.
        """
        import numpy as _np
        rt = self.rt
        wf = _np.asarray(waveform)
        # Self-recognition (biological) — baddle HEARS its own voice (the cochlea
        # perceives it below, the way the brain hears its own inner voice) but
        # recognises «это я» and doesn't REACT to it as if a person spoke. Efference
        # copy — it knows when IT is speaking, because it triggered Piper — is the
        # reliable signal; the learned voice portrait catches a reverb tail. This
        # replaces the old ear-muting echo gate: the ear stays OPEN, only the reaction
        # (turn, identity, startle, sound-memory) is withheld for own voice.
        is_self = self._is_own_voice(wf)
        # Remembering the sound as an episode + reading the speaker identity is only for a
        # real OTHER (`react=not is_self`): you don't store your own voice as an external sound
        # or read it as a person. _hear_voice runs inside hear()'s _remember (react-gated).
        # ⊙ СЛОВА ЗВУЧАЩЕГО — НА КОНЦЕ ЗВУКОВОГО СОБЫТИЯ (09-15): событие режет прожитый фон комнаты (`SoundMemory._segment`),
        #   и слова, прозвучавшие в нём, толкают поле речью (`_hear_words`). ⊗ Прежде — ход слушания (`listen_reply`):
        #   звучащие куски копились до 1.6 с тишины, и слова слышались одним ходом внутри такта мысли.
        event, stored = None, False
        try:
            if streaming or store_memory:
                event, stored = rt.sound_memory.hear(wf, streaming=streaming, react=not is_self)
        except Exception:
            swallowed()
        if event is not None:
            self._hear_words(event)
        # Heard PROSODY → arousal (NOT valence): a real voice carries arousal in its
        # envelope dynamics (gain-invariant) — subcortical, pre-semantic. Only an
        # OTHER's voice startles; my own doesn't. Drives NE/ACh; valence still comes
        # from meaning/resonance, never from prosody.
        if not is_self:
            try:
                ar = self._prosodic_arousal(wf)
                if ar > 0.0:
                    from core.appraisal import arouse
                    with rt._core:                   # химию пишет и миг мысли (09-15)
                        _ne, ach = arouse(rt.loop.state.chem, ar)
                        rt.loop._pending_felt_thaw = float(ach)
            except Exception:
                swallowed()
        return {"stored_memory": stored, "is_self": bool(is_self)}

    def _hear_words(self, wf) -> None:
        """СЛОВА ЗВУКОВОГО СОБЫТИЯ — В ПОЛЕ РЕЧЬЮ: ухо слышит в нём, что умеет само, учитель — остальное
        (`LearnedHearing.listen`); услышанное толкает поле тем же путём, что набранный текст (`read_into_field`), и
        ложится репликой в ленту. Ответа ухо не ждёт и не зовёт: слова толкают бой мысли, осевший бой озвучивает рот
        (09-15, Игорь: «внешний вход просто толкает поле»). Не голос (свист, шум) — слов нет."""
        from core.voice_identity import is_voiced
        if not is_voiced(wf):
            return
        heard = self._hearing.listen(wf, speaker=self._active_profile)["text"]
        if not heard:
            return
        from process.chat import read_into_field
        read_into_field(self.rt, heard, source="user_message")
        self.rt._record_turn("user", heard, via="voice")

    # ── radio — a live sound source the substrate can feed itself ──────────────
    def tune_radio(self, source, loop: bool = True,
                   duration_s: "float | None" = None) -> "object | None":
        """Tune the ear to a LIVE stream — a clean digital feed at real-time pace, the difference
        from the mic being that the substrate can turn it on ITSELF (no human playing sound aloud).
        `source`: a file path (WAV via stdlib, mp3/aac via soundfile) or a mono waveform already at
        the cochlear sr. Replaces any current feed; perception is the existing sound_memory organ."""
        import numpy as _np
        self.stop_radio()
        from process.radio import RadioFeed, load_audio
        try:
            samples = (load_audio(source) if isinstance(source, str)
                       else _np.asarray(source, dtype=_np.float32))
        except Exception as e:
            self._radio_error = f"{type(e).__name__}: {e}"
            return None
        self._radio_error = None
        feed = RadioFeed(self.rt, samples, loop=loop, duration_s=duration_s)
        self._radio_feed = feed
        feed.start()
        return feed

    def stop_radio(self) -> None:
        """Silence the radio (hand the ear back). Idempotent."""
        feed = self._radio_feed
        if feed is not None:
            try:
                feed.stop()
            except Exception:
                swallowed()
            self._radio_feed = None

    def _mark_speaking(self, duration_s: float) -> None:
        """baddle started speaking — Piper playback of ~duration_s. Gate the mic for
        that long plus a reverb tail so it never hears its own voice (echo)."""
        import time
        self._speaking_until = time.time() + max(0.0, float(duration_s)) + 0.6

    def _is_speaking(self) -> bool:
        """Is baddle's own voice currently sounding (so mic input would be echo)?"""
        import time
        return time.time() < float(self._speaking_until)

    def _is_own_voice(self, wf) -> bool:
        """Is this baddle's OWN voice — so it shouldn't REACT as if a person spoke
        («это я»)? Efference copy — it knows when IT is speaking (it triggered Piper,
        plus a reverb tail) — is the reliable real-time signal. The learned voice
        portrait (`_own_voice_sig`, built from Piper output) is the backstop for an echo
        that lingers past the tail. Biological: the brain hears its own voice but knows
        it's self — it doesn't mute the ear, it just doesn't answer itself."""
        if self._is_speaking():                  # efference: I'm speaking right now
            return True
        own = self._own_voice_sig
        if own is not None and self._own_prox.lived:
            import numpy as _np
            try:
                from core.voice_identity import is_voiced, voice_features, voice_proximity
                w = _np.asarray(wf, dtype=float)
                if is_voiced(w) and not self._own_prox.out_of_ordinary(
                        voice_proximity(own, voice_features(self.rt._cochlear_adapter, w))):
                    return True                  # as close to my portrait as my own voice usually is = echo
            except Exception:
                swallowed()
        return False

    def _note_own_voice(self, wf) -> None:
        """Build baddle's portrait of its OWN voice — accumulate the LTAS of its Piper
        output so it can recognise itself («строишь свой портрет голоса и игнорируешь
        его»). Same signature the identity channel uses, kept separately."""
        import numpy as _np
        try:
            from core.voice_identity import is_voiced, update_signature, voice_features, voice_proximity
            wf = _np.asarray(wf, dtype=float)
            if not is_voiced(wf):
                return
            feat = voice_features(self.rt._cochlear_adapter, wf)
            if self._own_voice_sig is not None and self._own_voice_sig.size:
                self._own_prox.add(voice_proximity(self._own_voice_sig, feat))   # read before write — how close I am to me
            sig, n = update_signature(
                self._own_voice_sig if self._own_voice_sig is not None else _np.array([]),
                float(self._own_voice_n), feat)
            self._own_voice_sig, self._own_voice_n = sig, n
        except Exception:
            swallowed()

    # ── связка: профили, свой голос ───────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "profiles": [{"voice_sig": [float(x) for x in p["voice_sig"]], "voice_n": float(p["voice_n"]),
                          "prox": p["prox"].to_list()} for p in self._identity_profiles],
            "active": self._active_profile,
            "own": {"sig": (None if self._own_voice_sig is None else [float(x) for x in self._own_voice_sig]),
                    "n": float(self._own_voice_n), "prox": self._own_prox.to_list()},
        }

    def load_dict(self, d: dict) -> None:
        import numpy as _np
        profs = []
        for p in d["profiles"]:
            lv = self._prox_lived()
            lv.restore(p["prox"])
            profs.append({"voice_sig": _np.asarray(p["voice_sig"], dtype=float), "voice_n": float(p["voice_n"]), "prox": lv})
        self._identity_profiles = profs
        self._active_profile = d["active"]
        own = d["own"]
        self._own_voice_sig = None if own["sig"] is None else _np.asarray(own["sig"], dtype=float)
        self._own_voice_n = float(own["n"])
        self._own_prox = self._prox_lived()
        self._own_prox.restore(own["prox"])

    @property
    def hearing(self):
        """Ухо (`process/hearing`): слова своим резонансом, vosk — учитель, который отмирает. Есть с рождения
        (`Runtime.__init__`): текст читается им, рот учит его."""
        return self._hearing

    def _hear_voice(self, wf) -> None:
        """Speaker identity from a heard VOICE — «whose voice is this?», the heard twin
        of the typing-hand channel (core/voice_identity). Voice rides the SAME identity
        profiles as the hand: a profile = a person (hand ⊕ voice). A heard voice
        accumulates that person's LTAS signature and reads proximity — mirroring the
        text channel: a recognised voice (свой) warms the mood like a familiar sound, a
        stranger (чужой) raises form-surprise/unease. Gated to actual voiced speech
        (a whistle/noise is a sound_memory episode, not a person). Silent on
        non-voice / failure — the tick chain must not break."""
        import numpy as _np
        rt = self.rt
        try:
            from core.voice_identity import (
                is_voiced, update_signature, voice_features, voice_proximity,
            )
            wf = _np.asarray(wf, dtype=float)
            if not is_voiced(wf):
                return
            feat = voice_features(rt._cochlear_adapter, wf)
            profs = self._identity_profiles
            # (Own voice never reaches here: feed_audio only calls _hear_voice for a
            # real OTHER — `react=not is_self` — so a self-echo is recognised as «это я»
            # upstream, not stored as a person.)
            # Whose voice: the nearest KNOWN voice, else the active hand, else the first
            # voice births a person (cold-start — nothing to recognise yet).
            known = [(i, p) for i, p in enumerate(profs) if p["voice_n"] > 0]
            if known:
                idx = max(known, key=lambda ip: voice_proximity(ip[1]["voice_sig"], feat))[0]
            elif self._active_profile is not None and self._active_profile < len(profs):
                idx = self._active_profile
            elif profs:
                idx = 0
            else:
                profs.append({"voice_sig": feat.copy(), "voice_n": 1.0, "prox": self._prox_lived()})
                self._active_profile = 0
                self._last_voice_identity = {       # first voice — nothing to recognise yet
                    "familiar": False, "stranger": False, "proximity": 0.0,
                    "profile": 0, "n": 1, "cold": True}
                return                              # no event — cold birth isn't news
            p = profs[idx]
            prox = voice_proximity(p["voice_sig"], feat)   # read before write
            # свой — в прожитой ширине близости этого человека к своему портрету; чужой — из ряда вон ниже её;
            # пока ширины нет (мало говорений), ни то ни другое
            lv = p["prox"]
            stranger = bool(lv.lived and lv.out_of_ordinary(prox))
            familiar = bool(lv.lived and not stranger)
            lv.add(prox)
            sig, n = update_signature(p["voice_sig"], p["voice_n"], feat)
            p["voice_sig"], p["voice_n"] = sig, n
            # Felt, gentle: свой → warmth (recognition, like a fond familiar sound);
            # чужой → mild NE arousal (unease), the same currency the text stranger uses.
            if familiar:
                rt.loop._pending_felt_valence = float(
                    rt.loop._pending_felt_valence or 0.0) + 0.12 * prox
            elif stranger:
                from core.appraisal import arousal_offsets
                from core.state_vector import nudge
                nudge(rt.loop.state.chem, 2, arousal_offsets(0.3)[0])     # чужой — только NE, без гейта учёбы
            self._active_profile = idx
            self._last_voice_identity = {
                "familiar": familiar, "stranger": stranger,
                "proximity": round(float(prox), 3),
                "profile": int(idx), "n": int(p["voice_n"]),
            }
            # Only a recognition (свой) or a stranger (чужой) is news — the warm-up /
            # uncertain stream stays out of the event log (the telemetry-churn lesson).
            if familiar or stranger:
                rt._emit_event("voice_identity", dict(self._last_voice_identity))
        except Exception:
            swallowed()

    def ingest_book(self, text: str, source: str = "book", max_sentences: int = 500) -> int:
        """Книга входит тем же путём, что реплика: слово — узел, порядок — ребро, точка — разрыв
        (`process.chat.read_into_field`). Возвращает число прочитанных предложений."""
        from process.chat import read_into_field
        return int(read_into_field(self.rt, text, source=source, max_sentences=max_sentences)["sentences"])
