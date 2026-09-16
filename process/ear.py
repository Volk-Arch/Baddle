"""Ухо — орган слуха: слышимое ⊕ радио ⊕ свой голос ⊕ чей голос ⊕ книга, входящая речью.

Держит своё состояние (портрет своего голоса, профили говорящих, радио). Звук как эпизод —
`process/sound_memory`, слова — `process/hearing`; здесь их встреча.
"""
from __future__ import annotations

from utils.swallow import swallowed


class Ear:
    """Слух одного дома; химию, память звука и рот даёт рантайм."""

    def __init__(self, rt):
        self.rt = rt
        self._radio_feed = None
        self._radio_error: "str | None" = None
        # чей голос — профили по тембру (core/voice_identity): портрет ⊕ сколько раз слышан ⊕ прожитая близость
        #   голоса к портрету (`Lived`, хвост снизу): свой — в своей ширине, чужой — из ряда вон ниже её
        self._identity_profiles: list[dict] = []
        self._active_profile: "int | None" = None
        from process.hearing import LearnedHearing
        self._hearing = LearnedHearing(succession=rt._word_after)   # ухо есть с рождения: текст читается им, рот учит его
        self._speaking_until: float = 0.0
        self._own_voice_sig = None
        self._own_voice_n: float = 0.0
        self._own_prox = self._prox_lived()       # как близок мой собственный голос к своему же портрету — эхо в этой ширине

    @staticmethod
    def _prox_lived():
        """Прожитая близость голоса к портрету: окно 64 говорений (единица — говорения, часы — их счёт `voice_n`),
        зрелость с четырёх, хвост снизу."""
        from core.primitives import Lived
        return Lived(64.0, 4, 2.0, robust=True, lower=True)

    def _prosodic_arousal(self, wf: "np.ndarray") -> float:
        """Heard prosody → arousal (not valence): coefficient of variation of short-frame RMS — agitated speech
        swings loud↔soft, calm speech is steady; a ratio, so blind to mic gain. ∈ [0, 1]; 0 on silence or < 2 frames.
        Спрашивается у СОБЫТИЯ: на куске транспорта кадров не набирается, и размах говорит о нарезке, а не о речи."""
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
        """Ухо слышит звук. Кусок транспорта звуком ещё не является: он идёт сегментатору, а всё остальное —
        просодия, чей это голос, слова, эпизод — случается ОДИН раз, на завершённом событии.

        - `store_memory=True` — весь клип есть одно событие (радио, пробы);
        - `streaming=True` — живые куски режутся событиями (`/ws/audio`, `process/radio`).

        ⊗ Прежде просодия и проверка своего голоса считались на КАЖДОМ куске: у радио (512 сэмплов) просодия всегда
        выходила нулём — один кадр, — а на речи в микрофон норадреналин держался у потолка, +0.067 за кусок против
        расслабления 0.125/с. Событие — то, что прозвучало; кусок — то, как оно доехало."""
        import numpy as _np
        rt = self.rt
        event = None
        try:
            event = rt.sound_memory.segment(_np.asarray(waveform), streaming=streaming) \
                if (streaming or store_memory) else None
        except Exception:
            swallowed()
        if event is None:
            return {"stored_memory": False, "is_self": False}
        # один проход улитки на событие — им читают и отпечаток, и голос, и слова
        heard = rt._cochlear_adapter.hear(event)
        # ухо остаётся открытым своему голосу; удерживается только ответ на него (память, личность, испуг)
        if self._is_own_voice(event, heard):
            return {"stored_memory": False, "is_self": True}
        stored = False
        try:
            stored = rt.sound_memory.remember(event, heard)
        except Exception:
            swallowed()
        self._hear_words(event)
        # просодия события двигает NE/ACh, но никогда не валентность
        try:
            ar = self._prosodic_arousal(event)
            if ar > 0.0:
                from core.appraisal import arouse
                with rt._core:                   # химию пишет и миг мысли
                    arouse(rt.loop.state.chem, ar)
        except Exception:
            swallowed()
        return {"stored_memory": bool(stored), "is_self": False}

    def _hear_words(self, wf) -> None:
        """Слова звукового события — в поле речью: ухо слышит, что умеет само, учитель — остальное
        (`LearnedHearing.listen`); услышанное толкает поле тем же путём, что набранный текст (`read_into_field`),
        и ложится репликой в ленту. Ответа ухо не зовёт. Не голос (свист, шум) — слов нет."""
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
        """Tune the ear to a live stream at real-time pace — a source the substrate can turn on itself.
        `source`: a file path (WAV via stdlib, mp3/aac via soundfile) or a mono waveform at the cochlear sr.
        Replaces any current feed; None (and `_radio_error`) when the source does not load."""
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
        """Piper plays ~duration_s of own voice: mark speaking for that long plus a 0.6 s reverb tail."""
        import time
        self._speaking_until = time.time() + max(0.0, float(duration_s)) + 0.6

    def _is_speaking(self) -> bool:
        """Is baddle's own voice currently sounding (so mic input would be echo)?"""
        import time
        return time.time() < float(self._speaking_until)

    def _is_own_voice(self, wf, heard=None) -> bool:
        """Is this baddle's own voice («это я»)? Efference copy first (it is playing Piper now); the learned
        portrait of its own voice (`_own_voice_sig`) catches an echo that outlasts the reverb tail. `heard` — уже
        сделанный проход улитки этого события: второй раз тот же звук не фильтруется."""
        if self._is_speaking():                  # efference: I'm speaking right now
            return True
        own = self._own_voice_sig
        if own is not None and self._own_prox.lived:
            import numpy as _np
            try:
                from core.voice_identity import is_voiced, voice_features, voice_proximity
                w = _np.asarray(wf, dtype=float)
                if is_voiced(w) and not self._own_prox.out_of_ordinary(
                        voice_proximity(own, voice_features(self.rt._cochlear_adapter, w, heard))):
                    return True                  # as close to my portrait as my own voice usually is = echo
            except Exception:
                swallowed()
        return False

    def _note_own_voice(self, wf) -> None:
        """Accumulate the LTAS portrait of baddle's own Piper output (the identity channel's signature, kept
        apart) and the lived proximity of each utterance to it."""
        import numpy as _np
        try:
            from core.voice_identity import is_voiced, update_signature, voice_features, voice_proximity
            wf = _np.asarray(wf, dtype=float)
            if not is_voiced(wf):
                return
            feat = voice_features(self.rt._cochlear_adapter, wf)
            if self._own_voice_sig is not None and self._own_voice_sig.size:
                self._own_prox.add(voice_proximity(self._own_voice_sig, feat), float(self._own_voice_n))   # read before write — how close I am to me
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
        """Слух слов (`process/hearing`): слова своим резонансом, vosk — отмирающий учитель. Есть с рождения."""
        return self._hearing

    def _hear_voice(self, wf, heard=None) -> None:
        """Whose voice: the profile it belongs to accumulates its LTAS and reads proximity against its lived
        width — a stranger raises NE. Voiced speech only; silent on failure (the tick chain must not break)."""
        import numpy as _np
        rt = self.rt
        try:
            from core.voice_identity import (
                is_voiced, update_signature, voice_features, voice_proximity,
            )
            wf = _np.asarray(wf, dtype=float)
            if not is_voiced(wf):
                return
            feat = voice_features(rt._cochlear_adapter, wf, heard)
            profs = self._identity_profiles
            # own voice never reaches here from `feed_audio` (`react=not is_self`)
            # the nearest known voice, else the active profile, else the first voice births a person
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
                return                              # first voice — nothing to recognise yet
            p = profs[idx]
            prox = voice_proximity(p["voice_sig"], feat)   # read before write
            # чужой — из ряда вон ниже прожитой ширины близости этого человека к своему портрету; пока ширины нет (мало
            # говорений), чужого нет
            lv = p["prox"]
            stranger = bool(lv.lived and lv.out_of_ordinary(prox))
            lv.add(prox, float(p["voice_n"]))
            sig, n = update_signature(p["voice_sig"], p["voice_n"], feat)
            p["voice_sig"], p["voice_n"] = sig, n
            if stranger:                       # чужой — лёгкое возбуждение NE (настороженность), без гейта учёбы
                from core.appraisal import arousal_offsets
                from core.state_vector import nudge
                nudge(rt.loop.state.chem, 2, arousal_offsets(0.3)[0])
            self._active_profile = idx
        except Exception:
            swallowed()

    def ingest_book(self, text: str, source: str = "book", max_sentences: int = 500) -> int:
        """Книга входит тем же путём, что реплика: слово — узел, порядок — ребро, точка — разрыв
        (`process.chat.read_into_field`). Возвращает число прочитанных предложений."""
        from process.chat import read_into_field
        return int(read_into_field(self.rt, text, source=source, max_sentences=max_sentences)["sentences"])
