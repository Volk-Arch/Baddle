"""Ухо — орган слуха: слышимое ⊕ радио ⊕ свой голос ⊕ книга, входящая речью.
Держит портрет своего голоса и радио; эпизоды звука — `memory/sound`, слова — `hearing/words`.
"""
from __future__ import annotations

from house.swallow import swallowed


class Ear:
    """Слух одного дома; химию, память звука и рот даёт рантайм."""

    def __init__(self, rt):
        self.rt = rt
        self._radio_feed = None
        self._radio_error: "str | None" = None
        from hearing.words import LearnedHearing
        self._hearing = LearnedHearing(succession=rt._word_after)
        self._speaking_until: float = 0.0
        self._own_voice_sig = None
        self._own_voice_n: float = 0.0
        self._own_prox = self._prox_lived()       # близость своего голоса к портрету — ширина эха

    @staticmethod
    def _prox_lived():
        """Окно 64 говорений (часы — их счёт `_own_voice_n`), зрелость с четырёх, хвост снизу."""
        from house.laws import Lived
        return Lived(64.0, 4, 2.0, robust=True, lower=True)

    def _prosodic_arousal(self, wf: "np.ndarray") -> float:
        """Prosody → arousal ∈ [0, 1], not valence: CV of short-frame RMS (gain-invariant); 0 on silence, < 2 frames."""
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
        return max(0.0, min(1.0, float(rms.std()) / mean))

    def feed_audio(
        self, waveform: "np.ndarray",
        store_memory: bool = False, streaming: bool = False, source: str = "user_message",
    ) -> dict:
        """Звук → сегментатор; голос, слова, эпизод, просодия — раз на завершённом событии. `store_memory` — клип
        целиком событие; `streaming` — живые куски режутся событиями. `source`: собеседник (`user_message`) или свой
        источник (`radio`, ответа не ждёт)."""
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
        heard = rt._cochlear_adapter.hear(event)
        # свой голос слышен; удерживается только ответ на него (память, слова, испуг)
        if self._is_own_voice(event, heard):
            return {"stored_memory": False, "is_self": True}
        stored = False
        try:
            stored = rt.sound_memory.remember(event, heard)
        except Exception:
            swallowed()
        self._hear_words(event, source)
        # просодия двигает NE/ACh, не валентность
        try:
            ar = self._prosodic_arousal(event)
            if ar > 0.0:
                from chem.appraisal import arouse
                with rt._core:
                    arouse(rt.loop.state.chem, ar)
        except Exception:
            swallowed()
        return {"stored_memory": bool(stored), "is_self": False}

    def _hear_words(self, wf, source: str) -> None:
        """Слова голоса → поле, как текст (`read_into_field`); свист и шум без слов; реплика собеседника ждёт ответа."""
        from hearing.voice import is_voiced
        if not is_voiced(wf):
            return
        heard = self._hearing.listen(wf)["text"]
        if not heard:
            return
        from speech.conversation import read_into_field
        if source == "user_message":
            self.rt._addressed = (heard, "voice")
        read_into_field(self.rt, heard, source=source)
        if source == "user_message":
            self.rt._record_turn("user", heard, via="voice")

    def tune_radio(self, source, loop: bool = True,
                   duration_s: "float | None" = None) -> "object | None":
        """Live stream at real-time pace (file path or mono waveform); None and `_radio_error` if it does not load."""
        import numpy as _np
        self.stop_radio()
        from world.radio import RadioFeed, load_audio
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
        feed = self._radio_feed
        if feed is not None:
            try:
                feed.stop()
            except Exception:
                swallowed()
            self._radio_feed = None

    def _mark_speaking(self, duration_s: float) -> None:
        """Efference: speaking for duration_s plus a 0.6 s reverb tail."""
        import time
        self._speaking_until = time.time() + max(0.0, float(duration_s)) + 0.6

    def _is_speaking(self) -> bool:
        import time
        return time.time() < float(self._speaking_until)

    def _is_own_voice(self, wf, heard=None) -> bool:
        """«Это я»: efference copy, then the own-voice portrait (echo past the reverb tail)."""
        if self._is_speaking():
            return True
        own = self._own_voice_sig
        if own is not None and self._own_prox.lived:
            import numpy as _np
            try:
                from hearing.voice import is_voiced, voice_features, voice_proximity
                w = _np.asarray(wf, dtype=float)
                if is_voiced(w) and not self._own_prox.out_of_ordinary(
                        voice_proximity(own, voice_features(self.rt._cochlear_adapter, w, heard))):
                    return True
            except Exception:
                swallowed()
        return False

    def _note_own_voice(self, wf) -> None:
        """LTAS portrait of own output ⊕ each utterance's lived proximity to it."""
        import numpy as _np
        try:
            from hearing.voice import is_voiced, update_signature, voice_features, voice_proximity
            wf = _np.asarray(wf, dtype=float)
            if not is_voiced(wf):
                return
            feat = voice_features(self.rt._cochlear_adapter, wf)
            if self._own_voice_sig is not None and self._own_voice_sig.size:
                self._own_prox.add(voice_proximity(self._own_voice_sig, feat), float(self._own_voice_n))   # read before write
            sig, n = update_signature(
                self._own_voice_sig if self._own_voice_sig is not None else _np.array([]),
                float(self._own_voice_n), feat)
            self._own_voice_sig, self._own_voice_n = sig, n
        except Exception:
            swallowed()

    def to_dict(self) -> dict:
        return {
            "own": {"sig": (None if self._own_voice_sig is None else [float(x) for x in self._own_voice_sig]),
                    "n": float(self._own_voice_n), "prox": self._own_prox.to_list()},
        }

    def load_dict(self, d: dict) -> None:
        import numpy as _np
        own = d["own"]
        self._own_voice_sig = None if own["sig"] is None else _np.asarray(own["sig"], dtype=float)
        self._own_voice_n = float(own["n"])
        self._own_prox = self._prox_lived()
        self._own_prox.restore(own["prox"])

    @property
    def hearing(self):
        return self._hearing

    def wave(self, word: str):
        """Волна слова в поле: код уха, спроецированный в ширину поля; рта нет → None."""
        import numpy as _np
        c = self._hearing.code(word)
        if c is None:
            return None
        return self.rt.substrate.belief_core._project(_np.asarray(c, dtype=float)) % (2 * _np.pi)

    def ingest_book(self, text: str, source: str = "book", max_sentences: int = 500) -> int:
        """Книга — путём реплики (слово — узел, порядок — ребро, точка — разрыв) → число прочитанных предложений."""
        from speech.conversation import read_into_field
        return int(read_into_field(self.rt, text, source=source, max_sentences=max_sentences)["sentences"])
