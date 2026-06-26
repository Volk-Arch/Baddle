"""Vosk STT — the WORD-teacher of «learned hearing» (a scaffold meant to atrophy).

The substrate hears a VOICE as timbre/resonance (process/sound_memory, core/
voice_identity) but cannot yet decode the WORDS — that's the weak phonemic axis
(scripts/hearing_resolution_probe). So a teacher carries the words for now: vosk
transcribes a heard utterance to text, exactly the role the LLM plays teaching
semantics. The honest boundary (planning/learned-hearing.md): the transcript feeds
the substrate's RESONANCE — it enters the ordinary grounded reply path, the same
one typed text takes — NOT a raw chat-Q&A with the LLM at the wheel. As the binding
loop matures the substrate will recognise words itself and the teacher will be
called less (the «weight shifts to S1» curve, for hearing).

Self-contained, like process/piper_voice: vosk + a local RU model, no cloud (the
voice never leaves the machine). Model on disk at $BADDLE_VOSK_DIR (default
%LOCALAPPDATA%/baddle_vosk) / vosk-model-small-ru-0.22 — NOT in the repo (44 MB).
If absent, `available()` is False and callers fall back to «heard the sound, not
the words» (the timbre/resonance path still works).
"""
from __future__ import annotations

import json
import os

import numpy as np

_DEFAULT_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "baddle_vosk")
_MODEL_NAME = "vosk-model-small-ru-0.22"
_VOSK_SR = 16000                # vosk small-ru expects 16 kHz mono int16
_model = None                  # lazy singleton — the model load is ~1 s


def _model_dir() -> str:
    return os.path.join(os.environ.get("BADDLE_VOSK_DIR", _DEFAULT_DIR), _MODEL_NAME)


def available() -> bool:
    """The vosk package AND the RU model are both present."""
    try:
        import vosk  # noqa: F401
    except Exception:
        return False
    return os.path.isdir(_model_dir())


def _get_model():
    global _model
    if _model is None:
        from vosk import Model
        _model = Model(_model_dir())
    return _model


def transcribe(wf, sr: int = 22050) -> str:
    """A whole heard utterance → recognised words (the teacher's text), «» if none.

    Resamples to 16 kHz mono int16 and runs one recognition pass. Whole-clip (not
    streaming) — the listening turn already segments speech at the silence boundary
    (process/listen_reply), so a turn's audio arrives here as one utterance."""
    if not available():
        return ""
    try:
        from vosk import KaldiRecognizer
        x = np.asarray(wf, dtype=float).reshape(-1)
        if x.size < 2:
            return ""
        if sr != _VOSK_SR:
            from scipy.signal import resample
            x = resample(x, int(round(x.size * _VOSK_SR / sr)))
        pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        rec = KaldiRecognizer(_get_model(), _VOSK_SR)
        rec.AcceptWaveform(pcm)
        return (json.loads(rec.FinalResult()).get("text") or "").strip()
    except Exception:
        return ""
