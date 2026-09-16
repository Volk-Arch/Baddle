"""Vosk STT — the word teacher of learned hearing, a scaffold meant to atrophy.

The ear (`process/hearing.LearnedHearing`) calls it only for what it cannot match itself and binds the teacher's words
to the heard segments (`maturity()` reports the teacher's falling share). Local only: vosk + the RU model at
$BADDLE_VOSK_DIR (default %LOCALAPPDATA%/baddle_vosk) / vosk-model-small-ru-0.22, not in the repo; without it
`available()` is False and what the ear cannot match stays unheard.
"""
from __future__ import annotations

import json
import os

import numpy as np
from utils.swallow import swallowed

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
    except ImportError:
        return False
    return os.path.isdir(_model_dir())


def _get_model():
    global _model
    if _model is None:
        from vosk import Model
        _model = Model(_model_dir())
    return _model


def transcribe(wf, sr: int) -> str:
    """A whole heard utterance at `sr` → the recognised words, «» if none.

    One whole-clip pass at 16 kHz mono int16: the ear hands over a whole sound event, cut at its offset by the room's
    lived background (`SoundMemory._segment`)."""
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
        swallowed()
        return ""
