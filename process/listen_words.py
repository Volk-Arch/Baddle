"""Vosk STT — the WORD-teacher of «learned hearing» (a scaffold meant to atrophy).

The ear (`process/hearing.LearnedHearing`) aligns a heard turn to the words it KNOWS and
calls the teacher only for what it cannot yet match: vosk transcribes the utterance, the
words are bound to the segments, and the next time the ear hears them itself — the role the
LLM plays teaching semantics. The honest boundary: the transcript enters the ordinary
grounded reply path, the same one typed text takes — NOT a raw chat-Q&A with the LLM at
the wheel. The ear's `maturity()` reports the teacher's falling share (the «weight shifts
to S1» curve, for hearing).

Self-contained, like process/piper_voice: vosk + a local RU model, no cloud (the
voice never leaves the machine). Model on disk at $BADDLE_VOSK_DIR (default
%LOCALAPPDATA%/baddle_vosk) / vosk-model-small-ru-0.22 — NOT in the repo (44 MB).
If absent, `available()` is False and the ear carries what it knows, leaving the
rest honestly unheard (the timbre/resonance path still works).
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
    """A whole heard utterance at `sr` → recognised words (the teacher's text), «» if none.

    Resamples to 16 kHz mono int16 and runs one recognition pass. Whole-clip (not
    streaming) — the ear hears a whole sound event, cut at its offset by the room's lived
    background (`SoundMemory._segment`), so an event's audio arrives here as one utterance."""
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
