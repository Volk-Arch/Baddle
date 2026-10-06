"""Vosk STT — the atrophying word teacher of `hearing/words`, called only for what the ear cannot match.
Model at $BADDLE_VOSK_DIR (default %LOCALAPPDATA%/baddle_vosk) / vosk-model-small-ru-0.22; absent → `available()` False.
"""
from __future__ import annotations

import json
import os

import numpy as np
from house.swallow import swallowed

_DEFAULT_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "baddle_vosk")
_MODEL_NAME = "vosk-model-small-ru-0.22"
_VOSK_SR = 16000                # vosk small-ru: 16 kHz mono int16
_model = None                  # lazy singleton


def _model_dir() -> str:
    return os.path.join(os.environ.get("BADDLE_VOSK_DIR", _DEFAULT_DIR), _MODEL_NAME)


def available() -> bool:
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
    """Whole sound event at `sr` → words, «» if none."""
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
