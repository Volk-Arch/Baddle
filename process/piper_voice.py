"""Piper neural TTS for the substrate's SPOKEN-OUT voice — intelligible words
carrying the substrate's own emotional prosody.

Why: the formant synth (core/phoneme_synthesizer) is the substrate's perceptual
voice — what the cochlea hears — but it isn't fully intelligible, and an
unintelligible voice makes the emotional timbre pointless («неразборчивость
делает бессмысленным тембр эмоции», Igor). So the OUT path speaks through Piper
(clear), while PERCEPTION keeps the formant cochlear path untouched. The emotional
honesty is preserved because the PROSODY still comes from substrate state
(core.projections.substrate_voice_params): valence→pitch, arousal→tempo. Only the
phoneme-rendering engine changes.

How prosody reaches Piper (the rhasspy binary has no pitch flag):
  - tempo  ← --length_scale  (Piper-native, clean)
  - pitch  ← render at length_scale=p/rate, then RESAMPLE by p → pitch ×p at the
            intended tempo. Resampling shifts formants too, so the spans are
            COMPRESSED (the engine is sensitive — full ±12%/0.8–1.25× chipmunked).

Self-contained, no Python TTS deps (3.14 venv has no onnxruntime/piper wheels):
calls the standalone piper.exe. Location: $BADDLE_PIPER_DIR (default
%LOCALAPPDATA%/baddle_piper) with piper/piper.exe + voices/<model>.onnx. If
absent, callers fall back to the formant synth.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np

F0_BASE = 120.0
# Resample pitch engine is sensitive (it moves formants) — compress the formant-
# tuned prosody spans so emotion is audible without distortion. Tune by ear.
PITCH_COMP = 0.40
TEMPO_COMP = 0.50

_DEFAULT_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
                            "baddle_piper")
VOICES = {
    "ruslan": "ru_RU-ruslan-medium.onnx",
    "irina": "ru_RU-irina-medium.onnx",
}


def _dir() -> str:
    return os.environ.get("BADDLE_PIPER_DIR", _DEFAULT_DIR)


def _exe() -> str:
    return os.path.join(_dir(), "piper", "piper.exe")


def _model(voice: str) -> str:
    return os.path.join(_dir(), "voices", VOICES.get(voice, VOICES["ruslan"]))


def available(voice: str = "ruslan") -> bool:
    """Binary + the requested voice model both present on disk."""
    return voice in VOICES and os.path.exists(_exe()) and os.path.exists(_model(voice))


def synthesize(text: str, f0: float = F0_BASE, rate: float = 1.0,
               voice: str = "ruslan") -> tuple[int, np.ndarray]:
    """text → (sample_rate, float32 mono) spoken through Piper with substrate
    prosody. Raises on any failure (caller falls back to the formant synth)."""
    from scipy.io import wavfile
    from scipy.signal import resample

    p = 1.0 + (float(f0) / F0_BASE - 1.0) * PITCH_COMP     # pitch ratio (compressed)
    r = 1.0 + (float(rate) - 1.0) * TEMPO_COMP             # tempo ratio (compressed)
    p = max(0.7, min(1.4, p))
    r = max(0.7, min(1.4, r))
    length_scale = p / r                                  # pre-compensate so resample lands the tempo

    pdir = os.path.join(_dir(), "piper")
    out = os.path.join(tempfile.gettempdir(), "baddle_piper_out.wav")
    subprocess.run(
        [_exe(), "-m", _model(voice), "--length_scale", f"{length_scale:.4f}", "-f", out],
        input=text.encode("utf-8"), cwd=pdir, capture_output=True, timeout=60, check=True,
    )
    sr, x = wavfile.read(out)
    x = x.astype(np.float64) / (32768.0 if x.dtype == np.int16 else 1.0)
    if x.ndim > 1:
        x = x[:, 0]
    if abs(p - 1.0) > 1e-3 and len(x) > 1:                # pitch shift: N → N/p samples, same SR
        x = resample(x, max(1, int(round(len(x) / p))))
    return sr, x.astype(np.float32)
