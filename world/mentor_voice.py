"""Offline speech for the adult in the world. No access to the learner or its memory."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave
from hashlib import sha256

import numpy as np

RATE = 22050
OUTDOOR = ("outing", "outing_quiet")
SITES = ("objects", "show", "lesson", "reading", "walk", *OUTDOOR)
_PAVEL = r"""
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$audio = [System.IO.MemoryStream]::new()
try {
    $voice.SelectVoice('Microsoft Pavel')
    $voice.SetOutputToWaveStream($audio)
    $voice.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String([Console]::ReadLine())))
    $voice.SetOutputToNull()
    [Console]::Write([Convert]::ToBase64String($audio.ToArray()))
} finally { $voice.Dispose(); $audio.Dispose() }
"""


def render(text: str, speaker: str = "irina") -> tuple[int, np.ndarray]:
    """Render a single local voice. Never substitute the training voice for a held-out one."""
    if speaker == "irina":
        from speech import mouth
        if not mouth.available() or "irina" not in Path(mouth._model()).name.lower():
            raise RuntimeError("Нужен локальный голос Piper ru_RU-irina.")
        sr, sound = mouth.synthesize(text)
    elif speaker == "pavel":
        exe = shutil.which("pwsh") or shutil.which("powershell")
        if not exe:
            raise RuntimeError("Для голоса Microsoft Pavel нужны PowerShell и System.Speech.")
        result = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command", _PAVEL],
                                input=base64.b64encode(text.encode()) + b"\n", capture_output=True, timeout=30)
        if result.returncode:
            raise RuntimeError("Microsoft Pavel: " + result.stderr.decode(errors="replace")[-600:])
        from scipy.io.wavfile import read
        sr, samples = read(io.BytesIO(base64.b64decode(result.stdout)))
        if samples.dtype != np.int16 or samples.ndim != 1:
            raise ValueError("Expected mono PCM16 from System.Speech")
        sound = samples.astype(np.float32) / 32768.
    else:
        raise ValueError(speaker)
    if sr != RATE:
        from scipy.signal import resample_poly
        sound = resample_poly(sound, RATE, sr)
    if not len(sound) or not np.isfinite(sound).all() or not np.max(np.abs(sound)):
        raise ValueError("Empty voice")
    return RATE, np.clip(sound, -1., 1.).astype(np.float32)


def prepare(scene: Path) -> Path:
    """Build the adult's portable WAV bank once. Frozen runs copy it with other world media."""
    manifest = scene / "media" / "mentor.ru.json"
    bank = manifest.with_name("mentor")
    script = manifest.read_bytes()
    digest = sha256(script).hexdigest()
    version = bank / "source.txt"
    lines = json.loads(script)
    if (version.is_file() and version.read_text(encoding="ascii") == digest and
            all((bank / (key + ".wav")).is_file() for key in lines)):
        return bank
    bank.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bank) as tmp:
        for key, line in lines.items():
            if not key.isascii() or not key.replace("_", "").isalnum():
                raise ValueError(key)
            sr, sound = render(line)
            path = Path(tmp) / (key + ".wav")
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, sr, 0, "NONE", "not compressed"))
                wav.writeframes((sound * 28500).astype("<i2").tobytes())
        stamp = Path(tmp) / version.name
        stamp.write_text(digest, encoding="ascii")
        for key in lines:
            os.replace(Path(tmp) / (key + ".wav"), bank / (key + ".wav"))
        os.replace(stamp, version)
    return bank
