"""Рот — piper, один голос с диска: говорит нейтральным голосом и учит ухо — код слова есть его звук своим голосом; свой акт
речи длится своим синтезом (`render`).
$BADDLE_PIPER_DIR (умолчание %LOCALAPPDATA%/baddle_piper): piper/piper.exe ⊕ voices/*.onnx. Нет рта — исключение, не
подмена; рот, разошедшийся со словами, — исключение."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile

import numpy as np

from hearing.cochlea import SR                     # рот рендерит на частоте улитки

_DEFAULT_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "baddle_piper")


def _dir() -> str:
    return os.environ.get("BADDLE_PIPER_DIR", _DEFAULT_DIR)


def _exe() -> str:
    return os.path.join(_dir(), "piper", "piper.exe")


def _model() -> str:
    voices = sorted(glob.glob(os.path.join(_dir(), "voices", "*.onnx")))
    requested = os.environ.get("BADDLE_PIPER_VOICE")
    if requested:
        for path in voices:
            if os.path.basename(path) == requested:
                return path
        raise FileNotFoundError(f"BADDLE_PIPER_VOICE: {requested}")
    for path in voices:
        if os.path.basename(path).lower().startswith("ru_"):
            return path
    return voices[0] if voices else ""


#: шум генератора рта (высота и длительности piper) — факт устройства двери текста: нейтральный голос без шума, слово звучит
#:   одинаково живьём и у прибора; разброс голосов — у мира, не у двери
NOISE = "0"


def _voice() -> list:
    """Модель ⊕ шум генератора (`NOISE`)."""
    return ["-m", _model(), "--noise_scale", NOISE, "--noise_w", NOISE]


def available() -> bool:
    return os.path.exists(_exe()) and bool(_model())


def _read_wav(path: str) -> tuple[int, np.ndarray]:
    from scipy.io import wavfile
    sr, x = wavfile.read(path)
    x = x.astype(np.float64) / (32768.0 if x.dtype == np.int16 else 1.0)
    if x.ndim > 1:
        x = x[:, 0]
    return int(sr), x.astype(np.float32)


def _spoken(path: str) -> np.ndarray:
    """Волна на SR; ухо частоту файла не читает."""
    sr, x = _read_wav(path)
    if sr != SR and x.size > 1:
        from scipy.signal import resample
        x = resample(x, int(round(x.size * SR / sr))).astype(np.float32)
    return x


def synthesize(text: str) -> tuple[int, np.ndarray]:
    """→ (SR, float32 mono): нейтральный голос, тот же, которым ухо учило слова; своя папка на вызов (голос мысли и
    дверь /api/voice/say зовут рот из разных потоков)."""
    out_dir = tempfile.mkdtemp(prefix="baddle_piper_say_")
    try:
        out = os.path.join(out_dir, "say.wav")
        subprocess.run([_exe()] + _voice() + ["-f", out], input=text.encode("utf-8"), cwd=os.path.join(_dir(), "piper"),
                       capture_output=True, timeout=60, check=True)
        return SR, _spoken(out)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def wav_bytes(sr, wave, level=.88):
    """Один и тот же PCM16 для реплики и ручного прослушивания."""
    import io
    from scipy.io import wavfile
    wave = np.asarray(wave, dtype=np.float32)
    peak = float(np.abs(wave).max()) or 1.
    buf = io.BytesIO()
    wavfile.write(buf, sr, (wave / peak * level * 32767).astype(np.int16))
    return buf.getvalue()

