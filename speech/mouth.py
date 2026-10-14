"""Рот — piper, один голос с диска: говорит с просодией состояния и учит ухо — код слова есть его звук своим голосом.
У piper нет флага высоты: рендер при length_scale = p/rate и ресемплинг на p. $BADDLE_PIPER_DIR (умолчание
%LOCALAPPDATA%/baddle_piper): piper/piper.exe ⊕ voices/*.onnx. Нет рта — исключение, не подмена."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile

import numpy as np
from house.swallow import swallowed

SR = 22050                  # = частота улитки

_DEFAULT_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "baddle_piper")


def _dir() -> str:
    return os.environ.get("BADDLE_PIPER_DIR", _DEFAULT_DIR)


def _exe() -> str:
    return os.path.join(_dir(), "piper", "piper.exe")


def _model() -> str:
    voices = sorted(glob.glob(os.path.join(_dir(), "voices", "*.onnx")))
    return voices[0] if voices else ""


def _voice() -> list:
    """Модель ⊕ шум генератора: свой у piper, или `BADDLE_VOICE_NOISE` (`house.determinism.pin` — без шума: слово
    звучит одинаково)."""
    noise = os.environ.get("BADDLE_VOICE_NOISE")
    return ["-m", _model()] + ([] if noise is None else ["--noise_scale", noise, "--noise_w", noise])


def available() -> bool:
    return os.path.exists(_exe()) and bool(_model())


def voice_name() -> str:
    m = _model()
    return os.path.splitext(os.path.basename(m))[0] if m else ""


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
    """→ (SR, float32 mono): нейтральный голос, тот же, которым ухо учило слова."""
    out = os.path.join(tempfile.gettempdir(), f"baddle_piper_out_{os.getpid()}.wav")   # свой файл на процесс
    subprocess.run([_exe()] + _voice() + ["-f", out], input=text.encode("utf-8"), cwd=os.path.join(_dir(), "piper"),
                   capture_output=True, timeout=60, check=True)
    return SR, _spoken(out)


def say_words(words: list[str]) -> dict[str, np.ndarray]:
    """Одним процессом piper (строка → файл, порядок файлов = порядок строк) → {слово: волна на SR}; слово без
    файла отсутствует, не нули."""
    words = [str(w) for w in words if str(w).strip()]
    if not words:
        return {}
    out_dir = tempfile.mkdtemp(prefix="baddle_piper_words_")   # своя папка на партию
    try:
        subprocess.run([_exe()] + _voice() + ["--output_dir", out_dir],
                       input=("\n".join(words) + "\n").encode("utf-8"), cwd=os.path.join(_dir(), "piper"),
                       capture_output=True, timeout=60 + 2 * len(words), check=True)
        files = sorted(glob.glob(os.path.join(out_dir, "*.wav")))
        if len(files) != len(words):                 # партия разошлась со словами — по одному
            return {w: wav for w in words for wav in [_say_one(w)] if wav is not None}
        out = {}
        for w, f in zip(words, files):
            x = _spoken(f)
            if x.size > 0:
                out[w] = x
        return out
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def _say_one(word: str) -> "np.ndarray | None":
    out = os.path.join(tempfile.gettempdir(), f"baddle_piper_word_{os.getpid()}.wav")
    try:
        subprocess.run([_exe()] + _voice() + ["-f", out], input=word.encode("utf-8"),
                       cwd=os.path.join(_dir(), "piper"), capture_output=True, timeout=60, check=True)
        x = _spoken(out)
        return x if x.size > 0 else None
    except Exception:
        swallowed()
        return None
