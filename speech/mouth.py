"""Рот — piper, один голос с диска: говорит нейтральным голосом и учит ухо — код слова есть его звук своим голосом; свой акт
речи длится своим синтезом (`act_s`).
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
    return voices[0] if voices else ""


#: шум генератора рта (высота и длительности piper) — факт устройства двери текста: нейтральный голос без шума, слово звучит
#:   одинаково живьём и у прибора; разброс голосов — у мира, не у двери
NOISE = "0"


def _voice() -> list:
    """Модель ⊕ шум генератора (`NOISE`)."""
    return ["-m", _model(), "--noise_scale", NOISE, "--noise_w", NOISE]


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


def act_s(text: str) -> float:
    """Время акта речи, с — длина синтеза рта: копия акта знает свою длительность с моторной стороны, ухо своей фразы не
    слушает и не учит (von Holst & Mittelstaedt 1950; Houde et al. 2002); рта нет — акт беззвучен, 0."""
    if not available() or not str(text).strip():
        return 0.0
    sr, x = synthesize(str(text))
    return x.size / float(sr)


def say_words(words: list[str]) -> dict[str, np.ndarray]:
    """Одним процессом piper (строка → файл, порядок файлов = порядок строк) → {слово: волна на SR}; слово с пустой
    волной отсутствует, не нули; файлов не столько, сколько слов, — рот разошёлся со словами: исключение."""
    words = [str(w) for w in words if str(w).strip()]
    if not words:
        return {}
    out_dir = tempfile.mkdtemp(prefix="baddle_piper_words_")   # своя папка на партию
    try:
        subprocess.run([_exe()] + _voice() + ["--output_dir", out_dir],
                       input=("\n".join(words) + "\n").encode("utf-8"), cwd=os.path.join(_dir(), "piper"),
                       capture_output=True, timeout=60 + 2 * len(words), check=True)
        files = sorted(glob.glob(os.path.join(out_dir, "*.wav")))
        if len(files) != len(words):
            raise RuntimeError(f"рот разошёлся со словами: {len(files)} файлов на {len(words)} слов")
        out = {}
        for w, f in zip(words, files):
            x = _spoken(f)
            if x.size > 0:
                out[w] = x
        return out
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
