"""Рот — piper. Один голос: тот, что лежит на диске. Говорит наружу с просодией состояния и УЧИТ УХО:
слово, которого ухо не знает, рот произносит, и ухо запоминает, как оно звучит (`LearnedHearing`).
Так текст входит той же улиткой, что и живая речь, — «слово входит как речь», и код слова в общем
ядре есть его звук в собственном голосе (моторная теория восприятия речи: знаю слово тем, как сказал бы).

Просодия наружу (у piper нет флага высоты): темп ← `--length_scale`, высота ← рендер при
length_scale = p/rate и ресемплинг на p (ресемплинг двигает и форманты, поэтому размахи сжаты).

Без python-зависимостей: standalone piper.exe в $BADDLE_PIPER_DIR (умолчание %LOCALAPPDATA%/baddle_piper):
piper/piper.exe ⊕ voices/<голос>.onnx. Нет рта — нет и слова: вызывающие получают исключение, не подмену."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile

import numpy as np
from utils.swallow import swallowed

F0_BASE = 120.0
PITCH_COMP = 0.40           # ресемплинг чувствителен — сжать размах высоты, чтобы эмоция слышалась без искажения
TEMPO_COMP = 0.50
SR = 22050                  # частота рта — та же, что у улитки; файл голоса приводится к ней (`_spoken`)

_DEFAULT_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "baddle_piper")


def _dir() -> str:
    return os.environ.get("BADDLE_PIPER_DIR", _DEFAULT_DIR)


def _exe() -> str:
    return os.path.join(_dir(), "piper", "piper.exe")


def _model() -> str:
    """Голос — единственный, что есть на диске (первый по имени, если их несколько)."""
    voices = sorted(glob.glob(os.path.join(_dir(), "voices", "*.onnx")))
    return voices[0] if voices else ""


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
    """Волна рта НА SR. Голос, рендерящий на другой частоте, приводится к ней здесь, один раз: улитка
    (`CochlearPhaseAdapter`), ухо-ученик и код слова живут на одной частоте и частоту файла не читают."""
    sr, x = _read_wav(path)
    if sr != SR and x.size > 1:
        from scipy.signal import resample
        x = resample(x, int(round(x.size * SR / sr))).astype(np.float32)
    return x


def synthesize(text: str, f0: float = F0_BASE, rate: float = 1.0) -> tuple[int, np.ndarray]:
    """Фраза наружу: text → (SR, float32 mono) с просодией состояния. Падает, если рта нет."""
    from scipy.signal import resample
    p = 1.0 + (float(f0) / F0_BASE - 1.0) * PITCH_COMP
    r = 1.0 + (float(rate) - 1.0) * TEMPO_COMP
    p = max(0.7, min(1.4, p))
    r = max(0.7, min(1.4, r))
    out = os.path.join(tempfile.gettempdir(), f"baddle_piper_out_{os.getpid()}.wav")   # свой файл на процесс
    subprocess.run([_exe(), "-m", _model(), "--length_scale", f"{p / r:.4f}", "-f", out],
                   input=text.encode("utf-8"), cwd=os.path.join(_dir(), "piper"),
                   capture_output=True, timeout=60, check=True)
    x = _spoken(out)
    if abs(p - 1.0) > 1e-3 and len(x) > 1:
        x = resample(x, max(1, int(round(len(x) / p)))).astype(np.float32)
    return SR, x


def say_words(words: list[str]) -> dict[str, np.ndarray]:
    """Слова по одному, одним процессом: piper читает строки со stdin и кладёт по файлу на строку
    (`--output_dir`, имена — метки времени, порядок = порядок строк). Возвращает {слово: волна float32
    на SR}. Слово, для которого файла не вышло, в ответе отсутствует — честная немота, не нули."""
    words = [str(w) for w in words if str(w).strip()]
    if not words:
        return {}
    out_dir = tempfile.mkdtemp(prefix="baddle_piper_words_")   # своя папка на партию: рты разных процессов не мешают друг другу
    try:
        subprocess.run([_exe(), "-m", _model(), "--output_dir", out_dir],
                       input=("\n".join(words) + "\n").encode("utf-8"), cwd=os.path.join(_dir(), "piper"),
                       capture_output=True, timeout=60 + 2 * len(words), check=True)
        files = sorted(glob.glob(os.path.join(out_dir, "*.wav")))
        if len(files) != len(words):                 # партия разошлась со словами — по одному, без догадок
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
        subprocess.run([_exe(), "-m", _model(), "-f", out], input=word.encode("utf-8"),
                       cwd=os.path.join(_dir(), "piper"), capture_output=True, timeout=60, check=True)
        x = _spoken(out)
        return x if x.size > 0 else None
    except Exception:
        swallowed()
        return None
