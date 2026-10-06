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

F0_BASE = 120.0             # Гц
PITCH_COMP = 0.40           # ресемплинг двигает и форманты — размах высоты сжат
TEMPO_COMP = 0.50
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


def synthesize(text: str, f0: float = F0_BASE, rate: float = 1.0) -> tuple[int, np.ndarray]:
    """→ (SR, float32 mono)."""
    from scipy.signal import resample
    p = 1.0 + (float(f0) / F0_BASE - 1.0) * PITCH_COMP
    r = 1.0 + (float(rate) - 1.0) * TEMPO_COMP
    p = max(0.7, min(1.4, p))
    r = max(0.7, min(1.4, r))
    out = os.path.join(tempfile.gettempdir(), f"baddle_piper_out_{os.getpid()}.wav")   # свой файл на процесс
    subprocess.run([_exe()] + _voice() + ["--length_scale", f"{p / r:.4f}", "-f", out],
                   input=text.encode("utf-8"), cwd=os.path.join(_dir(), "piper"),
                   capture_output=True, timeout=60, check=True)
    x = _spoken(out)
    if abs(p - 1.0) > 1e-3 and len(x) > 1:
        x = resample(x, max(1, int(round(len(x) / p)))).astype(np.float32)
    return SR, x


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


# prosody bounds around the neutral (F0_BASE, rate 1.0)
_VOICE_F0_SPAN = 0.12      # valence swings F0 by up to ±12%
_VOICE_F0_AROUSAL = 0.06   # arousal lifts F0 by up to +6%
_VOICE_RATE_SPAN = 0.45    # arousal swings tempo
_VOICE_RATE_MIN, _VOICE_RATE_MAX = 0.8, 1.25


def substrate_voice_params(state) -> dict:
    """State → {f0 (Hz), rate}, never the words: rate ← arousal (chem[2], NE; excited faster), f0 ← valence (warm
    higher, heavy lower) ⊕ arousal lift. Neutral (chem[2]=0.5, valence 0) or malformed → exactly (F0_BASE, 1.0)."""
    f0, rate = float(F0_BASE), 1.0
    try:
        a_dev = float(state.chem[2]) - 0.5
        v = max(-1.0, min(1.0, float(state.valence)))
        rate = max(_VOICE_RATE_MIN, min(_VOICE_RATE_MAX, 1.0 + a_dev * _VOICE_RATE_SPAN))
        f0 = F0_BASE * (1.0 + v * _VOICE_F0_SPAN
                        + max(0.0, a_dev) * _VOICE_F0_AROUSAL)
    except Exception:
        swallowed()
    return {"f0": round(f0, 2), "rate": round(rate, 3)}


#: память исходов рта, в отчётах
_OUTCOMES = 200.0


class Release:
    """Порог рта (Koriat & Goldsmith 1996): узнанное имя говорится, если уверенность выше порога, выученного исходом —
    что мир сказал после отчёта. Порог — середина обычных уверенностей неправых и правых; одни неправые — их
    обычная; неправых не прожито — говорит. В поле не пишет."""

    __slots__ = ("right", "wrong", "_k")

    def __init__(self) -> None:
        from house.laws import ADAPTIVE_MIN_SAMPLES, OUT_OF_ORDINARY, Lived
        self.right = Lived(_OUTCOMES, ADAPTIVE_MIN_SAMPLES, OUT_OF_ORDINARY)
        self.wrong = Lived(_OUTCOMES, ADAPTIVE_MIN_SAMPLES, OUT_OF_ORDINARY)
        self._k = 0.0                                    # часы отчётов

    def bar(self) -> float:
        r, w = self.right.center(), self.wrong.center()
        if w is None:
            return float("-inf")
        return w if r is None else 0.5 * (r + w)

    def says(self, conf: float) -> bool:
        return float(conf) > self.bar()

    def outcome(self, conf: float, right: bool) -> None:
        self._k += 1.0
        (self.right if right else self.wrong).add(float(conf), self._k)

    def to_dict(self) -> dict:
        return {"right": self.right.to_list(), "wrong": self.wrong.to_list(), "k": self._k}

    @classmethod
    def from_dict(cls, d: dict) -> "Release":
        r = cls()
        r.right.restore(d["right"])
        r.wrong.restore(d["wrong"])
        r._k = float(d["k"])
        return r
