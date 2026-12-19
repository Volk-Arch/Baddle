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


def render(rt, mode, text="", *, target=None):
    """Один акт рта. Отсчёты, определившие его длительность, уходят слушателю."""
    from base64 import b64encode
    ipa = ""
    if mode == "phonemes":
        ipa, sr, wave = rt.speak_wave_phonemes(target=target)
    elif mode == "wave":
        sr, wave = rt.hear_wave_thought(n_iter=20)
    elif text.strip() and available():
        sr, wave = synthesize(text)
    else:
        return "", 0., ""
    if not wave.size:
        return ipa, 0., ""
    data = wav_bytes(sr, wave, .85 if mode == "llm" else .88)
    return ipa, wave.size / float(sr), b64encode(data).decode("ascii")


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


def voice_signature() -> tuple:
    """При замене модели, её настроек или движка кэш слуха должен остыть."""
    model = _model()
    return (model, os.stat(model).st_mtime_ns, os.stat(model + ".json").st_mtime_ns,
            os.stat(_exe()).st_mtime_ns, NOISE)


def say_words_with_ipa(words: list[str]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Одним процессом piper (--debug) → ({слово: волна на SR}, {слово: IPA-фонемы}).
    Служит входным каналом уха: даёт и акустическую волну для улитки/кохлеи, и поток моторных фонем."""
    import re
    words = [str(w) for w in words if str(w).strip()]
    if not words:
        return {}, {}
    out_dir = tempfile.mkdtemp(prefix="baddle_piper_wipa_")
    try:
        r = subprocess.run(
            [_exe()] + _voice() + ["--debug", "--output_dir", out_dir],
            input=("\n".join(words) + "\n").encode("utf-8"),
            cwd=os.path.join(_dir(), "piper"),
            capture_output=True, timeout=60 + 2 * len(words), check=True,
        )
        files = sorted(glob.glob(os.path.join(out_dir, "*.wav")))
        if len(files) != len(words):
            raise RuntimeError(f"рот разошёлся со словами: {len(files)} файлов на {len(words)} слов")
        stderr = r.stderr.decode("utf-8", "replace")
        ipas = [s.strip() for s in re.findall(r"Converting \d+ phoneme\(s\) to ids:\s*(.+)", stderr)]
        wavs, ipa_map = {}, {}
        for i, (w, f) in enumerate(zip(words, files)):
            x = _spoken(f)
            if x.size > 0:
                wavs[w] = x
            if i < len(ipas) and ipas[i]:
                ipa_map[w] = ipas[i]
        return wavs, ipa_map
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def synthesize_ipa(ipa_text: str) -> tuple[int, np.ndarray]:
    """Прямой моторный выход рта (Способ 1): синтезирует речь НАПРЯМУЮ из потока IPA-фонем
    (`phoneme_type="text"`), минуя текст и словарь eSpeak! → (SR, float32 mono)."""
    import json
    ipa_clean = str(ipa_text or "").strip()
    if not ipa_clean or not available():
        return SR, np.zeros(0, dtype=np.float32)
    onnx = _model()
    with open(onnx + ".json", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["phoneme_type"] = "text"
    out_dir = tempfile.mkdtemp(prefix="baddle_piper_ipa_")
    try:
        cpath = os.path.join(out_dir, "raw_phonemes.json")
        out = os.path.join(out_dir, "say.wav")
        with open(cpath, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False)
        subprocess.run(
            [_exe(), "-m", onnx, "-c", cpath, "--noise_scale", NOISE, "--noise_w", NOISE, "-f", out],
            input=(ipa_clean + "\n").encode("utf-8"),
            cwd=os.path.join(_dir(), "piper"),
            capture_output=True, timeout=60, check=True,
        )
        return SR, _spoken(out)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
