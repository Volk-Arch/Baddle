"""Analyse the substrate-voice WAVs on disk — waveform tails, spectrograms,
final-sample drops, and total envelope shape. Diagnostic для «цифровой
обрыв в конце» complaints."""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.io import wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyse(path: str):
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        x = data.astype(np.float64) / 32768.0
    else:
        x = data.astype(np.float64)
    if x.ndim > 1:
        x = x[:, 0]
    name = os.path.basename(path).replace(".wav", "")
    dur = len(x) / sr * 1000.0
    rms = float(np.sqrt((x ** 2).mean()))
    peak = float(np.max(np.abs(x)))
    # End shape — last 30 ms of envelope
    tail_n = int(0.030 * sr)
    tail = x[-tail_n:]
    tail_env = np.abs(tail)
    last_sample = float(x[-1])
    # Find the index where amplitude falls below 1% of peak — gives a real
    # «when did sound end» time, useful for spotting truncation.
    abs_env = np.abs(x)
    silence_floor = peak * 0.01
    quiet_idx = np.where(abs_env[-tail_n * 2:] > silence_floor)[0]
    last_audible_offset_ms = (len(x) - (len(x) - tail_n * 2 + quiet_idx[-1])) / sr * 1000.0 if len(quiet_idx) else 0.0
    print(f"{name:18s}  dur={dur:6.1f}ms  rms={rms:.3f}  peak={peak:.3f}  "
          f"last_sample={last_sample:+.4f}  tail_rms={float(np.sqrt((tail**2).mean())):.4f}  "
          f"silent_for_last={last_audible_offset_ms:.1f}ms")
    return name, sr, x


def plot(paths: list[str], out_path: str):
    n = len(paths)
    fig, axes = plt.subplots(n, 2, figsize=(14, 2.4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    for row, p in enumerate(paths):
        sr, data = wavfile.read(p)
        x = data.astype(np.float64) / (32768.0 if data.dtype == np.int16 else 1.0)
        if x.ndim > 1:
            x = x[:, 0]
        t = np.arange(len(x)) / sr * 1000.0
        name = os.path.basename(p).replace(".wav", "")
        # Waveform (highlight last 80ms — where Igor heard the "digital cutoff")
        ax_w = axes[row, 0]
        ax_w.plot(t, x, linewidth=0.4, color="#1f77b4")
        ax_w.set_title(f"{name} — waveform (last 80ms zoomed)")
        ax_w.set_xlim(max(0, t[-1] - 80), t[-1])
        ax_w.set_ylim(-1, 1)
        ax_w.axhline(0, color="#888", lw=0.3)
        ax_w.set_xlabel("ms")
        ax_w.grid(alpha=0.25)
        # Spectrogram (full)
        ax_s = axes[row, 1]
        ax_s.specgram(x, NFFT=512, Fs=sr, noverlap=256, cmap="magma")
        ax_s.set_title(f"{name} — spectrogram")
        ax_s.set_ylim(0, 6000)
        ax_s.set_xlabel("sec")
        ax_s.set_ylabel("Hz")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    base = os.path.expanduser("~/Desktop/baddle_voice")
    files = sorted(f for f in os.listdir(base) if f.endswith(".wav"))
    paths = [os.path.join(base, f) for f in files]
    print("── per-file summary ──")
    for p in paths:
        analyse(p)
    plot(paths, os.path.join(os.path.dirname(__file__), "voice_analysis.png"))
