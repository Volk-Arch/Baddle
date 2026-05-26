"""Detailed inspect of one WAV — waveform + spectrogram + per-frame RMS
to locate amplitude peaks Igor is hearing."""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.io import wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/Desktop/baddle_voice/15_privet_kak_dela.wav")
    sr, data = wavfile.read(path)
    x = data.astype(np.float64) / (32768.0 if data.dtype == np.int16 else 1.0)
    if x.ndim > 1:
        x = x[:, 0]
    dur_ms = len(x) / sr * 1000
    print(f"file: {path}\nsr={sr}  dur={dur_ms:.0f} ms  samples={len(x)}")
    # Frame RMS — 5 ms hop / 15 ms window
    hop = int(sr * 0.005)
    win = int(sr * 0.015)
    n_frames = (len(x) - win) // hop + 1
    rms = np.empty(n_frames)
    for i in range(n_frames):
        chunk = x[i * hop:i * hop + win]
        rms[i] = float(np.sqrt(np.mean(chunk * chunk)))
    frame_ms = np.arange(n_frames) * (hop / sr) * 1000
    # Local peaks in RMS — at least 30 ms apart, height > 0.05
    peak_idx = []
    for i in range(2, n_frames - 2):
        if (rms[i] > rms[i-1] and rms[i] > rms[i+1] and
                rms[i] > rms[i-2] and rms[i] > rms[i+2] and rms[i] > 0.05):
            if not peak_idx or (i - peak_idx[-1]) * hop / sr * 1000 > 30:
                peak_idx.append(i)
    print(f"\nlocal RMS peaks (>0.05, ≥30ms apart):")
    for i in peak_idx:
        print(f"  t={frame_ms[i]:6.0f} ms   rms={rms[i]:.3f}")
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    t_ms = np.arange(len(x)) / sr * 1000
    axes[0].plot(t_ms, x, linewidth=0.4, color="#1f77b4")
    axes[0].set_title("waveform")
    axes[0].set_xlabel("ms")
    axes[0].set_ylabel("amp")
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(0, dur_ms)
    axes[1].plot(frame_ms, rms, color="#d62728")
    axes[1].set_title("frame RMS (15 ms window, 5 ms hop)")
    axes[1].set_xlabel("ms")
    axes[1].set_ylabel("rms")
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim(0, dur_ms)
    for i in peak_idx:
        axes[1].axvline(frame_ms[i], color="#888", lw=0.5, ls="--")
    axes[2].specgram(x, NFFT=512, Fs=sr, noverlap=400, cmap="magma",
                     vmin=-90, vmax=-30)
    axes[2].set_ylim(0, 6000)
    axes[2].set_title("spectrogram")
    axes[2].set_xlabel("sec")
    axes[2].set_ylabel("Hz")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "inspect_word.png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
