"""Side-by-side compare human2.wav vs synth for the 6 diagnostic probes.

Igor recorded: «а» (long), «а у и о», «мама», «привет», «привет привет»,
«привет как дела». Segments by energy VAD, generates matching synth WAVs,
plots spectrogram + waveform pairs + computes a click metric (sample-к-
sample step magnitude) for each human and synth segment side by side."""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.io import wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.phoneme_synthesizer import text_to_audio, SR

WORDS = [
    "а",
    "а у и о",
    "мама",
    "привет",
    "привет привет",
    "привет как дела",
]


def segment_by_silence(audio: np.ndarray, sr: int,
                       silence_thresh_db: float = -35,
                       min_silence_ms: float = 250,
                       min_word_ms: float = 150) -> list[tuple[int, int]]:
    hop = int(sr * 0.010)
    win = int(sr * 0.020)
    n_frames = (len(audio) - win) // hop + 1
    rms = np.empty(n_frames)
    for i in range(n_frames):
        chunk = audio[i * hop:i * hop + win].astype(np.float64)
        rms[i] = np.sqrt(np.mean(chunk * chunk)) + 1e-9
    rms_db = 20 * np.log10(rms / (np.max(rms) + 1e-9))
    voiced = rms_db > silence_thresh_db
    segs: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for i, v in enumerate(voiced):
        if v and not in_seg:
            seg_start = i; in_seg = True
        elif not v and in_seg:
            in_seg = False
            if (i - seg_start) * 10 >= min_word_ms:
                segs.append((seg_start * hop, i * hop))
    if in_seg:
        segs.append((seg_start * hop, len(audio)))
    merged: list[tuple[int, int]] = []
    for s, e in segs:
        if merged and (s - merged[-1][1]) / sr * 1000 < min_silence_ms:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def click_score(x: np.ndarray) -> tuple[float, float]:
    """(max sample step, 99-th percentile step) — proxy for click presence."""
    d = np.abs(np.diff(x))
    return float(np.max(d)), float(np.percentile(d, 99))


def main():
    base = os.path.expanduser("~/Desktop/baddle_voice")
    sr, h = wavfile.read(os.path.join(base, "human2.wav"))
    if h.dtype == np.int16: h = h.astype(np.float64) / 32768.0
    if h.ndim > 1: h = h[:, 0]
    print(f"loaded human2.wav: {len(h)/sr:.2f}s @ {sr} Hz")

    segs = segment_by_silence(h, sr)
    print(f"found {len(segs)} segments (expected {len(WORDS)})")
    for i, (s, e) in enumerate(segs):
        dur_ms = (e - s) / sr * 1000
        rms = float(np.sqrt(np.mean(h[s:e] ** 2)))
        label = WORDS[i] if i < len(WORDS) else "?"
        print(f"  [{i+1}] {s/sr:5.2f}-{e/sr:5.2f}s  dur={dur_ms:5.0f}ms  rms={rms:.3f}  «{label}»")

    # Click metrics + spectrogram grid
    n = min(len(segs), len(WORDS))
    print(f"\n── click metrics (max sample step, 99-th percentile) ──")
    print(f"  {'word':18s} {'human_max':>9s} {'human_p99':>9s} {'synth_max':>9s} {'synth_p99':>9s}")
    for i in range(n):
        s, e = segs[i]
        h_seg = h[s:e]
        synth = text_to_audio(WORDS[i]).astype(np.float64)
        h_max, h_p99 = click_score(h_seg)
        s_max, s_p99 = click_score(synth)
        print(f"  {WORDS[i]:18s} {h_max:9.3f} {h_p99:9.3f} {s_max:9.3f} {s_p99:9.3f}")

    fig, axes = plt.subplots(n, 4, figsize=(20, 2.0 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    for i in range(n):
        s, e = segs[i]
        h_seg = h[s:e]
        h_dur = (e - s) / sr * 1000
        synth = text_to_audio(WORDS[i]).astype(np.float64)
        s_dur = len(synth) / SR * 1000
        # human waveform
        t = np.arange(len(h_seg)) / sr * 1000
        axes[i, 0].plot(t, h_seg, lw=0.4, color="#1f77b4")
        axes[i, 0].set_title(f"HUMAN «{WORDS[i]}» — {h_dur:.0f}ms", fontsize=9)
        axes[i, 0].set_ylim(-1, 1); axes[i, 0].grid(alpha=0.2)
        # human spectrogram
        axes[i, 1].specgram(h_seg, NFFT=512, Fs=sr, noverlap=400, cmap="magma",
                            vmin=-90, vmax=-30)
        axes[i, 1].set_ylim(0, 5000); axes[i, 1].set_title(f"HUMAN spec", fontsize=9)
        # synth waveform
        t2 = np.arange(len(synth)) / SR * 1000
        axes[i, 2].plot(t2, synth, lw=0.4, color="#d62728")
        axes[i, 2].set_title(f"SYNTH «{WORDS[i]}» — {s_dur:.0f}ms", fontsize=9)
        axes[i, 2].set_ylim(-1, 1); axes[i, 2].grid(alpha=0.2)
        # synth spectrogram
        axes[i, 3].specgram(synth, NFFT=512, Fs=SR, noverlap=400, cmap="magma",
                            vmin=-90, vmax=-30)
        axes[i, 3].set_ylim(0, 5000); axes[i, 3].set_title(f"SYNTH spec", fontsize=9)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "compare2.png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
