"""Side-by-side compare Igor's human recording vs the substrate's synth.

Loads ~/Desktop/baddle_voice/human.wav (single take of пять пат мать мат кот
код суп «я устал» «привет как дела»), segments it by energy gaps, then
generates the matched synth WAV for each via text_to_audio. Outputs a grid
of (human spectrogram | synth spectrogram | human waveform | synth waveform)
plus a per-word duration table. The point: see exactly where substrate's
formant trajectories, burst lengths, and word durations diverge from natural
speech.
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from scipy.io import wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.phoneme_synthesizer import text_to_audio, SR


WORDS = ["пять", "пат", "мать", "мат", "кот", "код", "суп", "я устал", "привет как дела"]


def segment_by_silence(audio: np.ndarray, sr: int, silence_thresh_db: float = -35,
                       min_silence_ms: float = 200, min_word_ms: float = 120
                       ) -> list[tuple[int, int]]:
    """Coarse energy-VAD segmenter. Returns list of (start_idx, end_idx) for
    each non-silent chunk."""
    # Per-frame RMS на 10 ms hop
    hop = int(sr * 0.010)
    win = int(sr * 0.020)
    n_frames = (len(audio) - win) // hop + 1
    rms = np.empty(n_frames)
    for i in range(n_frames):
        chunk = audio[i * hop:i * hop + win].astype(np.float64)
        rms[i] = np.sqrt(np.mean(chunk * chunk)) + 1e-9
    rms_db = 20 * np.log10(rms / (np.max(rms) + 1e-9))
    voiced = rms_db > silence_thresh_db
    # Find runs of voiced frames
    segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for i, v in enumerate(voiced):
        if v and not in_seg:
            seg_start = i
            in_seg = True
        elif not v and in_seg:
            seg_end = i
            in_seg = False
            dur_ms = (seg_end - seg_start) * 10
            if dur_ms >= min_word_ms:
                segments.append((seg_start * hop, seg_end * hop))
    if in_seg:
        segments.append((seg_start * hop, len(audio)))
    # Merge near-neighbour segments (gap < min_silence_ms)
    merged: list[tuple[int, int]] = []
    for s, e in segments:
        if merged and (s - merged[-1][1]) / sr * 1000 < min_silence_ms:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def render_panel(ax, audio: np.ndarray, sr: int, title: str, kind: str = "spec"):
    if kind == "spec":
        ax.specgram(audio, NFFT=512, Fs=sr, noverlap=256, cmap="magma",
                    vmin=-80, vmax=-20)
        ax.set_ylim(0, 5000)
        ax.set_ylabel("Hz")
    else:
        t = np.arange(len(audio)) / sr * 1000
        ax.plot(t, audio, linewidth=0.4, color="#1f77b4")
        ax.set_ylim(-1, 1)
        ax.set_ylabel("amp")
        ax.axhline(0, color="#888", lw=0.3)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("time")
    ax.grid(alpha=0.2)


def main():
    base = os.path.expanduser("~/Desktop/baddle_voice")
    human_path = os.path.join(base, "human.wav")
    sr, h = wavfile.read(human_path)
    if h.dtype == np.int16:
        h = h.astype(np.float64) / 32768.0
    if h.ndim > 1:
        h = h[:, 0]
    print(f"loaded {human_path}: {len(h)/sr:.2f}s @ {sr} Hz")

    segs = segment_by_silence(h, sr)
    print(f"found {len(segs)} segments (expected {len(WORDS)})")
    for i, (s, e) in enumerate(segs):
        dur_ms = (e - s) / sr * 1000
        rms = float(np.sqrt(np.mean(h[s:e] ** 2)))
        label = WORDS[i] if i < len(WORDS) else "?"
        print(f"  [{i+1}] {s/sr:5.2f}-{e/sr:5.2f}s  dur={dur_ms:5.0f}ms  rms={rms:.3f}  «{label}»")

    n_pairs = min(len(segs), len(WORDS))
    fig, axes = plt.subplots(n_pairs, 2, figsize=(14, 2.0 * n_pairs))
    if n_pairs == 1:
        axes = axes[np.newaxis, :]
    for i in range(n_pairs):
        s, e = segs[i]
        h_seg = h[s:e]
        h_dur = (e - s) / sr * 1000
        synth = text_to_audio(WORDS[i])
        s_dur = len(synth) / SR * 1000
        render_panel(axes[i, 0], h_seg, sr,
                     f"HUMAN: «{WORDS[i]}» — {h_dur:.0f}ms")
        render_panel(axes[i, 1], synth.astype(np.float64), SR,
                     f"SYNTH: «{WORDS[i]}» — {s_dur:.0f}ms")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "compare_human_synth.png")
    fig.savefig(out, dpi=140)
    print(f"\nSaved: {out}")

    # Save first-3-formant tracks for each word — рacotone trajectory:
    # picked via simple peak-finding on STFT spectrum slices over time.
    print("\n── per-word duration comparison ──")
    print(f"  {'word':16s} {'human_ms':>9s} {'synth_ms':>9s} {'ratio':>7s}")
    for i in range(n_pairs):
        s, e = segs[i]
        h_dur = (e - s) / sr * 1000
        synth = text_to_audio(WORDS[i])
        s_dur = len(synth) / SR * 1000
        ratio = s_dur / h_dur
        print(f"  {WORDS[i]:16s} {h_dur:9.0f} {s_dur:9.0f} {ratio:7.2f}×")


if __name__ == "__main__":
    main()
