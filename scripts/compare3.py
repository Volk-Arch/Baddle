"""Compare human3.wav vs synth for the 6 new diagnostic probes:
ссс / шшш / а / па-та-ка / ба-да-га / рыба стол ключ.

Adds a SPECTRAL BALANCE metric (low-band energy 0-800 Hz / mid 800-3000 Hz
ratio) — гулкость = high low/mid ratio. Match human's ratio to remove
the boomy quality Igor heard."""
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
    "сссс",
    "шшшш",
    "а",
    "па та ка",
    "ба да га",
    "рыба",
    "стол",
    "ключ",
]


def segment_by_silence(audio, sr, silence_thresh_db=-35, min_silence_ms=250,
                       min_word_ms=150):
    hop = int(sr * 0.010); win = int(sr * 0.020)
    n_frames = (len(audio) - win) // hop + 1
    rms = np.empty(n_frames)
    for i in range(n_frames):
        chunk = audio[i*hop:i*hop+win].astype(np.float64)
        rms[i] = np.sqrt(np.mean(chunk*chunk)) + 1e-9
    rms_db = 20 * np.log10(rms / (np.max(rms) + 1e-9))
    voiced = rms_db > silence_thresh_db
    segs = []
    in_seg = False
    seg_start = 0
    for i, v in enumerate(voiced):
        if v and not in_seg:
            seg_start = i; in_seg = True
        elif not v and in_seg:
            in_seg = False
            if (i - seg_start) * 10 >= min_word_ms:
                segs.append((seg_start * hop, i * hop))
    if in_seg: segs.append((seg_start*hop, len(audio)))
    merged = []
    for s, e in segs:
        if merged and (s - merged[-1][1]) / sr * 1000 < min_silence_ms:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def spectral_balance(x, sr):
    """Energy в bands: low 0-800, mid 800-3000, high 3000+."""
    if len(x) < 256: return (0.0, 0.0, 0.0)
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1/sr)
    e = spec ** 2
    low = float(e[(freqs >= 0) & (freqs < 800)].sum())
    mid = float(e[(freqs >= 800) & (freqs < 3000)].sum())
    high = float(e[freqs >= 3000].sum())
    total = low + mid + high + 1e-9
    return (low/total, mid/total, high/total)


def click_score(x):
    d = np.abs(np.diff(x))
    return float(np.max(d)), float(np.percentile(d, 99))


def main():
    base = os.path.expanduser("~/Desktop/baddle_voice")
    sr, h = wavfile.read(os.path.join(base, "human3.wav"))
    if h.dtype == np.int16: h = h.astype(np.float64) / 32768.0
    if h.ndim > 1: h = h[:, 0]
    print(f"loaded human3.wav: {len(h)/sr:.2f}s @ {sr} Hz")

    segs = segment_by_silence(h, sr)
    print(f"found {len(segs)} segments (expected {len(WORDS)})")
    for i, (s, e) in enumerate(segs):
        dur_ms = (e - s) / sr * 1000
        rms = float(np.sqrt(np.mean(h[s:e]**2)))
        label = WORDS[i] if i < len(WORDS) else "?"
        print(f"  [{i+1}] {s/sr:5.2f}-{e/sr:5.2f}s  dur={dur_ms:5.0f}ms  rms={rms:.3f}  «{label}»")

    n = min(len(segs), len(WORDS))
    print(f"\n── spectral balance (low/mid/high band fraction) + click metrics ──")
    print(f"  {'word':12s} {'h_low':>6s} {'h_mid':>6s} {'h_hi':>6s}  |  "
          f"{'s_low':>6s} {'s_mid':>6s} {'s_hi':>6s}  |  "
          f"{'h_step':>7s} {'s_step':>7s}")
    for i in range(n):
        s, e = segs[i]
        h_seg = h[s:e]
        synth = text_to_audio(WORDS[i]).astype(np.float64)
        hl, hm, hh = spectral_balance(h_seg, sr)
        sl, sm, sh = spectral_balance(synth, SR)
        h_max, _ = click_score(h_seg)
        s_max, _ = click_score(synth)
        print(f"  {WORDS[i]:12s} {hl:6.2f} {hm:6.2f} {hh:6.2f}  |  "
              f"{sl:6.2f} {sm:6.2f} {sh:6.2f}  |  "
              f"{h_max:7.3f} {s_max:7.3f}")

    # 4-panel grid
    fig, axes = plt.subplots(n, 4, figsize=(20, 2.0 * n))
    if n == 1: axes = axes[np.newaxis, :]
    for i in range(n):
        s, e = segs[i]
        h_seg = h[s:e]
        h_dur = (e - s) / sr * 1000
        synth = text_to_audio(WORDS[i]).astype(np.float64)
        s_dur = len(synth) / SR * 1000
        t1 = np.arange(len(h_seg)) / sr * 1000
        axes[i, 0].plot(t1, h_seg, lw=0.4, color="#1f77b4")
        axes[i, 0].set_title(f"HUMAN «{WORDS[i]}» {h_dur:.0f}ms", fontsize=9)
        axes[i, 0].set_ylim(-1, 1); axes[i, 0].grid(alpha=0.2)
        axes[i, 1].specgram(h_seg, NFFT=512, Fs=sr, noverlap=400, cmap="magma",
                            vmin=-90, vmax=-30)
        axes[i, 1].set_ylim(0, 5000); axes[i, 1].set_title("HUMAN spec", fontsize=9)
        t2 = np.arange(len(synth)) / SR * 1000
        axes[i, 2].plot(t2, synth, lw=0.4, color="#d62728")
        axes[i, 2].set_title(f"SYNTH «{WORDS[i]}» {s_dur:.0f}ms", fontsize=9)
        axes[i, 2].set_ylim(-1, 1); axes[i, 2].grid(alpha=0.2)
        axes[i, 3].specgram(synth, NFFT=512, Fs=SR, noverlap=400, cmap="magma",
                            vmin=-90, vmax=-30)
        axes[i, 3].set_ylim(0, 5000); axes[i, 3].set_title("SYNTH spec", fontsize=9)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "compare3.png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
