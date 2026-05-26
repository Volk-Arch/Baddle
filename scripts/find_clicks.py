"""Click hunter — sample-to-sample discontinuities tell us exactly where
the «цифровые вставки» live. A click = sample[i+1] - sample[i] significantly
larger than the surrounding wave's typical step. Outputs timestamps and
zooms к the worst offenders."""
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
    print(f"file: {path}\nsr={sr}  dur={dur_ms:.0f} ms")

    # Sample diff — magnitude of sample-к-sample step
    diff = np.diff(x)
    abs_diff = np.abs(diff)
    # Local context: typical step amplitude around each point (median of ±20 samples)
    win = 41
    pad = win // 2
    padded = np.pad(abs_diff, pad, mode="edge")
    typical = np.array([np.median(padded[i:i + win]) for i in range(len(abs_diff))])
    # Click signature: step much bigger than typical
    ratio = abs_diff / (typical + 1e-6)
    # Audible click = LARGE ABSOLUTE step (≥ ~0.05 in [-1,+1] is perceptible),
    # not just a high ratio к local context. Sort by absolute magnitude.
    sort_idx = np.argsort(abs_diff)[::-1]
    seen: list[int] = []
    print(f"\ntop click candidates (largest absolute sample step):")
    print(f"  t_ms     step    typ    ratio   sample_idx")
    for idx in sort_idx[:500]:
        if any(abs(idx - s) < int(sr * 0.005) for s in seen):
            continue
        if abs_diff[idx] < 0.01:
            break  # nothing audible left
        seen.append(idx)
        t_ms = (idx + 1) / sr * 1000
        print(f"  {t_ms:6.1f}  {abs_diff[idx]:6.4f}  {typical[idx]:6.4f}  "
              f"{ratio[idx]:6.1f}×  i={idx}")
        if len(seen) >= 12:
            break

    # Zoom plots of top 4 clicks
    fig, axes = plt.subplots(min(4, len(seen)), 1, figsize=(12, 2.5 * min(4, len(seen))))
    if len(seen) == 1:
        axes = [axes]
    for ax, idx in zip(axes, seen[:4]):
        t_ms = (idx + 1) / sr * 1000
        lo = max(0, idx - int(sr * 0.005))   # ±5 ms
        hi = min(len(x), idx + int(sr * 0.005))
        t_zoom = (np.arange(lo, hi) / sr) * 1000
        ax.plot(t_zoom, x[lo:hi], "o-", markersize=2, linewidth=0.7,
                color="#1f77b4")
        ax.axvline(t_ms, color="#d62728", lw=0.5)
        ax.set_title(f"t={t_ms:.1f} ms  ratio={ratio[idx]:.0f}×")
        ax.set_ylabel("amp")
        ax.set_xlabel("ms")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "find_clicks.png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
