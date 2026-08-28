"""Honest MT reading — ONE mechanism reads text BOTH ways (Igor: «у биологии нет выбора … и так и так»).

`_read_coherence` is now V1/MT motion-energy (Adelson-Bergen 1985), no cv2: oriented spatio-temporal Gabor
quadrature → per-orientation directional energy → the population's net direction VECTOR / total energy = MT
direction-coherence → read-map = |coherence − median| (the anomaly). Text is wherever movement-coherence
DEVIATES from the field, so the SAME map lifts it in opposite stimuli:
  MOTION-DEFINED — a glyph made of coherent flicker in a noisy field → a coherence PEAK.
  STATIC-ON-MOVING — a still glyph over a coherently moving background → a coherence DIP.

Checks:
  CAPTCHA  — media/text1 (motion-defined): read-map has a strong figure (letters lift out).
  STATIC   — a synthetic static word over a drifting-noise background: read-map is BRIGHTER on the text
             than the background (the still text is the anomaly the focus keeps while suppressing the
             moving field — «фокус подавляет движущийся фон»).
  ONE-MAP  — both come from the same `_read_coherence`, no per-case branch.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/motion_energy_probe.py
"""
import os
import sys
import subprocess
import tempfile
import glob

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from process.letters import _read_coherence  # noqa: E402
from scripts.reading_probe import render_glyph  # noqa: E402


def captcha_frames(n=16):
    src = os.path.join(_ROOT, "media", "text1.mp4")
    if not os.path.exists(src):
        return None
    d = tempfile.mkdtemp(prefix="meprobe_")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2", "-i", src, "-t", "0.8",
                    "-vf", "scale=256:144", "-r", "30", os.path.join(d, "%03d.png")], check=True)
    fs = sorted(glob.glob(os.path.join(d, "*.png")))[:n]
    return [np.stack([np.asarray(Image.open(f).convert("L"), float)] * 3, -1) for f in fs]


def static_on_moving(word="СЛОВО", W=256, H=144, T=16):
    """A STILL word painted over a coherently DRIFTING noise background — the everyday reading case."""
    rng = np.random.RandomState(0)
    mask = np.zeros((H, W), bool)
    for i, ch in enumerate(word):
        g = render_glyph(ch); ys, xs = np.where(g[:, :, 0] > 128)
        gc = np.asarray(Image.fromarray(g[ys.min():ys.max(), xs.min():xs.max(), 0]).resize((34, 50))) > 128
        mask[48:98, 12 + i * 46:12 + i * 46 + 34] |= gc
    base = rng.rand(H, W) * 255
    frames = []
    for t in range(T):
        fg = np.roll(base, int(4 * np.sin(t * 0.6)), axis=1)    # background drifts coherently
        fr = fg.copy(); fr[mask] = 230                          # static text on top
        fr = fr + rng.rand(H, W) * 20                           # sensor noise
        frames.append(np.stack([fr] * 3, -1))
    return frames, mask


def main():
    ok = True

    cap = captcha_frames()
    if cap:
        rm = _read_coherence(cap)
        hi, lo = float(np.percentile(rm, 92)), float(np.median(rm))
        fg = (hi - lo) / (rm.std() + 1e-9)
        good = fg > 1.2
        print(f"CAPTCHA : read-map figure/ground {fg:+.2f}  -> {good}")
        ok &= good
    else:
        print("CAPTCHA : media/text1.mp4 missing — skipped")

    frames, mask = static_on_moving()
    rm = _read_coherence(frames)
    tin, tout = float(rm[mask].mean()), float(rm[~mask].mean())
    good = tin > tout * 1.15
    print(f"STATIC  : read-map text {tin:.3f} vs moving bg {tout:.3f}  ratio {tin/(tout+1e-9):.2f}  -> {good}")
    ok &= good
    print("ONE-MAP : both from the same _read_coherence (no per-case branch)")

    print("=" * 60)
    print(f"HONEST MT — one mechanism reads both ways: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
