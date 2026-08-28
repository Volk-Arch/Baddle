"""Reading scan — verify the eye SWEEPS the letters of a motion-defined text in reading order.

The reading arc (project-reading-motion-defined-20260713): letters don't segment (one motion field), so
reading is a SCAN — find text rows on the directional read-map (`_read_coherence`, farneback, letters
bright), then the fovea steps left→right by ~row height, rows top→bottom. The fovea is SIZED to the row
(a letter), not a fixed 30% of the frame (Igor #1). This must fire on motion-defined TEXT and stay quiet on
an ordinary moving object (a coherently-moving car is not text).

Checks, over media/*.mp4 (ffmpeg extracts frames; main venv has cv2+scipy):
  READS   — text1/text2 → a read-map builds, the scan has fixations across ≥1 row, in reading order
            (row ascending, x ascending within a row).
  FOVEA   — the reading fovea radius is ~the row height, and SMALLER than the 30%-of-frame default
            (so on small text it lands on a letter, not a word).
  QUIET   — milk/face (ordinary motion) produce no multi-row reading sweep (the gate holds).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reading_scan_probe.py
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

from process.video import (  # noqa: E402
    _motion_coherence, _mask_components, _temporal_activity,
)
from process.letters import _read_coherence  # noqa: E402
from process.saccade import reading_scan  # noqa: E402

TEXT = ["text1", "text2"]
ORDINARY = ["milk", "face"]
WIN = 24


def frames_of(name, n=WIN):
    src = os.path.join(_ROOT, "media", name + ".mp4")
    if not os.path.exists(src):
        return None
    d = tempfile.mkdtemp(prefix="readprobe_")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2", "-i", src, "-t", "1.2",
                    "-vf", "scale=256:144", "-r", "30", os.path.join(d, "%03d.png")], check=True)
    fs = sorted(glob.glob(os.path.join(d, "*.png")))[:n]
    return [np.asarray(Image.open(f).convert("L"), float) for f in fs]


def present(frames):
    """The cheap scalar-coherence gate — is a coherent motion figure here, and how much of the field."""
    coh = _motion_coherence([np.stack([f] * 3, -1) for f in frames])
    if coh is None:
        return False, 0.0
    movers = _mask_components(coh, thr_k=0.5)
    frac = float(sum(int(m.sum()) for m in movers) / coh.size) if movers else 0.0
    return (bool(movers) and frac > 0.02), frac


def main():
    ok = True
    fovea_r = {}
    for name in TEXT + ORDINARY:
        fr = frames_of(name)
        if not fr or len(fr) < 8:
            print(f"{name:8s} — no frames, skipped")
            continue
        pres, frac = present(fr)
        # the live gate: read only when a form is present AND energy sees no compact object (not a car/face)
        e_compact = any(0.01 < float(m.mean()) < 0.6 for m in _temporal_activity([np.stack([f] * 3, -1) for f in fr]))
        read_on = pres and not e_compact
        rm = _read_coherence(fr) if read_on else None
        scan = reading_scan(rm) if rm is not None else []
        rows = sorted(set(f["row"] for f in scan))
        radii = [f["r"] for f in scan]
        rmean = float(np.mean(radii)) if radii else 0.0
        fovea_r[name] = rmean
        # reading order: rows ascending, x ascending within each row
        ordered = all(scan[i]["row"] <= scan[i + 1]["row"] for i in range(len(scan) - 1))
        for ri in rows:
            xs = [f["x"] for f in scan if f["row"] == ri]
            ordered &= (xs == sorted(xs))
        print(f"{name:8s} present={str(pres):5s} figfrac={frac:.2f} read_on={str(read_on):5s}  "
              f"scan={len(scan):3d} fix rows={len(rows)} fovea_r~{rmean:.0f}px order={ordered}")

        if name in TEXT:
            # a real reading sweep: several fixations across BOTH text rows, in order, with a
            # letter-scale fovea (not a half-frame blob — a letter is row-sized, ≲25% of the frame)
            good = pres and len(scan) >= 4 and len(rows) >= 2 and ordered and 3 < rmean < 0.25 * 144
            ok &= good
            if not good:
                print(f"   ! {name}: expected a multi-row reading sweep, letter-sized fovea")
        else:
            # ordinary motion (a car / a face) must NOT read as multi-row text
            quiet = len(rows) < 2
            ok &= quiet
            if not quiet:
                print(f"   ! {name}: false reading sweep on ordinary motion ({len(rows)} rows)")

    # the fovea is ADAPTIVE, not a fixed frame fraction: differently-scaled texts give different radii
    if "text1" in fovea_r and "text2" in fovea_r:
        adaptive = abs(fovea_r["text1"] - fovea_r["text2"]) > 3
        print(f"FOVEA adaptive: text1 r~{fovea_r['text1']:.0f} vs text2 r~{fovea_r['text2']:.0f}  -> {adaptive}")
        ok &= adaptive

    # SPACES — a synthetic read-map with two word-clusters and a wide gap: the scan jumps the gap with one
    # «space» fixation, and does NOT split the narrow between-letter gaps of one word.
    rm = np.zeros((60, 200))
    for cx in (20, 40, 60, 120, 140, 160):
        rm[15:55, cx - 8:cx + 8] = 1.0
    sc = reading_scan(rm)
    sp = [f for f in sc if f.get("space")]
    space_ok = len(sp) == 1 and 60 < sp[0]["x"] < 120
    print(f"SPACES : {len(sc)} fix, {len(sp)} space between the two words  -> {space_ok}")
    ok &= space_ok

    print("=" * 60)
    print(f"READING SCAN — the eye sweeps the letters in order: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
