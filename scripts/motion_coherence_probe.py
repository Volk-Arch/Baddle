"""Motion-coherence layer — verify it LIFTS a motion-defined form without phantoming a plain scene.

The reading arc (project-reading-motion-defined-20260713): a glyph made of coherently-moving noise has
NO static edge, so `_temporal_activity`'s motion ENERGY fires equally on figure and ground — the form is
invisible. `_motion_coherence` adds the MT «does the neighbourhood move together» readout, which lifts the
form out. This must NOT phantom-segment an ordinary moving object (energy already binds it) — the two
signals AGREE on a plain object and only DIVERGE on a motion-defined one.

Checks, over media/*.mp4 (ffmpeg extracts frames; main venv has PIL+scipy, no cv2):
  READS   — on text1/text2 (motion-defined) the coherence layer is PRESENT (a compact coherent figure)
            where the energy path finds no compact figure (only whole-field flicker).
  NO-PHANTOM — on milk/catdogs/face (ordinary motion) coherence adds ~no object outside the energy
            movers: its figure sits INSIDE where motion already is (overlap high), so _segment_objects
            gains no phantom.
  ENERGY-INTACT — the ordinary scenes still segment ≥1 mover (the energy path is untouched).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/motion_coherence_probe.py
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
    _temporal_activity, _motion_coherence, _segment_objects, _mask_components,
)

MOTION_DEFINED = ["text1", "text2"]
ORDINARY = ["milk", "catdogs", "face"]
WIN = 8            # the live activity_window


def frames_of(name, n=WIN):
    """Extract a short egomotion-free window (ffmpeg) → list of greyscale arrays. Static-camera clips,
    so no warp needed for the probe (the live path egomotion-compensates; these have no camera move)."""
    src = os.path.join(_ROOT, "media", name + ".mp4")
    if not os.path.exists(src):
        return None
    d = tempfile.mkdtemp(prefix="cohprobe_")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2", "-i", src, "-t", "1",
                    "-vf", "scale=256:144", "-r", "30", os.path.join(d, "%03d.png")],
                   check=True)
    fs = sorted(glob.glob(os.path.join(d, "*.png")))[:n]
    return [np.asarray(Image.open(f).convert("L"), float) for f in fs]


def energy_union(frames):
    """The figure area the ENERGY path alone binds (union of temporal-activity movers)."""
    ms = _temporal_activity(frames)
    if not ms:
        return np.zeros(frames[0].shape, bool)
    u = ms[0].copy()
    for m in ms[1:]:
        u |= m
    return u


def main():
    ok = True
    print(f"{'clip':10s} {'coh present':11s} {'coh figfrac':11s} {'energy compact':14s} {'coh∉energy':10s}")
    for name in MOTION_DEFINED + ORDINARY:
        fr = frames_of(name)
        if not fr or len(fr) < 3:
            print(f"{name:10s} — no frames (missing clip?), skipped")
            continue
        coh = _motion_coherence(fr)
        coh_movers = _mask_components(coh, thr_k=0.5) if coh is not None else []
        figfrac = float(sum(int(m.sum()) for m in coh_movers) / coh.size) if coh_movers else 0.0
        present = bool(coh_movers) and figfrac > 0.02

        e_union = energy_union(fr)
        e_movers = _temporal_activity(fr)
        # «compact» energy figure = a mover that is a real blob, not the whole flickering field
        e_compact = any(0.01 < float(m.sum()) / m.size < 0.6 for m in e_movers)
        # coherence figure area NOT covered by energy motion (phantom risk on ordinary scenes)
        coh_area = np.zeros(fr[0].shape, bool)
        for m in coh_movers:
            coh_area |= m
        outside = (float((coh_area & ~e_union).sum()) / max(1, int(coh_area.sum()))) if coh_area.any() else 0.0

        print(f"{name:10s} {str(present):11s} {figfrac:<11.3f} {str(e_compact):14s} {outside:<10.2f}")

        if name in MOTION_DEFINED:
            # the form must be READ by coherence where energy sees no compact figure
            good = present and not e_compact
            ok &= good
            if not good:
                print(f"   ! {name}: expected coherence-present & energy-blind, got present={present} e_compact={e_compact}")
        else:
            # ordinary: coherence must not phantom — its figure sits mostly INSIDE the energy motion,
            # and the energy path still finds its object
            no_phantom = outside < 0.5
            ok &= (no_phantom and e_compact)
            if not (no_phantom and e_compact):
                print(f"   ! {name}: phantom/energy check — coh∉energy={outside:.2f} e_compact={e_compact}")

    print("=" * 60)
    print(f"MOTION COHERENCE — lifts the form, no phantom: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
