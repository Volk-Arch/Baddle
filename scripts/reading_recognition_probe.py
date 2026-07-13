"""Letter recognition — after a named line is taught, the reading eye NAMES the glyphs it sweeps.

The reading arc (project-reading-motion-defined-20260713): the saccade sweeps a motion-defined text; each
fixation's decorrelated retinotopic foveal feature settles onto a letter attractor (belief). A glyph is
dominated by a common component (cos 0.84 → belief collapses, 3%); running-mean decorrelation lifts it
(probe: 92% on the alphabet). Here it runs through the LIVE path (feed_video_frame over media/text1): teach
the line, then read it back.

Checks:
  BEFORE — with nothing taught, the read line is all «□» (belief unsure, no false letters).
  TEACH  — teach_reading("SUP2CH") grounds glyphs to the current scan (returns >0 fed).
  READS  — after teaching, the read line is mostly NAMED (few «□»), and the named glyphs are drawn from
           the taught set (S/U/P/2/C/H) — it reads back what it was shown, in scan order.
  DECAY  — the teacher weight dropped below 1 (glyphs grounded → weight shifts off naming).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reading_recognition_probe.py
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

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.video import VideoStream  # noqa: E402


def frames_of(name, n=40):
    src = os.path.join(_ROOT, "media", name + ".mp4")
    if not os.path.exists(src):
        return None
    d = tempfile.mkdtemp(prefix="recogprobe_")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2", "-i", src, "-t", "1.6",
                    "-vf", "scale=256:144", "-r", "30", os.path.join(d, "%03d.png")], check=True)
    fs = sorted(glob.glob(os.path.join(d, "*.png")))
    return [np.asarray(Image.open(f).convert("RGB")) for f in fs[:n]]


def main():
    fr = frames_of("text1")
    if not fr or len(fr) < 20:
        print("no frames for text1 — skipped")
        sys.exit(2)
    taught = "SUP2CH"
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    vs = VideoStream(rt)

    # warm the scan up (build the read-map + scan)
    for f in fr:
        vs.feed_frame(f)
    ok = True

    before = vs.read_line()
    all_boxes = bool(before) and all(c in "□ " for c in before)
    print(f"BEFORE : read line {before!r}  (all unsure? {all_boxes})")
    ok &= (before == "" or all_boxes)

    fed = vs.teach_reading(taught)
    print(f"TEACH  : fed {fed} glyphs from {taught!r}  concepts={sorted(vs._letter_concepts.concepts())}")
    ok &= fed > 0

    # read the full clip again so the scan is the same stable sweep, now recognised with the taught field
    for f in fr:
        vs.feed_frame(f)
    line = vs.read_line()
    named = [c for c in line if c not in "□ "]
    from_set = sum(1 for c in named if c.upper() in taught)
    box_frac = line.count("□") / max(1, len(line))
    print(f"READS  : read line {line!r}  named={len(named)} in-set={from_set} box_frac={box_frac:.2f}")
    reads = len(named) >= 3 and from_set >= max(1, int(0.6 * len(named))) and box_frac < 0.6
    ok &= reads
    if not reads:
        print("   ! expected mostly-named glyphs drawn from the taught set")

    decayed = vs._read_teacher_w < 1.0
    print(f"DECAY  : teacher weight {vs._read_teacher_w:.2f}  (<1? {decayed})")
    ok &= decayed

    print("=" * 60)
    print(f"LETTER RECOGNITION — taught, then read back: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
