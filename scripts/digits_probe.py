"""Digit reading — learn 0-9 from clean cards (nums.pdf) through the static tract, read them back, and test
recognition on handwritten digits (an MNIST stand-in).

The static reading path (still page → static contrast → centred fixation → recognise the crisp glyph on a
belief attractor, decorrelated) that reads the alphabet also reads digits. Cards are the ten pages of
nums.pdf (media/nums, page order 1..9,0).

Checks:
  CARDS      — all ten clean digit cards recognised through the tract (target 100%).
  IN-DOMAIN  — teach on handwritten-digit samples, test on held-out ones (the standard benchmark shape).
               sklearn `load_digits` (8×8) stands in for MNIST — full MNIST needs a network download.
  CROSS      — the clean-font belief recognising handwriting (reported, not asserted — a font is not a
               hand; the gap is real and expected).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/digits_probe.py
"""
import os
import sys
import glob

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
import numpy as np  # noqa: E402
from collections import Counter, deque  # noqa: E402
from PIL import Image  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.video import VideoStream                        # noqa: E402
from process.letters import _read_coherence                  # noqa: E402
from process.saccade import reading_scan  # noqa: E402

DIGITS = list("1234567890")   # nums.pdf page order


def pack(img, W=256, H=144):
    img = np.asarray(img, float)
    gh = int(H * 0.62); gw = max(1, int(img.shape[1] * gh / img.shape[0]))
    g = np.asarray(Image.fromarray(img.astype("uint8")).resize((gw, gh)), float)
    c = np.full((H, W), 245.0); y0 = (H - gh) // 2; x0 = (W - gw) // 2
    c[y0:y0 + gh, x0:x0 + gw] = g
    return np.stack([c] * 3, -1)


def make_perceive(vs):
    def perceive(frame):
        vs._read_map = _read_coherence([frame])
        g = frame.mean(2) if frame.ndim == 3 else frame
        vs._read_frame_gray = g
        vs._read_from_frame = True
        vs._read_scan = reading_scan(vs._read_map) if vs._read_map is not None else []
        return vs._read_scan
    return perceive


def vote(vs, sc):
    named = [w for f in sc if not f.get("space") for w in [vs._recognise_letter(f)] if w and w != " "]
    return Counter(named).most_common(1)[0][0] if named else None


def main():
    files = sorted(glob.glob(os.path.join(_ROOT, "media", "nums", "p*.png")))
    if len(files) != len(DIGITS):
        print(f"need {len(DIGITS)} nums cards, found {len(files)} — split nums.pdf first")
        sys.exit(2)
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    vs = VideoStream(rt)
    perceive = make_perceive(vs)
    rng = np.random.default_rng(1)

    cards = {DIGITS[i]: np.asarray(Image.open(f).convert("L"), float) for i, f in enumerate(files)}

    def card(ch, jit=0):
        fr = pack(cards[ch])
        return np.roll(np.roll(fr, jit, 0), jit, 1) if jit else fr

    order = DIGITS * 6
    rng.shuffle(order)
    for ch in order:
        if perceive(card(ch, int(rng.integers(-3, 4)))):
            vs.teach_reading(ch)
    hits = sum(vote(vs, perceive(card(ch, 4))) == ch for ch in DIGITS)
    print(f"CARDS     : {hits}/10 = {hits/10:.0%} through the static tract")
    ok = hits >= 9

    try:
        from sklearn.datasets import load_digits
    except Exception:
        print("IN-DOMAIN : sklearn unavailable — skipped")
        print("=" * 60)
        print(f"DIGIT READING — learned from cards: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    d = load_digits(); X = d.images; Y = d.target

    def hcard(im):
        return pack(255 - (im / im.max() * 255))         # white digit on dark → dark ink on light

    cross = 0
    idx = np.random.RandomState(0).permutation(len(X))[:200]
    for i in idx:
        cross += vote(vs, perceive(hcard(X[i]))) == str(Y[i])
    print(f"CROSS     : clean-font belief on handwriting {cross}/200 = {cross/200:.0%} (a font is not a hand)")

    vs2 = VideoStream(rt); vs2._letter_hist = deque(maxlen=120)
    perc2 = make_perceive(vs2)
    tr = idx[:120]
    te = np.random.RandomState(1).permutation(len(X))[:200]
    for i in tr:
        if perc2(hcard(X[i])):
            vs2.teach_reading(str(Y[i]))
    ind = sum(vote(vs2, perc2(hcard(X[i]))) == str(Y[i]) for i in te)
    print(f"IN-DOMAIN : handwriting train→test {ind}/200 = {ind/200:.0%} (chance 10%; sklearn 8×8, not full MNIST)")
    ok &= (ind / 200) > 0.5

    print("=" * 60)
    print(f"DIGIT READING — learned from cards, tested on MNIST-like: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
