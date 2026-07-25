"""word_reading_probe — WHERE THE LIVE READING INPUT STOPS (measurement, not a gate).

⊘ RESULT (07-25): the tract does NOT close on isolated-letter training, and the probe exists to hold
that boundary with numbers rather than leave it inviting. On rendered proportional words:
  · reading_scan yields ONE MORE fixation than there are letters, every time (кот 4/3, окно 5/4,
    молоко 8/6) — it was built for a card with a single glyph, where letters are already separate;
  · and no letter is recognised correctly inside a word, though all 6 were learned perfectly from
    cards — the foveal feature of a letter learned ALONE takes in its neighbours once it sits in a
    word. This is the word-superiority effect from its other side.
⊗ The fix is NOT a segmenter (roadmap forbids it: «зрелый путь = абстракция выше»). Two honest ways
  out, both untried: members = the FIXATIONS as they come (a word is whatever cluster recurs
  together, and touching letters are never cut) with the name coming from a vocabulary prior
  (`teach_words`); or a letter organ trained on letters IN words, so its feature survives company.
⊙ The rung itself is unaffected and stays green on given letters — `word_chunk_probe` 6/6.


`word_chunk_probe` holds the rung itself (order, self-naming, whole-word recognition, unfold) but
feeds it letters that were already recognised. This one closes the tract end to end, the way the eye
actually meets text:

    rendered page → _read_coherence (ink contrast) → reading_scan (a fixation per glyph)
                  → _recognise_letter (the letter organ) → see_word (the chunk over letters-in-place)

  1 · the eye LEARNS its letters from rendered cards (the existing static reading tract).
  2 · a printed WORD is scanned and its letters come back in the right order — the input the rung needs.
  3 · reading the same word a few times SETTLES it: an address forms and names itself.
  4 · a settled word is then recognised WHOLE from the page (the mature reader's fast path).
  5 · CONTROL — a word the eye never read is not claimed as one of the known ones.

Glyphs are RENDERED locally (PIL + a system font): Cyrillic, proportional, real kerning, any size.
MNIST/EMNIST would be the wrong data — Latin digits/letters, and none of the proportional spacing
that this whole item is about.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/word_reading_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from process.saccade import reading_scan  # noqa: E402
from process.video import VideoStream, _read_coherence  # noqa: E402

WORDS = ["кот", "ток", "молоко", "окно"]
# ONE glyph size for teaching and for reading: the tract warns that a feature/size mismatch
# mis-recognises, and a letter learned big is not the same feature as the same letter in a word.
GLYPH = 64
ALPHA = sorted({c for w in WORDS for c in w})


def _font(size):
    for name in ("arial.ttf", "calibri.ttf", "segoeui.ttf", "times.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def page(text, size=64, W=256, H=144, jit=0):
    """Ink on a light page — proportional, kerned, at reading size."""
    img = Image.new("L", (W, H), 245)
    d = ImageDraw.Draw(img)
    f = _font(size)
    try:
        box = d.textbbox((0, 0), text, font=f)
        tw, th = box[2] - box[0], box[3] - box[1]
        x, y = (W - tw) // 2 - box[0] + jit, (H - th) // 2 - box[1] + jit
    except Exception:
        x, y = W // 4, H // 3
    d.text((x, y), text, fill=20, font=f)
    return np.stack([np.asarray(img, float)] * 3, -1)


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    vs = rt._video_stream = VideoStream(rt)
    fails = []

    def perceive(frame):
        vs._read_map = _read_coherence([frame])
        vs._read_frame_gray = frame.mean(2) if frame.ndim == 3 else frame
        vs._read_from_frame = True
        vs._read_scan = reading_scan(vs._read_map) if vs._read_map is not None else []
        return vs._read_scan

    # ═══ 1 · the eye learns its letters from rendered cards ═══
    print("=== 1 · the eye learns its letters (rendered cards, the static reading tract) ===")
    rng = np.random.default_rng(3)
    order = ALPHA * 6
    rng.shuffle(order)
    for ch in order:
        if perceive(page(ch, size=GLYPH, jit=int(rng.integers(-3, 4)))):
            vs.teach_reading(ch)
    taught = len(vs._letter_concepts.concepts())
    print(f"   taught {taught}/{len(ALPHA)} letters: {''.join(ALPHA)}")
    s1 = taught == len(ALPHA)
    print(f"   {_ok(s1)} — the letter organ knows the alphabet these words are made of\n")
    if not s1:
        fails.append(f"1: only {taught}/{len(ALPHA)} letters learned")

    def read_page(word, jit=0):
        """The tract: page → fixations → letters, in scan order."""
        sc = perceive(page(word, size=GLYPH, jit=jit))
        out = []
        for f in sc:
            if f.get("space"):
                continue
            w = vs._recognise_letter(f)
            if w and w != " ":
                out.append(w)
        return out

    # ═══ 2 · a printed word is scanned into its letters, IN ORDER ═══
    print("=== 2 · a printed word is scanned into letters, in reading order ===")
    seen = {w: read_page(w) for w in WORDS}
    for w, got in seen.items():
        n_fix = len([f for f in perceive(page(w, size=GLYPH)) if not f.get("space")])
        print(f"   {w:8} → {got}   ({n_fix} fixations for {len(w)} letters)")
    exact = sum(1 for w, got in seen.items() if "".join(got) == w)
    s2 = exact >= 2
    print(f"   {_ok(s2)} — {exact}/{len(WORDS)} words came back letter-perfect off the page\n")
    if not s2:
        fails.append(f"2: only {exact}/{len(WORDS)} words scanned correctly")

    # ═══ 3 · reading it a few times SETTLES the word — and it names itself ═══
    print("=== 3 · read a few times → the word settles and names ITSELF ===")
    target = next((w for w in WORDS if "".join(seen[w]) == w), None)
    if target is None:
        print("   [SKIP] no word was read cleanly enough to settle\n")
        fails.append("3: no clean word to settle")
    else:
        out = None
        for i in range(12):
            out = rt.see_word(read_page(target, jit=int(rng.integers(-2, 3))))
        print(f"   {target} → key {out['key']}")
        print(f"           name {out['word']!r}   words known {out['n_words']}")
        s3 = out["word"] == target
        print(f"   {_ok(s3)} — the page taught a word, and the word read its own name off its letters\n")
        if not s3:
            fails.append(f"3: settled as {out['word']!r}, expected {target!r}")

        # ═══ 4 · WHOLE-word recognition straight from the page ═══
        print("=== 4 · the settled word is recognised WHOLE from the page ===")
        got, simv = rt.read_word(read_page(target, jit=2))
        print(f"   {target} (fresh look) → {got!r} ({simv:+.3f})")
        s4 = got == target
        print(f"   {_ok(s4)} — the mature reader's fast path, off real ink\n")
        if not s4:
            fails.append(f"4: whole-word read gave {got!r}")

    # ═══ 5 · CONTROL — a word never read is not claimed ═══
    print("=== 5 · control — a word the eye never read is not claimed as a known one ===")
    got_x, sim_x = rt.read_word(read_page("сток"))
    known = {w for w in WORDS}
    print(f"   сток (never settled) → {got_x!r} ({sim_x:+.3f})")
    s5 = got_x not in known
    print(f"   {_ok(s5)} — no forced guess onto a familiar word\n")
    if not s5:
        fails.append(f"5: an unread word was claimed as {got_x!r}")

    print("=== verdict ===")
    if not fails:
        print("  ⊙ THE TRACT CLOSES: ink → fixations → letters → WORD. Nothing in the chain is new —")
        print("    the reading scan and the letter organ were already there, and the word rung sits on")
        print("    top of them as the same accretion one floor up. The glyphs are rendered locally, so")
        print("    the alphabet is Cyrillic and the spacing is proportional — which is the thing this")
        print("    item was about, and the thing a digit dataset could not have provided.")
        return 0
    print("  ⊘ THE WALL, held with numbers (this is the probe's job, not a regression):")
    for f in fails:
        print(f"    · {f}")
    print("    A letter learned ALONE does not survive company, and the scan cuts a word into one")
    print("    more piece than it has letters. Not to be fixed with a segmenter — either the members")
    print("    become the fixations themselves (+ a vocabulary prior for the name), or the letter")
    print("    organ learns its letters INSIDE words. The rung above is green either way.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
