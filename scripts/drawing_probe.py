"""Drawing closes sight→hand→sight — the eye reads its own hand, FROM MEMORY.

The hand DRAWS a held wave as a pen trajectory, the motor twin of reading aloud: where the voice
unrolls a held phonetic wave into audio the ear hears back, the pen unrolls a held VISUAL wave into
ink the eye reads back. Learning the alphabet from cards IMPRINTS each glyph's drawable form (its
dense edge-energy field — the shape-memory, a separate trace from the belief recognition key, which
is a blob if reconstructed). Then the hand draws a letter FROM MEMORY, no card in front of it (as a
human writes «А» without a copy), and the ink is fed back through the reading eye. If the eye reads
the pen's own glyph as the same letter, drawing is real and closed.

Checks:
  TAUGHT   — the eye learns the alphabet from cards (reading side) AND imprints drawable forms.
  MEMORY   — for each test letter: draw(letter) from the imprinted form → feed the ink back →
             recognise. Target ≥ 60% (last run 69%; misses are shape-similar confusions on small
             glyphs, not the mechanism — Б↔З, Г↔Т).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drawing_probe.py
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
from collections import Counter  # noqa: E402
from PIL import Image  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.video import VideoStream                        # noqa: E402
from process.letters import _read_coherence                  # noqa: E402
from process.saccade import reading_scan  # noqa: E402

ALPHA = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
TEST = list("АБВГТОИНКРСУПЛЕМ")


def card(files, ch, jit=0, W=256, H=144):
    img = np.asarray(Image.open(files[ALPHA.index(ch)]).convert("L"), float)
    gh = int(H * 0.66)
    gw = max(1, int(img.shape[1] * gh / img.shape[0]))
    g = np.asarray(Image.fromarray(img.astype("uint8")).resize((gw, gh)), float)
    canvas = np.full((H, W), 245.0)
    y0 = (H - gh) // 2 + jit
    x0 = (W - gw) // 2 + jit
    canvas[max(0, y0):y0 + gh, max(0, x0):x0 + gw] = g[:H - max(0, y0), :W - max(0, x0)]
    return np.stack([canvas] * 3, -1)


def perceive(vs, frame):
    """Attend a still page — the static read-map + a centred fixation on each glyph."""
    vs._read_map = _read_coherence([frame])
    g = frame.mean(2) if frame.ndim == 3 else frame
    vs._read_frame_gray = g
    vs._read_from_frame = True
    vs._read_scan = reading_scan(vs._read_map) if vs._read_map is not None else []
    return vs._read_scan


def recognise(vs, frame):
    sc = perceive(vs, frame)
    named = [w for f in sc if not f.get("space")
             for w in [vs._recognise_letter(f)] if w and w != " "]
    return Counter(named).most_common(1)[0][0] if named else None


def ink_to_page(ink_u8, W=256, H=144):
    """Render the pen's ink as a still page (dark ink on a light field) the reading eye can attend."""
    ih, iw = ink_u8.shape
    gh = int(H * 0.7)
    gw = max(1, int(iw * gh / ih))
    g = np.asarray(Image.fromarray(ink_u8).resize((gw, gh)), float)
    page = np.full((H, W), 245.0)
    y0 = (H - gh) // 2
    x0 = (W - gw) // 2
    page[y0:y0 + gh, x0:x0 + gw] = 245.0 - g[:H - y0, :W - x0]
    return np.stack([page] * 3, -1)


def main():
    files = sorted(glob.glob(os.path.join(_ROOT, "media", "abc", "p*.png")))
    if len(files) != len(ALPHA):
        print(f"need {len(ALPHA)} abc cards, found {len(files)} — run the pdf split")
        sys.exit(2)
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    vs = VideoStream(rt)

    # learn the alphabet from cards — teaches READING and imprints each glyph's DRAWABLE form (shape-memory)
    deck = [(ch, card(files, ch)) for ch in ALPHA]
    taught = vs.learn_cards(deck, passes=6)
    forms = len(vs._letter_forms)
    print(f"TAUGHT : {taught}/{len(ALPHA)} glyphs · {forms} drawable forms imprinted")
    ok = taught == len(ALPHA) and forms == len(ALPHA)

    hits = 0
    miss = []
    for ch in TEST:
        d = vs.draw(ch)                        # draw FROM MEMORY — no card in front of the eye
        ink = vs.drawing_ink()
        if ink is None:
            miss.append(f"{ch}->∅")
            continue
        pred = recognise(vs, ink_to_page(ink))  # feed the drawing back to the reading eye
        hits += (pred == ch)
        if pred != ch:
            miss.append(f"{ch}->{pred}")
    acc = hits / len(TEST)
    print(f"MEMORY : {hits}/{len(TEST)} = {acc:.0%} — the eye reads its own hand, drawn from memory"
          + (f"  miss: {miss}" if miss else ""))
    ok &= acc >= 0.60

    # WRITE — the hand spells whole WORDS from memory (composition of the letter forms), and the eye reads
    # the written line back. Exact word read-back COMPOUNDS the per-letter tolerance (~0.69^len), so it's
    # reported, not gated hard; the gate is just that the pipe writes AND at least one word reads back — the
    # segmentation of connected hand-writing is the reading frontier, not the hand's.
    # ⊙ Список СЛОВ — ручкой, а не зашитым: чтение буквы и чтение слова могут расходиться (рамка
    # Игоря 08-03), и на трёх словах такое расхождение неотличимо от одного случайного попадания.
    words = [w for w in os.environ.get("DRAW_WORDS", "КОТ,ДОМ,МАМА").split(",") if w]
    wh = 0
    wr = []
    for w in words:
        d = vs.write(w)
        read = vs.read_drawing().strip()          # the eye reads the written line back
        wrote = bool(d) and d.get("strokes", 0) > 0
        wh += (read.upper().replace(" ", "") == w)
        wr.append(f"{w}->{read or '∅'}")
    print(f"WRITE  : {wh}/{len(words)} words read back exactly (per-letter bound ~0.69^len) — {wr}")
    ok &= wh >= 1 and bool(vs.write('КОТ'))

    print("=" * 60)
    print(f"DRAWING — sight→hand→sight, from memory: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
