"""Predictive reading — the brain is a PREDICTOR: a word read with letter-noise settles to the nearest
KNOWN word (top-down word prior correcting bottom-up letter noise), «прЯвет»→«привет». And a NON-word
must stay a non-word — the prior corrects plausible noise, it doesn't hallucinate a word from gibberish.

Before this, reading was purely bottom-up: each letter settled to its nearest attractor in isolation, no
word-level prior (audit 2026-07-14). `VideoStream.teach_words` seeds the prior (the substrate also knows
the words it writes + its own vocabulary); `read_corrected` reads through it.

Checks:
  CORRECT  — noisy reads of KNOWN words snap to the right word (incl. hard 3-letters-wrong cases).
  SAFE     — gibberish / unknown strings are NOT forced onto a word.
  E2E      — the substrate writes a word, reads its own rough hand back, and the prior fixes it.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reading_predictive_probe.py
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
from PIL import Image  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.video import VideoStream  # noqa: E402

ALPHA = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")


def card(files, ch, W=256, H=144):
    img = np.asarray(Image.open(files[ALPHA.index(ch)]).convert("L"), float)
    gh = int(H * 0.66); gw = max(1, int(img.shape[1] * gh / img.shape[0]))
    g = np.asarray(Image.fromarray(img.astype("uint8")).resize((gw, gh)), float)
    c = np.full((H, W), 245.0); y0 = (H - gh) // 2; x0 = (W - gw) // 2
    c[y0:y0 + gh, x0:x0 + gw] = g
    return np.stack([c] * 3, -1)


def main():
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    vs = VideoStream(rt)
    vs.teach_words(["привет", "пока", "спасибо", "кот", "дом", "мама", "море",
                    "свобода", "вода", "рука", "нос", "лес", "сон", "день"])

    # CORRECT — noisy reads (1–3 wrong letters) of known words → the right word
    noisy = [("прЯвет", "привет"), ("ГРЯЪЕТ", "привет"), ("СЪОЗОДЁ", "свобода"),
             ("коТ", "кот"), ("доН", "дом"), ("мАмА", "мама"), ("моРе", "море")]
    ch = sum(vs._correct_word(n).lower() == t for n, t in noisy)
    corr_ok = ch == len(noisy)
    print(f"CORRECT: {ch}/{len(noisy)} noisy reads settled to the known word"
          + ("" if corr_ok else "  " + str([(n, vs._correct_word(n)) for n, t in noisy if vs._correct_word(n).lower() != t])))

    # SAFE — gibberish must NOT be forced onto a word
    junk = ["ыфячвп", "щшгжё", "ЪЁ", "жжххцц"]
    kept = sum(vs._correct_word(j) == j for j in junk)
    safe_ok = kept == len(junk)
    print(f"SAFE   : {kept}/{len(junk)} non-words left uncorrected"
          + ("" if safe_ok else "  " + str([(j, vs._correct_word(j)) for j in junk if vs._correct_word(j) != j])))

    # E2E — write a word, read the rough hand back through the prior
    files = sorted(glob.glob(os.path.join(_ROOT, "media", "abc", "p*.png")))
    e2e_ok = True
    if len(files) == len(ALPHA):
        vs.learn_cards([(c, card(files, c)) for c in ALPHA], passes=6)
        e2e = ["ПРИВЕТ", "СВОБОДА", "МОРЕ"]
        hits = 0
        for w in e2e:
            vs.write(w)
            hits += (vs.read_drawing().strip().upper().replace(" ", "") == w)
        e2e_ok = hits >= 2
        print(f"E2E    : {hits}/{len(e2e)} written words read back correctly through the prior (raw per-letter is noisy)")
    else:
        print("E2E    : skipped (no abc deck)")

    ok = corr_ok and safe_ok and e2e_ok
    print("=" * 60)
    print(f"PREDICTIVE READING — a word prior corrects letter noise: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
