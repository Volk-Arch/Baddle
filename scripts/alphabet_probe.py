"""Static alphabet reading — the eye learns the whole Russian alphabet from clean cards and reads it back,
WITHOUT movement (Igor: «а как человек распознаёт без движения?»).

Reading is static-first, as a human reads a page: `_read_coherence` on a still field returns the STATIC
contrast map (dark ink → bright); `reading_scan` centres one fixation on each glyph (letters separate on a
clean page); `_letter_feature` recognises on the CLEAN frame (the crisp glyph itself), decorrelated, onto a
belief attractor. Motion (MT) is the overlay for a moving field, not the gate.

Cards: media/abc/*.png (one letter per page, split from Igor's abc.pdf).

Checks:
  TAUGHT   — all 33 glyphs grounded.
  READS    — after teaching, each card is recognised through the tract (static read-map → centred fixation
             → clean-frame feature → belief). Target ≥ 90% (the organ hit 100% at last run).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/alphabet_probe.py
"""
import os
import sys
import glob

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
import math  # noqa: E402
import numpy as np  # noqa: E402
from collections import Counter  # noqa: E402
from PIL import Image  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.video import VideoStream                        # noqa: E402
from process.letters import _read_coherence                  # noqa: E402
from process.saccade import reading_scan  # noqa: E402

ALPHA = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")


def card(files, ch, jit=0, W=1024, H=576, cap_deg=4.0, fov_deg=90.0):
    """Буква, предъявленная В ФИЗИЧЕСКОМ УГЛОВОМ РАЗМЕРЕ, а не «во всё поле зрения».

    ⊗⊗⊗⊗ ПРЕЖНЯЯ КАРТОЧКА БЫЛА 256×144 С ГЛИФОМ НА 66% ВЫСОТЫ — то есть буква занимала **~40°**
    поля при пикселе в 0.35°. Человек за столом видит букву под 0.3-0.5°, флешкарту в вытянутой
    руке — под ~10°; сорока градусов не бывает нигде. И «100%», которые старый орган на ней брал,
    куплены `_canonical_glyph` — пересчётом патча к постоянным 24 px, то есть орган ДЕЛАЛ ВИД, что
    буква всегда одного размера. Соперник, который не может проиграть, потому что установка
    построена вокруг него.
    ⊙ Мерено на честном предъявлении (1024×576, 90°): глаз читает **100% от 0.6° до 32°**, хоть
    в сплошном тексте, хоть отдельным листом. Ниже 0.5° кончается ИСТОЧНИК (3 пикселя на букву),
    а не глаз. 4° — середина этого диапазона.
    """
    f = (W * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    gh = max(6, int(round(2.0 * f * math.tan(math.radians(cap_deg) * 0.5))))
    img = np.asarray(Image.open(files[ALPHA.index(ch)]).convert("L"), float)
    gw = max(1, int(img.shape[1] * gh / img.shape[0]))
    g = np.asarray(Image.fromarray(img.astype("uint8")).resize((gw, gh)), float)
    canvas = np.full((H, W), 245.0)
    y0 = (H - gh) // 2 + jit
    x0 = (W - gw) // 2 + jit
    canvas[max(0, y0):y0 + gh, max(0, x0):x0 + gw] = g[:H - max(0, y0), :W - max(0, x0)]
    return np.stack([canvas] * 3, -1)


def main():
    files = sorted(glob.glob(os.path.join(_ROOT, "media", "abc", "p*.png")))
    if len(files) != len(ALPHA):
        print(f"need {len(ALPHA)} abc cards, found {len(files)} — run the pdf split")
        sys.exit(2)
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    vs = VideoStream(rt)

    def perceive(frame):
        vs._read_map = _read_coherence([frame])          # still field → static contrast map
        g = frame.mean(2) if frame.ndim == 3 else frame
        vs._read_frame_gray = g
        vs._read_from_frame = True                       # a still page → recognise the crisp glyph itself
        vs._read_scan = reading_scan(vs._read_map) if vs._read_map is not None else []
        return vs._read_scan

    rng = np.random.default_rng(1)
    order = ALPHA * 6
    rng.shuffle(order)
    for ch in order:
        if perceive(card(files, ch, int(rng.integers(-3, 4)))):
            vs.teach_reading(ch)
    taught = len(vs._letter_concepts.concepts())
    print(f"TAUGHT : {taught}/{len(ALPHA)} glyphs")
    ok = taught == len(ALPHA)

    hits = 0
    miss = []
    for ch in ALPHA:
        sc = perceive(card(files, ch, 5))
        named = [w for f in sc if not f.get("space") for w in [vs._recognise_letter(f)] if w and w != " "]
        pred = Counter(named).most_common(1)[0][0] if named else None
        hits += (pred == ch)
        if pred != ch:
            miss.append(f"{ch}->{pred}")
    acc = hits / len(ALPHA)
    print(f"READS  : {hits}/{len(ALPHA)} = {acc:.0%} through the static tract"
          + (f"  miss: {miss}" if miss else ""))
    ok &= acc >= 0.90

    print("=" * 60)
    print(f"STATIC ALPHABET — learned from cards, read back: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
