"""Object forms — the substrate learns how NAMED things look, draws them from memory, recognises them
when shown, and is HONEST about what it has never seen. Letters were the first case (learn_cards); this
generalises to shapes/objects: `teach_form(name, frame)` imprints a DRAWABLE form (`_object_forms`, so the
hand draws it with no copy present) AND a recognition concept (its own store, so the eye NAMES it). What it
was never shown, it can't draw or name — «не знаю, как это выглядит» (Igor: «пусть честно отвечает»).

This closes «нарисуй кота»: if the substrate has seen a cat, it draws it; else it says it doesn't know —
instead of silently writing the word. And it answers Igor's «с выученным алфавитом он должен распознать
secret.jpg»: the shapes there (star/circle/square/triangle) become nameable once learned.

Checks:
  KNOW   — knows the forms it was taught; does NOT claim to know an unseen thing.
  DRAW   — draws a taught shape FROM MEMORY (no copy present).
  NAME   — recognises each taught shape when shown; an unlearned shape reads as «не знаю» (low score).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_forms_probe.py
"""
import os
import sys
import glob
import random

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
NAMES = ["звезда", "круг", "квадрат", "треугольник"]


def card(files, ch, W=256, H=144):
    img = np.asarray(Image.open(files[ALPHA.index(ch)]).convert("L"), float)
    gh = int(H * 0.66); gw = max(1, int(img.shape[1] * gh / img.shape[0]))
    g = np.asarray(Image.fromarray(img.astype("uint8")).resize((gw, gh)), float)
    c = np.full((H, W), 245.0); y0 = (H - gh) // 2; x0 = (W - gw) // 2
    c[y0:y0 + gh, x0:x0 + gw] = g
    return np.stack([c] * 3, -1)


def shape_card(idx, jit=0, W=200, H=160):
    """Crop one of the 4 shapes from secret.jpg, centred on a light page (one shape per frame)."""
    full = np.asarray(Image.open(os.path.join(_ROOT, "media", "secret.jpg")).convert("L"), float)
    Wt = full.shape[1]
    crop = full[:, int(Wt * idx / 4):int(Wt * (idx + 1) / 4)]
    g = np.asarray(Image.fromarray(crop.astype("uint8")).resize((int(W * 0.7), int(H * 0.7))), float)
    c = np.full((H, W), 245.0)
    y0 = (H - g.shape[0]) // 2 + jit; x0 = (W - g.shape[1]) // 2 + jit
    c[max(0, y0):y0 + g.shape[0], max(0, x0):x0 + g.shape[1]] = g[:H - max(0, y0), :W - max(0, x0)]
    return np.stack([c] * 3, -1)


def main():
    files = sorted(glob.glob(os.path.join(_ROOT, "media", "abc", "p*.png")))
    if not os.path.exists(os.path.join(_ROOT, "media", "secret.jpg")) or len(files) != len(ALPHA):
        print("need media/abc deck + media/secret.jpg")
        sys.exit(2)
    rt = Runtime(auto_load=False); rt.hrv_sim.enabled = False
    vs = VideoStream(rt)
    vs.learn_cards([(c, card(files, c)) for c in ALPHA], passes=6)

    rng = random.Random(1)
    order = [(i, nm) for _ in range(4) for i, nm in enumerate(NAMES)]
    rng.shuffle(order)
    jr = np.random.default_rng(1)
    for i, nm in order:
        vs.teach_form(nm, shape_card(i, jit=int(jr.integers(-3, 4))))

    know_ok = (vs.knows_form("треугольник") and vs.knows_form("А")
               and not vs.knows_form("кот") and not vs.knows_form("дракон"))
    print(f"KNOW : taught shapes + letters known; cat/dragon honestly unknown — {'OK' if know_ok else 'FAIL'}")

    draw_ok = all(bool(vs.draw(letter=nm)) for nm in NAMES)
    print(f"DRAW : all 4 shapes drawn from memory — {'OK' if draw_ok else 'FAIL'}")

    hits = 0
    for i, nm in enumerate(NAMES):
        got, sc = vs.recognise_form(shape_card(i, jit=5))
        hits += (got == nm)
    unseen, usc = vs.recognise_form(card(files, "Ж"))         # a letter card is not a taught shape
    name_ok = hits >= 3 and unseen is None
    print(f"NAME : {hits}/4 shapes recognised when shown; unlearned → «{unseen}» (score {usc:.2f}) — {'OK' if name_ok else 'FAIL'}")

    ok = know_ok and draw_ok and name_ok
    print("=" * 60)
    print(f"OBJECT FORMS — draws/knows what it has seen, honest about the rest: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
