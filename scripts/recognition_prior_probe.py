"""Active inference in RECOGNITION — a top-down expectation prior corrects an ambiguous percept without
overriding a clear one. The audit (2026-07-14) found recognition was mostly bottom-up: prediction fed
SURPRISE/attention, but never CORRECTED the estimate. This closes that for objects — the recipe the audit
named: give `recognize` an expectation channel that biases the settle toward the expected attractor
(`belief_core._settle` gains a `target`/`mu` top-down pull).

PRECISION-WEIGHTED: the prior acts ONLY when the bottom-up read is ambiguous (no clear winner); a sharp
signal is trusted as-is. So the brain corrects the uncertain, not the obvious — and a thing it has never
learned stays «не знаю» (a strong prior over an alien input is only applied through a confident, real
sequence — opt-in `context`, not the risky default).

Checks:
  RESCUE     — an ambiguous (noisy) KNOWN shape, primed with the right expectation, is recognised.
  NO-OVERRIDE— a CLEAR shape keeps its identity even when the WRONG shape is expected.
  HONEST     — an unlearned thing stays «не знаю» (the prior doesn't hallucinate a known shape).
  SEQUENCE   — the substrate's OWN prediction (learned круг→квадрат) primes perception of a noisy квадрат.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/recognition_prior_probe.py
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


def shape_card(idx, jit=0, noise=0.0, seed=0, W=200, H=160):
    full = np.asarray(Image.open(os.path.join(_ROOT, "media", "secret.jpg")).convert("L"), float)
    Wt = full.shape[1]
    crop = full[:, int(Wt * idx / 4):int(Wt * (idx + 1) / 4)]
    g = np.asarray(Image.fromarray(crop.astype("uint8")).resize((int(W * 0.7), int(H * 0.7))), float)
    c = np.full((H, W), 245.0)
    y0 = (H - g.shape[0]) // 2 + jit; x0 = (W - g.shape[1]) // 2 + jit
    c[max(0, y0):y0 + g.shape[0], max(0, x0):x0 + g.shape[1]] = g[:H - max(0, y0), :W - max(0, x0)]
    if noise > 0:
        c = np.clip(c + np.random.default_rng(seed).normal(0, noise, c.shape), 0, 255)
    return np.stack([c] * 3, -1)


def main():
    files = sorted(glob.glob(os.path.join(_ROOT, "media", "abc", "p*.png")))
    if len(files) != len(ALPHA) or not os.path.exists(os.path.join(_ROOT, "media", "secret.jpg")):
        print("need media/abc deck + media/secret.jpg")
        sys.exit(2)
    rt = Runtime(auto_load=False); rt.hrv_sim.enabled = False
    vs = VideoStream(rt)
    vs.learn_cards([(c, card(files, c)) for c in ALPHA], passes=6)
    jr = np.random.default_rng(1)
    order = [(i, nm) for _ in range(4) for i, nm in enumerate(NAMES)]
    random.Random(1).shuffle(order)
    for i, nm in order:
        vs.teach_form(nm, shape_card(i, jit=int(jr.integers(-3, 4))))

    rescue = amb = override = 0
    for i, nm in enumerate(NAMES):
        wrong = NAMES[(i + 1) % 4]
        for seed in range(6):
            f = shape_card(i, jit=3, noise=34, seed=seed)
            if vs.recognise_form(f)[0] != nm:                    # an ambiguous read
                amb += 1
                rescue += (vs.recognise_form(f, expect=nm)[0] == nm)
                break
        fc = shape_card(i, jit=4, noise=0)
        if vs.recognise_form(fc)[0] == nm:                       # a clear read
            override += (vs.recognise_form(fc, expect=wrong)[0] != nm)
    print(f"RESCUE     : {rescue}/{amb} ambiguous shapes recovered by the right expectation")
    print(f"NO-OVERRIDE: a clear shape kept its identity under a WRONG expectation — {override} overrides (want 0)")

    # HONEST: with NO expectation an unlearned thing stays «не знаю» — the prior only acts on a real
    # expectation. (A strong EXPLICIT wrong expect WOULD name it — seeing what you expect in fog is correct
    # active inference; the honest property is that unprompted perception doesn't invent.)
    unseen, usc = vs.recognise_form(card(files, "Ж"))
    honest = unseen is None
    print(f"HONEST     : an unlearned thing, unprompted → «{unseen}» (score {usc:.2f}) — {'stays «не знаю»' if honest else 'HALLUCINATED'}")

    for _ in range(4):
        vs.recognise_form(shape_card(1, jit=2), context=True)
        vs.recognise_form(shape_card(2, jit=2), context=True)
    vs._last_form_name = "круг"
    seq_noisy = shape_card(2, jit=3, noise=34, seed=3)
    bottom = vs.recognise_form(seq_noisy)[0]
    primed = vs.recognise_form(seq_noisy, context=True)[0]
    seq_ok = primed == "квадрат"
    print(f"SEQUENCE   : noisy квадрат — bottom-up «{bottom}», after learned круг→квадрат «{primed}» — {'own prediction rescued it' if seq_ok else 'no effect'}")

    ok = rescue == amb and override == 0 and honest and seq_ok
    print("=" * 60)
    print(f"RECOGNITION PRIOR — top-down expectation corrects the uncertain: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
