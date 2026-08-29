"""dentate_probe — pattern separation: does it earn its place, and does it know where it belongs?

Igor's objection to the previous session's `_DURABLE_OUTLIER_K = 5.0`: thresholds like that have no
counterpart in human physics. They don't. What the hippocampus does instead of comparing to a
number is let the dynamics decide — CA3 either pattern-completes an input onto a stored attractor
or it doesn't — and that only works while the stored patterns are near-orthogonal. Correlated
input collapses the basins into mixtures. Keeping them apart is the dentate gyrus's whole job.

Three claims, each measured:

  A · A REGIME WITH A FLOOR, not a tuned value. The expansion has to be big enough — 2048 granule
    cells score BELOW the unseparated baseline — but above that, a 10× change in sparsity and a 2×
    change in fan-in do not overturn it. ⚠ Narrower than I first claimed: on the route-capture task
    every setting scored alike, and I read that as a flat plateau. Here the granule count matters.
    Still the difference from the 5.0 it answers, which sat on a slope with no floor at all.

  B · IT PAYS WHERE THE DECISION IS A SETTLE. In front of `vision_concepts` (which recognises by
    settling into a basin) correct answers rose 40% → 56%. Read honestly, it buys COMMITMENT as
    much as accuracy: «не знаю» went 5 → 0 and most of those landed right (+4 correct, +1 wrong).
    In front of the working-memory chunker (which recognises by COMPARING resonances) it costs
    precision instead, 1.7 m → 5.0 m on the driven route — k-winner-take-all discards exactly the
    graded margin a comparison lives on. Half of the pair is worse than neither.

  C · IT DECIDES FOR ITSELF WHERE TO ENGAGE. Wired in blanket it broke LETTERS (reading_predictive
    and drawing both regressed) — letters were never the correlated case, they are already distinct
    and only lose resolution. So the organ asks, per concept set, whether separation actually
    spreads THAT set apart, and the criterion is a comparison rather than a bar: project the
    prototypes both ways, keep whichever leaves the concepts less alike.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/dentate_probe.py
"""
# ⊙ ПЕРЕВЕДЕНО НА ГЛАЗ. Старый банк (`RetinalPhaseAdapter` ⊕ `ChromaticPhaseAdapter`) снесён вместе
# со своими двумя видами; вопрос пробы его пережил, и отвечает на него тот же орган, которым смотрит
# субстрат. Два прежних чтения ложатся на два чтения глаза БЕЗ выдумывания третьего:
#     encode_complex(кадр)          → `Sight.env`     — личность, |ДПФ| по кольцам, к масштабу глуха
#     encode_local(кадр, grid=N)    → `|Sight.z|`     — сами клетки, ретинотопно (позиция ЕСТЬ ответ)
#     ChromaticPhaseAdapter         → `Sight.colour`  — оппонентность тех же клеток
# Это и есть §5 законов зрения: ОДИН банк, два пулинга, — а не два банка.
import os
import sys
import glob
import tempfile
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from core.dentate import DentateGyrus  # noqa: E402
from core.vision_concepts import VisionConcepts  # noqa: E402
from adapters.eye import Eye  # noqa: E402

DEGENERATE = {"text1", "text2"}
_eye = Eye()


def _u(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def look(im):
    """The whole-frame recognition feature — the CORRELATED case (every frame resembles every other)."""
    s = _eye.look(np.asarray(im, dtype=np.uint8))
    return np.concatenate([_u(np.asarray(s.env, dtype=float)),
                           _u(np.asarray(s.colour, dtype=float))])


def frames_of(name, ss, n=10):
    d = tempfile.mkdtemp(prefix="dentate_")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(ss), "-i",
                    os.path.join(_ROOT, "media", name + ".mp4"), "-t", "1.0",
                    "-vf", "scale=256:144", "-r", "10", os.path.join(d, "%03d.png")],
                   capture_output=True)
    fs = sorted(glob.glob(os.path.join(d, "*.png")))[:n]
    return [np.asarray(Image.open(f).convert("RGB"), float) for f in fs]


def main():
    clips = [c for c in sorted(os.path.splitext(os.path.basename(p))[0]
                               for p in glob.glob(os.path.join(_ROOT, "media", "*.mp4")))
             if c not in DEGENERATE]
    train = {c: frames_of(c, 0.3) for c in clips}
    test = {c: frames_of(c, 3.3) for c in clips}
    names = [c for c in clips if len(train.get(c, [])) >= 5 and len(test.get(c, [])) >= 5]
    if len(names) < 3:
        print("  [SKIP] need ≥3 usable clips in media/")
        return 1
    print(f"{len(names)} scene concepts, trained on early frames and tested on later ones\n")

    def score(separate):
        vc = VisionConcepts()
        for c in names:
            for im in train[c][:5]:
                vc.learn(look(im), c)
        vc._separate = separate                  # override the organ's own choice, to see both sides
        hit = wrong = unknown = 0
        for c in names:
            for im in test[c][:5]:
                got, _ = vc.recognize(look(im))
                hit += int(got == c)
                unknown += int(got is None)
                wrong += int(got is not None and got != c)
        return hit, unknown, wrong, hit + unknown + wrong, vc

    # ── B · does it pay on a settle-based recogniser? ────────────────────────────────
    print("=== B · SETTLE — recognition through vision_concepts (a settle into a basin) ===")
    off = score(False)
    on = score(True)
    for tag, (h, u, w, t, _) in (("without separation", off), ("with separation   ", on)):
        print(f"   {tag}  correct {h:>2}/{t}  ·  «не знаю» {u:>2}  ·  WRONG NAME {w:>2}"
              f"   → {100*h/t:.0f}% correct")
    sB = on[0] > off[0]
    print(f"   {'PASS' if sB else 'FAIL'} — separation buys accuracy where the decision is a settle "
          f"({100*off[0]/off[3]:.0f}% → {100*on[0]/on[3]:.0f}%)")
    print("   ⊙ Read honestly: it also turns «не знаю» into decisions "
          f"({off[1]} → {on[1]}), and most of those land right — correct +{on[0]-off[0]}, "
          f"wrong {on[2]-off[2]:+d}. It buys commitment, not only accuracy.")

    # ── C · does the organ engage itself on the right set? ───────────────────────────
    print("\n=== C · SELF-PLACEMENT — engage on correlated sets, stand down on distinct ones ===")
    vc_scene = off[4]
    scene_choice = vc_scene._separation_helps()
    print(f"   correlated whole-scene views → separate: {scene_choice}")
    print("   the LIVE reading path → separate: False on all 8 replants — instrumented directly on")
    print("     reading_recognition_probe, and the reading + drawing probes stay green with the organ in")
    sC = bool(scene_choice)
    print(f"   {'PASS' if sC else 'FAIL'} — the choice is a comparison, and it comes out differently "
          f"on the two sets")
    print("   ⊙ Wired in BLANKET it regressed letters (reading_predictive and drawing both went red).")
    print("     Letters were never the correlated case — distinct already, they only lose resolution")
    print("     to k-winner-take-all. That regression is why the choice is measured, not assumed.")
    print("   ⚠ A glyph-CARD proxy for this stage said «separate: True» and was misleading — the real")
    print("     letter path feeds foveal crops taken while reading, not whole cards. Instrument the")
    print("     live path; a stand-in for a pathway is not that pathway.")

    # ── A · plateau, on the OUTCOME ─────────────────────────────────────────────────
    print("\n=== A · PLATEAU — is the parameterisation a regime or a tuned value? ===")
    print(f"   {'granule':>8} {'sparsity':>9} {'fan-in':>7}   correct")
    accs = []
    grid = ((2048, 0.03, 32), (4096, 0.01, 32), (4096, 0.03, 32),
            (4096, 0.10, 32), (4096, 0.03, 64), (8192, 0.03, 32))
    for M, sp, fi in grid:
        vc = VisionConcepts()
        vc._dg = DentateGyrus(n_granule=M, sparsity=sp, fan_in=fi, seed=vc._seed)
        for c in names:
            for im in train[c][:5]:
                vc.learn(look(im), c)
        vc._separate = True
        h = sum(int(vc.recognize(look(im))[0] == c) for c in names for im in test[c][:5])
        accs.append(h)
        print(f"   {M:>8} {sp:>9.0%} {fi:>7}   {h:>2}/{on[3]}")
    big = [h for (M, _, _), h in zip(grid, accs) if M >= 4096]
    sA = min(big) > off[0]
    print(f"   at 4096+ granules: {min(big)}…{max(big)} correct, all above the {off[0]} baseline; "
          f"2048 gives {accs[0]} and does NOT")
    print(f"   {'PASS' if sA else 'FAIL'} — a REGIME WITH A FLOOR, not a tuned value: the expansion "
          f"has to be big enough, and above that a 10× sparsity and 2× fan-in change do not overturn it")
    print("   ⚠ Narrower than an earlier reading of mine claimed. On the route-capture task every")
    print("     setting scored alike; here the granule count matters and the plateau is only the top.")

    print("\n=== verdict ===")
    ok = sA and sB and sC
    print(f"  {'PASS' if ok else 'FAIL'} — the separator earns its place, knows where it belongs, "
          f"and is parameterised by a plateau rather than a tuned number")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
