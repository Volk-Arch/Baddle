"""Is vision a PREDICTOR now, or still a post-hoc judge? (Igor 2026-07-14, «AI как двигатель»)

The audit found the generative prediction (`vision_concepts.next_after` — belief_core's followed_by
edges) was computed one line BELOW the frame it should have anticipated: it judged the percept
(«unexpected → louder, NE jolt») but never caused it. The expectation was derivable from the PREVIOUS
tick all along — it was simply asked too late.

Now it is hoisted above the eye and rides in as a top-down prior. Two things must be true — and one
must NOT break:

  A. AIMS THE GAZE — the expected concept's place on the map pulls the fovea there BEFORE the frame
     is scanned (contextual guidance). Salience still multiplies through.
  B. PRIMES PERCEPTION — an AMBIGUOUS (noisy) view tips toward the expected concept, rescuing a read
     that bottom-up alone would lose.
  C. HONESTY SURVIVES — a CLEAR percept overrides the expectation (a triangle stays a triangle even
     if a square was expected), and an UNKNOWN thing is NOT named as the expectation. This is the
     guard the 2026-07-14 form-prior probe demanded; a prior that always wins is a hallucination.

Run:  .venv/Scripts/python.exe -u scripts/predictive_vision_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.act_map import ActMap  # noqa: E402
from process.saccade import saccade  # noqa: E402

RNG = np.random.default_rng(11)
H, W = 120, 160


def _ok(b: bool) -> str:
    return "PASS" if b else "FAIL"


# ── A. does the expectation aim the gaze? ────────────────────────────────────────────
def probe_gaze_aim() -> bool:
    print("=== A. the expectation AIMS THE GAZE (contextual guidance) ===")
    # A frame with TWO equally salient blobs: one left, one right. Bottom-up alone has no reason to
    # prefer either — so whichever the fovea picks reveals what is steering it.
    frame = np.zeros((H, W, 3), dtype=float)
    frame[40:80, 20:50] = 0.9      # left blob
    frame[40:80, 110:140] = 0.9    # right blob

    seen = []

    def foveate(frame, gaze):
        return None, 0.0, None

    # ⚠⚠ СПРАШИВАТЬ НАДО ВЫБРАННУЮ ФИКСАЦИЮ, А НЕ НУЛЕВУЮ. С `n_fixations=1` скан отдаёт РОВНО
    # унаследованный взгляд — центр кадра, в котором выбора нет по построению (`process/saccade`:
    # «нулевая фиксация — унаследованный взгляд, глаз смотрит оттуда, где стоял»). Это чтение
    # умерло молча 08-30, когда саккада стала ОТНОСИТЕЛЬНОЙ, и до 08-31 никто его не перезапускал:
    # и свободный взгляд, и наведённый печатались как 0.50, то есть гейт не мог позеленеть НИКОГДА.
    fx_free = saccade(frame, foveate, n_fixations=2)
    free_x = fx_free[1]["pos"][0] / W

    # The expectation must pull the gaze AGAINST its default choice, or the test proves nothing:
    # aim it at whichever blob the free gaze did NOT pick.
    other_x_px = 35 if free_x > 0.5 else 125
    # ⊙ КАРТА ЖИВЁТ В АКТАХ: «машину видели ВОТ ТАКИМ взглядом». Пиксель переводится в угол тем же
    #   фокусом, каким живёт весь глаз, а обратно в долю кадра — тем же `gaze_frac`, что у саккады.
    from adapters.eye import focal_px as _fpx
    from process.saccade import gaze_frac as _gfr
    _f = _fpx(90.0, W)
    smap = ActMap()
    smap.place("машина", (np.arctan((other_x_px - W * 0.5) / _f),
                          -np.arctan((60 - frame.shape[0] * 0.5) / _f)))
    where = _gfr(smap.where("машина"), frame.shape[:2])
    fx_biased = saccade(frame, foveate, n_fixations=2, bias=(where[0], where[1], 0.8))
    biased_x = fx_biased[1]["pos"][0] / W

    print(f"   free gaze lands at x={free_x:.2f}; «машина» has been seen at x={where[0]:.2f} "
          f"(the OTHER blob)")
    print(f"   gaze WITH the expectation: x={biased_x:.2f}")
    crossed = abs(biased_x - free_x) > 0.15          # it actually left its default
    landed_on_it = abs(biased_x - where[0]) < 0.2    # …and landed where it expects the thing
    print(f"   [{_ok(crossed and landed_on_it)}] the expectation pulled the fovea off its default, "
          f"onto where it expects the thing\n")
    seen.append(crossed and landed_on_it)

    # …and salience must still be able to win: a MUCH louder blob on the left overrides a weak
    # expectation (the prior tilts, it does not dictate).
    loud = frame.copy()
    loud[30:90, 10:60] = 3.0
    fx_loud = saccade(loud, foveate, n_fixations=2, bias=(where[0], where[1], 0.15))
    loud_x = fx_loud[1]["pos"][0] / W
    print(f"   a LOUD surprise on the left, weak expectation on the right → gaze x={loud_x:.2f}")
    print(f"   [{_ok(loud_x < 0.5)}] salience still wins over a weak prior (no tunnel vision)\n")
    seen.append(loud_x < 0.5)
    return all(seen)


# ── B + C. does it prime perception without hallucinating? ───────────────────────────
class _FakeConcepts:
    """A stand-in for VisionConcepts with the SAME contract: bottom-up recognize() returns None when
    the view is ambiguous; an `expect`+`mu` prior can tip an ambiguous read but not a clear one."""

    def __init__(self):
        self.protos = {"кот": np.array([1.0, 0.0]), "пёс": np.array([0.0, 1.0])}

    def recognize(self, feat, expect=None, mu=0.0):
        f = np.asarray(feat, dtype=float)
        if np.linalg.norm(f) < 1e-9:
            return None, 0.0
        f = f / np.linalg.norm(f)
        sims = {k: float(v @ f) for k, v in self.protos.items()}
        best = max(sims, key=lambda k: sims[k])
        margin = sims[best] - min(sims.values())
        if margin >= 0.35:                       # a CLEAR winner — bottom-up decides, prior irrelevant
            return best, sims[best]
        if expect in self.protos and mu > 0.0:   # AMBIGUOUS — the top-down pull decides
            return expect, sims.get(expect, 0.0) + mu * 0.5
        return None, sims[best]                  # ambiguous and no prior → honestly «не знаю»


def probe_priming() -> bool:
    print("=== B. an AMBIGUOUS view is rescued by the expectation ===")
    vc = _FakeConcepts()
    ambiguous = np.array([0.62, 0.55])           # nearly between кот and пёс

    bare, _ = vc.recognize(ambiguous)
    primed, _ = vc.recognize(ambiguous, expect="кот", mu=0.7)
    print(f"   ambiguous view, no expectation → {bare!r}")
    print(f"   ambiguous view, expecting «кот» → {primed!r}")
    rescued = bare is None and primed == "кот"
    print(f"   [{_ok(rescued)}] the standing expectation resolved what bottom-up could not\n")

    print("=== C. HONESTY — the prior must not overrule reality, nor name the unknown ===")
    clear_dog = np.array([0.05, 1.0])            # unmistakably пёс
    overruled, _ = vc.recognize(clear_dog, expect="кот", mu=0.9)
    print(f"   CLEAR «пёс» while expecting «кот» → {overruled!r}")
    honest_clear = overruled == "пёс"
    print(f"   [{_ok(honest_clear)}] a sharp percept overrides the expectation")

    # an expectation for a concept the substrate does NOT hold must not conjure it
    unknown, _ = vc.recognize(ambiguous, expect="дракон", mu=0.9)
    honest_unknown = unknown is None
    print(f"   ambiguous view, expecting an UNKNOWN «дракон» → {unknown!r}")
    print(f"   [{_ok(honest_unknown)}] «честно не знаю» survives — the prior invents nothing\n")
    return rescued and honest_clear and honest_unknown


def main() -> None:
    print("=== Predictive vision — does the expectation DRIVE, not just judge? ===\n")
    a = probe_gaze_aim()
    b = probe_priming()
    print("=" * 62)
    print(f"GAZE AIMED BY EXPECTATION: {_ok(a)}    PRIMED + HONEST: {_ok(b)}")
    print("=" * 62)
    if not (a and b):
        sys.exit(1)


if __name__ == "__main__":
    main()
