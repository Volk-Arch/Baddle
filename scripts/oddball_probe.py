"""Oddball — the substrate's prediction-error response, the P300/MMN analog (Igor 2026-07-14).

A stream of a repeated STANDARD with occasional rare DEVIANTS. The substrate predicts its input from a
running expectation (active inference, `_absorb_input_surprise`); a repeated standard is PREDICTED (low
surprise), a deviant VIOLATES the prediction → a surprise spike that drives arousal (NE) — the functional
analog of the oddball P300 / mismatch-negativity. Not an EEG waveform: a scalar prediction-error signal,
measured on the substrate's OWN surprise channel.

Shows three ERP-like properties:
  ODDBALL     — a rare deviant elicits more surprise / NE than the repeated standard.
  GRADED      — the response scales with how DIFFERENT the deviant is (MMN amplitude ∝ deviance): the
                surprise correlates with the phase-distance from the expectation.
  HABITUATION — a deviant that REPEATS stops being surprising (it becomes the new standard).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/oddball_probe.py
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
import numpy as np  # noqa: E402
from api.runtime import Runtime  # noqa: E402


def feed(rt, word):
    rt._absorb_input_surprise(word)
    d = rt._last_input_surprise or {}
    return float(d.get("surprise", 0.0)), float(d.get("arousal", 0.0)), float(d.get("prox_global", 1.0)), d.get("verdict")


def main():
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False

    STANDARD = "море море море"
    DEVIANTS = ["дом", "кот", "молния", "катастрофа неожиданно грянула", "философия сознания"]

    # ── ODDBALL + GRADED: lock the expectation onto the standard, then measure each deviant fresh ──
    for _ in range(8):
        feed(rt, STANDARD)                                 # habituate the expectation to the standard
    std_s, std_a, _, _ = feed(rt, STANDARD)                # the standard's own (predicted) response
    dev = []
    for w in DEVIANTS:
        for _ in range(6):
            feed(rt, STANDARD)                             # re-settle on the standard before each deviant
        s, a, prox, verdict = feed(rt, w)
        dev.append((w, s, a, 1.0 - prox, verdict))         # deviance = 1 − proximity to the expectation

    print(f"STANDARD «{STANDARD}» (predicted): surprise={std_s:.3f}  NE={std_a:.3f}")
    print("DEVIANTS (fresh against the standard):")
    for w, s, a, dist, verdict in dev:
        bar = "█" * int(s * 60)
        print(f"  surprise={s:.3f} NE={a:.3f} deviance={dist:.2f} {str(verdict or ''):8} {bar}  «{w[:28]}»")

    dev_s = np.array([s for _, s, _, _, _ in dev])
    dev_dist = np.array([d for _, _, _, d, _ in dev])
    oddball = float(dev_s.mean()) > std_s + 1e-3
    graded = float(np.corrcoef(dev_s, dev_dist)[0, 1]) if dev_s.std() > 0 else 0.0

    # ── HABITUATION: a novel word, repeated, stops surprising ──
    hab = [feed(rt, "внезапно")[0] for _ in range(6)]
    habituates = hab[0] > hab[-1] + 1e-3
    print(f"\nODDBALL    : deviant mean surprise {dev_s.mean():.3f} > standard {std_s:.3f} — {'OK' if oddball else 'no'}")
    print(f"GRADED     : surprise ↔ deviance corr = {graded:+.2f} (bigger difference → bigger response) — {'OK' if graded > 0.5 else 'weak'}")
    print(f"HABITUATION: «внезапно» surprise {hab[0]:.3f} → {hab[-1]:.3f} over 6 repeats — {'OK' if habituates else 'no'}")

    ok = oddball and graded > 0.5 and habituates
    print("=" * 62)
    print(f"ODDBALL — prediction-error response (P300/MMN analog): {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
