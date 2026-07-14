"""Does the motor system predict what it will SEE — or only what it will get? (Igor: «моторику доделать»)

The audit's verdict on driving was: the loop is closed and the expectation does lead — but it is a
forecast of VALUE, not a model of the WORLD. The substrate remembered «in a felt-config like this,
that command survived». It could not say «if I turn the wheel this much, the view will slide THIS
much». A policy is not a forward model, and without one there is no sensory prediction error at all —
only |outcome| wearing its name.

Half of it already existed: `_sense_body_lag` cross-correlates the substrate's own steering against
its own image drift to learn WHEN the body answers (τ). The missing half is HOW MUCH (the gain), and
with both the substrate can predict the SENSATION its command will cause:

    predicted_drift = g · steer(t − τ)

  A. THE BODY IS LEARNED, NOT DECLARED — the gain is fitted from lived command/drift pairs.
  B. IT PREDICTS BEFORE IT LOOKS — a command produces an expected drift ahead of the next frame.
  C. AN OBEDIENT BODY IS UNSURPRISING — when the world slides as commanded, the error is ~0.
  D. A DISOBEDIENT BODY IS A JOLT — a skid (wheel turns, world doesn't) is a large sensory
     prediction error. That is a fact about the WORLD, learned by a body that expected otherwise.
  E. HONEST — before the body is felt out, it predicts NOTHING (no model → no error to invent).

Run:  .venv/Scripts/python.exe -u scripts/body_forward_model_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.runtime import Runtime  # noqa: E402

RESULTS: list = []
TRUE_GAIN = 0.30          # this body: the view slides 0.30 per unit of steer…
TRUE_LAG = 0.24           # …0.24 s after the wheel is turned


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


class _Eye:
    """Stands in for VideoStream: publishes the image drift the body actually produced."""

    def __init__(self):
        self._ego_pub = None
        self._last_speed = 1.02        # moving, steadily (the cruise gate the lag fit requires)
        self._seq = 0

    def publish(self, drift: float):
        self._seq += 1
        self._ego_pub = (self._seq, float(drift))


def _drive(rt, steer_seq, gain=TRUE_GAIN, lag=TRUE_LAG, dt=0.06, obey=True, noise=0.002):
    """Live a stretch of driving: command the wheel, and let the WORLD answer through the eye."""
    eye = rt._video_stream
    hist = []
    for k, s in enumerate(steer_seq):
        hist.append(s)
        back = int(round(lag / dt))
        past = hist[-1 - back] if len(hist) > back else 0.0
        drift = (gain * past if obey else 0.0) + float(np.random.default_rng(k).normal(0, noise))
        eye.publish(drift)
        rt._sense_body_lag(s, dt)
    return


def main() -> None:
    print("=== Does the body predict what it will SEE? ===\n")
    rt = Runtime()
    rt._video_stream = _Eye()
    rng = np.random.default_rng(4)

    print("=== E. before the body is felt out, it predicts NOTHING ===")
    check("a body never lived in makes no prediction", rt._predicted_ego_dx() is None)

    print("\n=== A. the body is LEARNED from its own commands and their consequences ===")
    steers = list(rng.uniform(-0.6, 0.6, 900))          # explore the wheel, as the substrate does
    _drive(rt, steers)
    g = float(getattr(rt, "_gain_mean", 0.0))
    tau = float(getattr(rt, "_lag_mean", 0.0))
    n = int(getattr(rt, "_gain_n", 0))
    print(f"   lived {n} fits → gain {g:+.3f} (true {TRUE_GAIN})   lag {tau:.2f}s (true {TRUE_LAG})")
    check("the gain is learned, not declared", abs(g - TRUE_GAIN) < 0.12, f"g={g:+.3f}")
    check("the lag is learned too", abs(tau - TRUE_LAG) < 0.15, f"τ={tau:.2f}s")

    print("\n=== B + C. an OBEDIENT body is unsurprising ===")
    pred = rt._predicted_ego_dx()
    check("the body now predicts the sensation its command will cause", pred is not None,
          f"predicted drift {pred:+.3f}" if pred is not None else "None")

    rt._pe = []
    rt._emit_prediction_error = lambda src, mag, trig="", **kw: rt._pe.append((src, float(mag)))
    _drive(rt, list(rng.uniform(-0.6, 0.6, 200)), obey=True)
    obedient = float(getattr(rt, "_last_body_pe", 1.0))
    print(f"   the world answers the wheel → prediction error {obedient:.3f}")
    check("an obedient body barely surprises it", obedient < 0.05, f"err={obedient:.3f}")

    print("\n=== D. a SKID is a sensory prediction error (a fact about the world) ===")
    _drive(rt, list(rng.uniform(0.4, 0.6, 60)), obey=False)     # wheel turns, world does NOT slide
    skid = float(getattr(rt, "_last_body_pe", 0.0))
    print(f"   the wheel turns and nothing happens → prediction error {skid:.3f}")
    check("a body that does not answer is a JOLT", skid > obedient * 3.0,
          f"skid {skid:.3f} vs obedient {obedient:.3f}")
    check("…and it was emitted as a prediction error, from «тело»",
          any(src == "тело" for src, _ in rt._pe), f"{len(rt._pe)} emissions")

    print("\n" + "=" * 64)
    print(f"BODY FORWARD MODEL: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
