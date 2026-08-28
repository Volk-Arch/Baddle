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
        from process.body import Body
        self.body = Body()
        self.body.pub = None
        self.body.pace = 0.5           # ход ровный — того требует подгонка задержки
        self._seq = 0

    def publish(self, drift: float):
        self._seq += 1
        self.body.pub = (self._seq, float(drift))


def _drive(rt, steer_seq, gain=TRUE_GAIN, lag=TRUE_LAG, dt=0.06, obey=True, noise=0.002):
    """Live a stretch of driving: command the wheel, and let the WORLD answer through the eye.

    The steering history CARRIES ACROSS calls (kept on rt). It used to restart empty each call, which
    meant the first `lag/dt` ticks of every stretch had the world answering a command that had not been
    given — a simulated skid, manufactured by the probe. It produced exactly 4 phantom jolts (τ=0.24s
    at 0.06s ⇒ 4 ticks), and I nearly went and «fixed» the substrate for it."""
    eye = rt._video_stream
    hist = getattr(rt, "_probe_steer_hist", None)
    if hist is None:
        hist = rt._probe_steer_hist = []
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
    ne_before = float(rt.loop.state.chem[2])
    _drive(rt, list(rng.uniform(0.4, 0.6, 60)), obey=False)     # wheel turns, world does NOT slide
    skid = float(getattr(rt, "_last_body_pe", 0.0))
    print(f"   the wheel turns and nothing happens → prediction error {skid:.3f}")
    check("a body that does not answer is a JOLT", skid > obedient * 3.0,
          f"skid {skid:.3f} vs obedient {obedient:.3f}")
    check("…and it was emitted as a prediction error, from «тело»",
          any(src == "тело" for src, _ in rt._pe), f"{len(rt._pe)} emissions")

    print("\n=== E. …and the error COMES BACK — it reaches the substrate, not just the UI ===")
    # Counted at the appraisal, NOT via ΔNE: the chemistry saturates, and a NE already at its ceiling
    # would hide a real jolt. What matters is whether the error was ever HANDED to the substrate — a
    # prediction error that only lights the interface is a readout, not a percept.
    def _fresh():
        r = Runtime()
        r._video_stream = _Eye()
        r._pe, r._appraised = [], []
        r._emit_prediction_error = lambda s, m, t="", **k: r._pe.append((s, float(m)))
        _orig = r._appraise_and_apply
        r._appraise_and_apply = lambda s, *a, **k: (r._appraised.append(float(s)), _orig(s, *a, **k))[1]
        return r

    rt_skid = _fresh()
    _drive(rt_skid, list(rng.uniform(-0.6, 0.6, 900)))              # learn the body…
    rt_skid._appraised.clear()
    _drive(rt_skid, list(rng.uniform(0.4, 0.6, 60)), obey=False)    # …then it stops answering
    print(f"   a body that stops answering → {len(rt_skid._appraised)} appraisals "
          f"(strongest {max(rt_skid._appraised or [0]):.2f})")
    check("the skid is HANDED to the substrate (the chemistry appraises it)",
          len(rt_skid._appraised) > 0, f"{len(rt_skid._appraised)} appraisals")

    rt_ok = _fresh()
    _drive(rt_ok, list(rng.uniform(-0.6, 0.6, 900)))
    rt_ok._appraised.clear()
    rt_ok._pe.clear()
    _drive(rt_ok, list(rng.uniform(-0.6, 0.6, 300)), obey=True)     # a long, obedient stretch
    jolts = sum(1 for s, _ in rt_ok._pe if s == "тело")
    print(f"   300 obedient ticks → {jolts} «тело» jolts, {len(rt_ok._appraised)} appraisals")
    check("an obedient body does NOT flood the substrate with phantom skids",
          len(rt_ok._appraised) == 0, f"{len(rt_ok._appraised)} appraisals")

    print("\n" + "=" * 64)
    print(f"BODY FORWARD MODEL: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
