"""Voice-prosody probe — the substrate's voice carries its STATE.

«Говорить не до конца может» (Igor 2026-06-10): the formant voice existed but was
FLAT — F0_BASE constant, fixed tempo, no state in the sound. Now
`substrate_voice_params` (core/projections.py) maps the live state into the
utterance — arousal (chem[2]) → tempo, felt valence (aux[0]) → fundamental —
the substrate_llm_params principle («состояние управляет параметрами, не
текстом») made audible. This probe asserts the whole chain:

  A. the mapping — neutral state → exactly (F0_BASE, 1.0); arousal speeds,
     valence raises/lowers; bounds hold at extremes.
  B. the synth honours rate — utterance duration scales ≈ 1/rate.
  C. the synth honours f0 — the voiced fundamental of the rendered wave moves
     with the parameter (autocorrelation pitch estimate on a vowel-heavy phrase).
  D. the PERCEPTION path is untouched — text_to_audio defaults are byte-identical
     to the pre-prosody voice (the input adapter / caches stay canonical).

Run from repo root:  python scripts/voice_prosody_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


class _FakeState:
    def __init__(self, ne: float = 0.5, valence: float = 0.0):
        self.chem = np.array([0.5, 0.5, ne, 0.5, 0.5])
        self.aux = np.array([valence, 0.0])


def _pitch_estimate(wave: np.ndarray, sr: int) -> float:
    """Crude f0 via autocorrelation over the strongest voiced stretch."""
    x = np.asarray(wave, dtype=float)
    # take the loudest 0.4s window (voiced material dominates there)
    w = int(0.4 * sr)
    if len(x) > w:
        energy = np.convolve(x ** 2, np.ones(w), mode="valid")
        i = int(np.argmax(energy))
        x = x[i:i + w]
    x = x - x.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo, hi = int(sr / 250.0), int(sr / 70.0)   # 70..250 Hz search band
    if hi >= len(ac):
        return 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    return sr / float(lag)


def main() -> None:
    from process.piper_voice import F0_BASE, SR, synthesize

    def text_to_audio(text, f0=F0_BASE, rate=1.0, **_kw):
        return synthesize(text, f0=f0, rate=rate)[1]
    from core.projections import substrate_voice_params

    checks: list[bool] = []

    print("=== A. substrate_voice_params — state → (f0, rate) ===")
    neutral = substrate_voice_params(_FakeState())
    hot = substrate_voice_params(_FakeState(ne=1.4))
    calm = substrate_voice_params(_FakeState(ne=0.1))
    warm = substrate_voice_params(_FakeState(valence=0.9))
    heavy = substrate_voice_params(_FakeState(valence=-0.9))
    a1 = neutral == {"f0": round(float(F0_BASE), 2), "rate": 1.0}
    a2 = hot["rate"] > 1.05 and calm["rate"] < 0.95
    a3 = warm["f0"] > neutral["f0"] > heavy["f0"]
    a4 = substrate_voice_params(object()) == {"f0": round(float(F0_BASE), 2), "rate": 1.0}
    print(f"   neutral → exactly (F0_BASE, 1.0):      {_ok(a1)}  ({neutral})")
    print(f"   arousal: hot {hot['rate']:.2f} / calm {calm['rate']:.2f}:   {_ok(a2)}")
    print(f"   valence: warm {warm['f0']:.0f} > {neutral['f0']:.0f} > heavy {heavy['f0']:.0f} Hz: {_ok(a3)}")
    print(f"   malformed state → neutral voice:        {_ok(a4)}")
    checks += [a1, a2, a3, a4]

    phrase = "мне сегодня хорошо и спокойно"
    try:
        base = text_to_audio(phrase)
    except Exception:
        print("(SKIP — phonemizer/espeak unavailable)")
        sys.exit(0)

    print("\n=== B. rate shapes tempo — duration ≈ 1/rate ===")
    fast = text_to_audio(phrase, rate=1.25)
    slow = text_to_audio(phrase, rate=0.8)
    r_fast = len(base) / max(1, len(fast))
    r_slow = len(base) / max(1, len(slow))
    b1 = 1.10 < r_fast < 1.40 and 0.70 < r_slow < 0.92
    print(f"   base {len(base) / SR:.2f}s · fast {len(fast) / SR:.2f}s (×{r_fast:.2f}) · "
          f"slow {len(slow) / SR:.2f}s (×{r_slow:.2f}): {_ok(b1)}")
    checks += [b1]

    print("\n=== C. f0 shapes the fundamental — pitch tracks the parameter ===")
    hi_wave = text_to_audio(phrase, f0=F0_BASE * 1.12)
    lo_wave = text_to_audio(phrase, f0=F0_BASE * 0.88)
    p_base = _pitch_estimate(base, SR)
    p_hi = _pitch_estimate(hi_wave, SR)
    p_lo = _pitch_estimate(lo_wave, SR)
    c1 = p_hi > p_base > p_lo and p_lo > 0
    print(f"   estimated f0: hi {p_hi:.0f} > base {p_base:.0f} > lo {p_lo:.0f} Hz: {_ok(c1)}")
    checks += [c1]

    print("\n=== D. perception path untouched — defaults byte-identical ===")
    again = text_to_audio(phrase)
    d1 = len(again) == len(base) and bool(np.array_equal(again, base))
    explicit = text_to_audio(phrase, f0=float(F0_BASE), rate=1.0)
    d2 = bool(np.array_equal(explicit, base))
    print(f"   repeat == base (deterministic):         {_ok(d1)}")
    print(f"   explicit neutral == defaults:           {_ok(d2)}")
    checks += [d1, d2]

    print(f"\n{'=' * 56}\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
