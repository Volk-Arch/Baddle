"""Derived projections of the state — computed on demand, never stored: the flow of thought and the voice's prosody."""

from __future__ import annotations

import numpy as np

from utils.swallow import swallowed


def _near(x, target):
    """Fuzzy «x около target»: a triangle ∈ [0, 1], 1 at target, 0 at distance 0.5. Scalar or ndarray."""
    return np.maximum(0.0, 1.0 - 2.0 * np.abs(np.asarray(x) - float(target)))


def flow(chem) -> float:
    """Поток ∈ [0, 1] — насколько мысль держит ум: DA и ACh высоко, NE и 5HT около 0.6 (произведение нечётких
    множителей). Им остывает окно и слабеет шаг мысли (`Runtime._moment`: 0.85 + 0.15·поток)."""
    c = np.asarray(chem, dtype=float)
    return float(c[0] * c[3] * _near(c[2], 0.6) * _near(c[1], 0.6))


# Voice prosody bounds around the synthesizer's neutral (F0_BASE, rate 1.0): state moves the voice
# within a humane range.
_VOICE_F0_SPAN = 0.12      # valence swings F0 by up to ±12% (≈ ±14 Hz at 120)
_VOICE_F0_AROUSAL = 0.06   # arousal lifts F0 by up to +6% (excited voice sits higher)
_VOICE_RATE_SPAN = 0.45    # arousal swings tempo: chem[2] 0→1.5 maps ≈ 0.86×..1.2×
_VOICE_RATE_MIN, _VOICE_RATE_MAX = 0.8, 1.25


def substrate_voice_params(state) -> dict:
    """Substrate state → the voice's prosody {f0 (Hz), rate}: state changes how it sounds, never the words.

      rate — arousal (chem[2], NE): excited speaks faster.
      f0   — valence: warm sits higher, heavy lower; arousal adds a small lift regardless of sign.

    Neutral state (chem[2]=0.5, valence=0) → exactly (F0_BASE, 1.0). Malformed state → neutral."""
    from process.piper_voice import F0_BASE
    f0, rate = float(F0_BASE), 1.0
    try:
        a_dev = float(state.chem[2]) - 0.5          # arousal departure from baseline
        v = max(-1.0, min(1.0, float(state.valence)))
        rate = max(_VOICE_RATE_MIN, min(_VOICE_RATE_MAX, 1.0 + a_dev * _VOICE_RATE_SPAN))
        f0 = F0_BASE * (1.0 + v * _VOICE_F0_SPAN
                        + max(0.0, a_dev) * _VOICE_F0_AROUSAL)
    except Exception:
        swallowed()
    return {"f0": round(f0, 2), "rate": round(rate, 3)}
