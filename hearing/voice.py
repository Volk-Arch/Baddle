"""Voice identity — «чей это голос?» by timbre. Print = LTAS (band energy); the running signature (cumulative mean)
converges to the speaker. `voice_proximity` ∈ [0,1]: low = чужой, high = свой.
"""
from __future__ import annotations

import numpy as np

_F0_LO, _F0_HI = 70.0, 320.0       # human-voice fundamental range (Hz)
_VOICED_MIN_S = 0.12               # s; shorter isn't a voiced segment
_VOICED_PERIODICITY = 0.30         # autocorr peak in the F0 band → glottal pulse


def is_voiced(wf, sr: int = 22050) -> bool:
    """A 30 ms frame's autocorrelation peaks in the F0 band (glottal pulse); frame-wise — the whole signal averages
    vowels with unvoiced consonants."""
    x = np.asarray(wf, dtype=float)
    if x.size < int(sr * _VOICED_MIN_S):
        return False
    if float(np.sqrt(np.mean(x * x))) < 5e-3:               # silence
        return False
    lo, hi = int(sr / _F0_HI), int(sr / _F0_LO)
    frame = int(sr * 0.03)                                  # 30 ms — covers the F0 lag
    if frame <= hi:
        return False
    best = 0.0
    for s in range(0, x.size - frame, frame // 2):
        fr = x[s:s + frame]
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, "full")[fr.size - 1:]
        if ac[0] < 1e-9:
            continue
        best = max(best, float((ac[lo:hi] / ac[0]).max()))
        if best > _VOICED_PERIODICITY:
            return True
    return False


def voice_features(adapter, wf, heard=None) -> np.ndarray:
    """→ (n_channels,) L1 band energy; `heard` — уже сделанный проход улитки."""
    try:
        h = heard if heard is not None else adapter.hear(np.asarray(wf, dtype=float))
        return h.colour() if h is not None else np.zeros(int(adapter.n_channels))
    except Exception:
        return np.zeros(int(adapter.n_channels))


def update_signature(signature, n: float, features) -> tuple[np.ndarray, float]:
    """Cumulative mean, gain 1/(n+1), no decay → (signature, n+1)."""
    features = np.asarray(features, dtype=float)
    signature = np.asarray(signature, dtype=float)
    if signature.size == 0:
        return features.copy(), 1.0
    g = 1.0 / (float(n) + 1.0)
    return (1.0 - g) * signature + g * features, float(n) + 1.0


def voice_proximity(signature, features) -> float:
    """1 − normalised euclidean ∈ [0,1] (cosine cannot tell all-positive magnitudes apart); 0 before any sample."""
    signature = np.asarray(signature, dtype=float)
    features = np.asarray(features, dtype=float)
    if signature.shape != features.shape or signature.size == 0:
        return 0.0
    return max(0.0, 1.0 - float(np.linalg.norm(signature - features)) / np.sqrt(signature.size))
