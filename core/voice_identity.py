"""Voice identity — «чей это голос?» by timbre: who speaks, not what is said.

The print is the LTAS (long-term average spectrum): per-band energy, the speaker's vocal-tract profile. One clip is
word-dependent and noisy; the running signature (cumulative mean, no decay) converges to the speaker. A single clip's
cochlear phase confounds the word with the voice, and a crude F0 adds nothing over LTAS — neither is used.
`voice_proximity` ∈ [0,1]: low = «незнакомый голос», high = «свой».
"""
from __future__ import annotations

import numpy as np

_F0_LO, _F0_HI = 70.0, 320.0       # human-voice fundamental range (Hz)
_VOICED_MIN_S = 0.12               # shorter than this isn't a voiced segment
_VOICED_PERIODICITY = 0.30         # autocorr peak in the F0 band → glottal pulse present


def is_voiced(wf, sr: int = 22050) -> bool:
    """Is this a voice? True when a 30 ms frame's autocorrelation peaks in the human F0 band (a glottal pulse);
    a whistle, hum or noise is a sound_memory episode, not a person. Frame-wise, not whole-signal: the whole signal
    averages vowels with unvoiced consonants and misses higher or breathier voices."""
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
        best = max(best, float((ac[lo:hi] / ac[0]).max()))  # glottal periodicity, this frame
        if best > _VOICED_PERIODICITY:
            return True
    return False


def voice_features(adapter, wf) -> np.ndarray:
    """One utterance → (n_channels,) voice print: L1-normalised per-band energy (the LTAS shape). Noisy alone — the
    running signature discriminates. `adapter` is the cochlea (`_cochlear_adapter`): its `encode_complex`
    magnitudes are the band energies."""
    wf = np.asarray(wf, dtype=float)
    try:
        energy = np.abs(adapter.encode_complex(wf))     # (n_channels,) band envelope
    except Exception:
        energy = np.zeros(int(adapter.n_channels))
    total = float(energy.sum())
    return energy / total if total > 1e-9 else energy   # L1 shape = vocal-tract profile


def update_signature(signature, n: float, features) -> tuple[np.ndarray, float]:
    """One cumulative-mean step, gain 1/(n+1), no decay: the first print sets the signature, then it is the mean of
    all prints. Returns `(new_signature, n+1)`."""
    features = np.asarray(features, dtype=float)
    signature = np.asarray(signature, dtype=float)
    if signature.size == 0:
        return features.copy(), 1.0
    g = 1.0 / (float(n) + 1.0)
    return (1.0 - g) * signature + g * features, float(n) + 1.0


def voice_proximity(signature, features) -> float:
    """∈ [0,1] — «how much this voice is my person»: 1 on the signature, →0 a stranger, 0 before any sample.
    Normalised euclidean: the features are all-positive magnitudes, where cosine would not discriminate."""
    signature = np.asarray(signature, dtype=float)
    features = np.asarray(features, dtype=float)
    if signature.shape != features.shape or signature.size == 0:
        return 0.0
    return max(0.0, 1.0 - float(np.linalg.norm(signature - features)) / np.sqrt(signature.size))
