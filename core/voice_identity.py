"""Voice identity — «чей это голос?» by timbre, the heard-audio twin of stylometry.

core/stylometry.py models the user's «hand» (text style ⊕ typing cadence). This is
the same idea aimed at the EAR: who is speaking, by voice. The substrate already
leans on identity — «whose hand is this?» — and this extends it to «whose voice?».

Measured (scripts/voice_identity_probe.py) before building, because the obvious
features fail or mislead:
  - A single utterance's cochlear PHASE timbre does NOT separate speakers — it
    confounds the WORD with the VOICE (different words of one speaker sit as far
    apart as two speakers; averaging the phases is noise).
  - F0 (pitch) is the textbook word-invariant speaker cue, BUT a crude autocorrelation
    estimate is octave-fragile (gross harmonic errors → 6/12, near chance) and,
    crucially, adds nothing over LTAS (LTAS+F0 = LTAS). Deferred until an octave-robust
    pitch (YIN/cepstral) is worth its code — LTAS already carries the signal.

What works (11/12 held-out speaker recognition): the LTAS — long-term average
spectrum, the per-band ENERGY profile = the speaker's vocal-tract fingerprint.
Word-dependent for one clip, it CONVERGES to the speaker as utterances accrue (the
vowel-formant noise averages out). So `voice_features` is a per-utterance
instantaneous print (noisy alone); the substrate keeps a RUNNING signature via
cumulative mean — the self_signature pattern (gain 1/(n+1), no decay = lifetime
«whose voice»). A voice firms with exposure, the way the typing-hand rhythm does.

`voice_proximity(signature, features)` ∈ [0,1] = «how much my person»; low on a fresh
voice = «незнакомый голос» (form-surprise, the heard twin of an unfamiliar hand),
high = «свой».

Honest by construction: RESONANCE/identity (timbre→felt), not transcription. It reads
WHO from HOW the voice sounds — the substrate's STRONG axis (timbre/energy) — not WHAT
was said (the weak phonemic axis). Relates to [[stylometry]] (the hand) and the
sound_memory conditioning that already lets a familiar sound colour the mood.
"""
from __future__ import annotations

import numpy as np

# The voice print is the adapter's LTAS — one dim per cochlear band, so its length is
# the adapter's n_channels (21 for the substrate's cortical adapter, 24 standalone).
_F0_LO, _F0_HI = 70.0, 320.0       # human-voice fundamental range (Hz)
_VOICED_MIN_S = 0.12               # shorter than this isn't a voiced segment
_VOICED_PERIODICITY = 0.30         # autocorr peak in the F0 band → glottal pulse present


def is_voiced(wf, sr: int = 22050) -> bool:
    """Gate «is this a VOICE?» — only voiced speech feeds the speaker-identity channel
    (a whistle/hum/noise is a sound_memory episode, not a person). A voice has VOICED
    frames (vowels) with a glottal pulse: their short-frame autocorrelation peaks within
    the human F0 band. Frame-wise MAX (not whole-signal, which averages voiced vowels
    with unvoiced consonants and misses higher/breathier voices). Cheap, pre-semantic —
    rejects silence (low RMS), clicks (too short) and noise (no F0 periodicity)."""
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
    """One utterance → (n_channels,) instantaneous voice print: the LTAS energy shape
    (L1-normalised per-band energy = the speaker's vocal-tract profile). Noisy for a
    single clip — the running signature is what discriminates.

    `adapter` = a CochlearPhaseAdapter (the substrate's `_cortical_audio_adapter`);
    its `encode_complex` envelope magnitudes ARE the per-band energy (the LTAS).

    ⊗ Здесь стоял `sr`, объявленный честно — «принимается ради СИММЕТРИИ API со слуховым путём,
    не используется». Объявление было правдивым, а обоснование пустым: симметрия НИ С КЕМ —
    ни один из трёх вызывающих его не передаёт. Снят 08-10 переписью мёртвых параметров."""
    wf = np.asarray(wf, dtype=float)
    try:
        energy = np.abs(adapter.encode_complex(wf))     # (n_channels,) band envelope
    except Exception:
        energy = np.zeros(int(getattr(adapter, "n_channels", 24)))
    total = float(energy.sum())
    return energy / total if total > 1e-9 else energy   # L1 shape = vocal-tract profile


def update_signature(signature, n: float, features) -> tuple[np.ndarray, float]:
    """One cumulative-mean step (no decay — lifetime «whose voice»). Gain 1/(n+1):
    the first utterance sets the signature, then it's the running mean of all of the
    voice's prints, firming with exposure. Returns `(new_signature, n+1)`."""
    features = np.asarray(features, dtype=float)
    signature = np.asarray(signature, dtype=float)
    if signature.size == 0:
        return features.copy(), 1.0
    g = 1.0 / (float(n) + 1.0)
    return (1.0 - g) * signature + g * features, float(n) + 1.0


def voice_proximity(signature, features) -> float:
    """∈ [0,1] — «how much this voice is my person». 1 = on the running signature,
    →0 = a stranger. Normalised euclidean (same currency as stylometry.form_distance:
    all-positive magnitude features, so euclidean discriminates where cosine wouldn't).
    0 before any sample (signature undefined)."""
    signature = np.asarray(signature, dtype=float)
    features = np.asarray(features, dtype=float)
    if signature.shape != features.shape or signature.size == 0:
        return 0.0
    return max(0.0, 1.0 - float(np.linalg.norm(signature - features)) / np.sqrt(signature.size))
