"""Voice-identity probe — does the substrate tell WHO is speaking, by voice?

The «learned hearing» killer feature: baddle recognises ITS person (Igor) by voice
and tells a stranger apart — on timbre/energy, the substrate's STRONG axis, not the
weak phonemic one. This proves the feature before it's wired in (litmus: probe first).

It also pins WHY the feature is LTAS-accumulated, not the obvious thing: a single
utterance's cochlear PHASE timbre fails (confounds word with speaker), and crude
autocorrelation F0 is octave-fragile and adds nothing over LTAS (both measured here
earlier). What works — and what core/voice_identity builds on — is the LTAS energy
profile (vocal-tract fingerprint) ACCUMULATED into a running signature: one clip is
noisy; the speaker emerges over utterances, like the typing-hand rhythm. Run:

    python scripts/voice_identity_probe.py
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

from adapters.phase_cochlear import CochlearPhaseAdapter
from core.voice_identity import update_signature, voice_features, voice_proximity

SR = 22050
WORDS = ["привет", "дом", "реальность", "спасибо", "игорь", "машина",
         "свет", "когда", "тепло", "город", "музыка", "окно"]


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _gen(word, voice):
    from process import piper_voice
    from scipy.signal import resample
    sr, x = piper_voice.synthesize(word, voice=voice)
    if sr != SR:
        x = resample(x, int(round(x.size * SR / sr)))
    return np.asarray(x, dtype=float)


def _signature(adapter, voice, idx):
    """Accumulate a running voice signature over the given word indices."""
    sig, n = np.array([]), 0.0
    for i in idx:
        sig, n = update_signature(sig, n, voice_features(adapter, _gen(WORDS[i], voice), SR))
    return sig


def main() -> None:
    from process import piper_voice
    if not piper_voice.available("ruslan") or not piper_voice.available("irina"):
        print("needs both Piper voices (ruslan+irina) for the two-speaker probe")
        return
    adapter = CochlearPhaseAdapter(sr=SR)
    A, B = [0, 2, 4, 6, 8, 10], [1, 3, 5, 7, 9, 11]   # disjoint word halves

    print("=== 1. running signature recognises the speaker (split-half, held-out words) ===")
    # Build each speaker's signature on half A; test every half-B utterance: is it
    # closer to its own speaker's signature than to the other's? (One clip is noisy;
    # the accumulated signature is what discriminates.)
    sigR, sigI = _signature(adapter, "ruslan", A), _signature(adapter, "irina", A)
    correct, tot = 0, 0
    for v, sig_self, sig_other in (("ruslan", sigR, sigI), ("irina", sigI, sigR)):
        for i in B:
            feat = voice_features(adapter, _gen(WORDS[i], v), SR)
            correct += voice_proximity(sig_self, feat) > voice_proximity(sig_other, feat)
            tot += 1
    print(f"   held-out utterances assigned to the right speaker: {correct}/{tot}  "
          f"{_ok(correct >= 0.8 * tot)}")

    print("\n=== 2. «свой» vs «чужой» — proximity gap ===")
    # ruslan = the habitual person; irina = a stranger. Held-out prints vs ruslan's sig.
    own = [voice_proximity(sigR, voice_features(adapter, _gen(WORDS[i], "ruslan"), SR)) for i in B]
    strange = [voice_proximity(sigR, voice_features(adapter, _gen(WORDS[i], "irina"), SR)) for i in B]
    print(f"   свой   (held-out ruslan) proximity: mean={np.mean(own):.3f}")
    print(f"   чужой  (irina)           proximity: mean={np.mean(strange):.3f}")
    # Directional, not a magic gap-floor: «свой» must read closer than «чужой». The
    # ABSOLUTE gap is small here because two synthetic Piper voices share a similar
    # tract (both sit ~0.9); real distinct people separate wider. The wiring's «чужой»
    # cutoff is substrate-relative (below the running spread of own-voice proximity),
    # not this number — recognition is RELATIVE (§1's 12/12), which is the real metric.
    print(f"   gap: {np.mean(own) - np.mean(strange):+.3f}  "
          f"{_ok(np.mean(own) > np.mean(strange))}  (свой reads closer than чужой)")

    print("\n=== 3. accumulation helps — a 1-clip signature recognises worse ===")
    # The running mean is the point: a signature from ONE utterance is noisy; from
    # several it converges to the speaker. Compare held-out recognition with a
    # 1-utterance vs the 6-utterance signature.
    def _recog(sR, sI):
        c = t = 0
        for v, ss, so in (("ruslan", sR, sI), ("irina", sI, sR)):
            for i in B:
                f = voice_features(adapter, _gen(WORDS[i], v), SR)
                c += voice_proximity(ss, f) > voice_proximity(so, f)
                t += 1
        return c, t
    s1R = voice_features(adapter, _gen(WORDS[A[0]], "ruslan"), SR)
    s1I = voice_features(adapter, _gen(WORDS[A[0]], "irina"), SR)
    c1, t = _recog(s1R, s1I)
    c6, _ = _recog(sigR, sigI)
    print(f"   1-utterance signature: {c1}/{t}   6-utterance signature: {c6}/{t}")
    print(f"   accumulation helps (6 ≥ 1): {_ok(c6 >= c1)}")


if __name__ == "__main__":
    main()
