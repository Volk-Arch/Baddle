"""Phonemic-channel sequence probe — what can the shared word-form path tell apart?

Igor's hypothesis (2026-06-10): «слова как-то не так кодируются — звук и текст одно
и то же для субстрата». The shared path is by design (text → IPA → pseudo-audio →
the SAME CochlearPhaseAdapter the mic uses — the substrate hears text as ears do).
The question is what the encoding inside that path PRESERVES, measured with the
substrate's OWN metrics (naive equal-weight phase comparison collapses everything
to ~0.9 — the exact trap `cochlear_proximity`'s docstring documents):

  A. whole-signal `cochlear_proximity` (env-weighted) — the slot-level percept:
     anagrams share the average spectrum → expected to COLLIDE near identity,
     while phonemically different words separate. TIMBRE, order-free.
  B. framed `cochlear_sequence_proximity` — the temporal primitive sound_memory
     already uses for heard clips: expected to SEE the order the average lost.

Verdict feeds the input-vs-output decision: if order is recoverable by the
EXISTING framed primitive (B) and the timbre slot is honest recognition-grade
texture (A), the input path needs no rebuild — speaking is an OUTPUT problem
(reply → phonemes → synthesis with state prosody), not an encoding one.

Run from repo root:  python scripts/phonemic_sequence_probe.py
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


def main() -> None:
    from adapters.phase_cochlear import (
        SOUND_N_FRAMES, CochlearPhaseAdapter, cochlear_proximity,
        cochlear_sequence_proximity,
    )
    from adapters.phase_cochlear import PHONEMIC_DIM
    from process.piper_voice import synthesize as _piper_say

    def text_to_audio(text):
        return _piper_say(text)[1]

    checks: list[bool] = []
    coch = CochlearPhaseAdapter(n_channels=PHONEMIC_DIM)

    def audio(text: str) -> np.ndarray:
        return np.asarray(text_to_audio(text), dtype=float)

    def slot_profile(text: str) -> np.ndarray:
        """What the cortical slot actually receives — `encode()`'s z-scored
        log-energy profile, recovered from its phase mapping (phases = (tanh(z)+1)·π
        → tanh(z) = phases/π − 1). The percept is the spectral PROFILE; comparing
        it by cosine measures the slot's information content directly."""
        ph = coch.encode(audio(text))
        return ph / np.pi - 1.0

    def whole(a: str, b: str) -> float:
        pa, pb = slot_profile(a), slot_profile(b)
        na, nb = float(np.linalg.norm(pa)), float(np.linalg.norm(pb))
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return float(pa @ pb) / (na * nb)

    def framed(a: str, b: str) -> float:
        fa = coch.encode_complex_framed(audio(a), n_frames=SOUND_N_FRAMES)
        fb = coch.encode_complex_framed(audio(b), n_frames=SOUND_N_FRAMES)
        return cochlear_sequence_proximity(fa, fb, SOUND_N_FRAMES)

    try:
        if not np.any(np.abs(coch.encode_complex(audio("проба"))) > 1e-9):
            print("(SKIP — phonemizer/espeak unavailable: silent synth)")
            sys.exit(0)
    except Exception:
        print("(SKIP — phoneme synth unavailable)")
        sys.exit(0)

    anagrams = [("кот", "ток"), ("нос", "сон"), ("насос", "сосна"), ("марка", "рамка")]
    different = [("кот", "жижа"), ("нос", "щель"), ("насос", "вечер"), ("марка", "глубь")]

    print("=== A. the cortical slot percept is a COARSE texture — no order, weak identity ===")
    ana_w = [whole(a, b) for a, b in anagrams]
    dif_w = [whole(a, b) for a, b in different]
    # Order invisible: the cleanest anagram pair reads as the SAME percept.
    a1 = whole("кот", "ток") >= 0.99
    # Identity unreliable: an unrelated pair can read as similar as anagrams do —
    # the slot is NOT a word-ID channel (that job lives in char_encoder.typicality
    # for form, the embedder for meaning, sound_memory frames for heard order).
    a2 = max(dif_w) >= float(np.mean(ana_w)) - 0.05
    print(f"   anagrams : {['%.3f' % s for s in ana_w]}  (mean {np.mean(ana_w):.3f})")
    print(f"   different: {['%.3f' % s for s in dif_w]}  (mean {np.mean(dif_w):.3f})")
    print(f"   order invisible (кот ≡ ток):            {_ok(a1)}")
    print(f"   identity confusable (насос ≈ вечер):     {_ok(a2)}")
    checks += [a1, a2]

    print("\n=== B. the EXISTING framed primitive SEES the order ===")
    ana_f = [framed(a, b) for a, b in anagrams]
    same_f = [framed(a, a) for a, _ in anagrams]
    gap = float(np.mean(same_f)) - float(np.mean(ana_f))
    b1 = gap > 0.05
    print(f"   framed same-word: {['%.2f' % s for s in same_f]}  (mean {np.mean(same_f):.2f})")
    print(f"   framed anagrams : {['%.2f' % s for s in ana_f]}  (mean {np.mean(ana_f):.2f})")
    print(f"   order visible to frames (gap {gap:.2f}):   {_ok(b1)}")
    checks += [b1]

    print("\n=== C. phrase scale — frames carry the order; the profile is just mush ===")
    c_whole = whole("он любит её", "её любит он")     # measured, not asserted: the
    c_framed = framed("он любит её", "её любит он")   # profile at phrase scale is
    c_self = framed("он любит её", "он любит её")     # neither order-free nor faithful
    c2 = (c_self - c_framed) > 0.05         # frames: swap visible
    print(f"   slot-profile swapped phrase: {c_whole:.3f}  (measurement — unstable mush)")
    print(f"   framed self {c_self:.2f} vs swapped {c_framed:.2f}:  {_ok(c2)}")
    checks += [c2]

    print("\n=== D. boundary: the whole-signal PHASE metric is not a WORD metric ===")
    # `cochlear_proximity` (env-weighted Hilbert phase) is the recall metric for
    # long steady textures (whistle/hum/noise — sound_memory probe ranks them
    # correctly). On short synthesized words the per-band circular mean has too
    # few carrier cycles (encode()'s own docstring) → the comparison is unstable
    # noise. Assert the instability so nobody reaches for it as a word metric.
    pairs = anagrams + different
    vals = [cochlear_proximity(coch.encode_complex(audio(a)),
                               coch.encode_complex(audio(b))) for a, b in pairs]
    d1 = (max(vals) - min(vals)) > 1.0      # swings across near-full [-1,1] range
    print(f"   spread over word pairs: {min(vals):.2f} … {max(vals):.2f}   {_ok(d1)}")
    checks += [d1]

    print(f"\n{'=' * 56}\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
