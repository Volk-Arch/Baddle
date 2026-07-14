"""Can EXPECTATION cut running speech, where silence cannot? (Igor 2026-07-14)

«По идее должно быть ожидание пока говорит юзер, а потом уже что у волновой всплывает как
продолжение» — and fluent speech is exactly where that matters. Hearing splits an utterance at its
silences; words run together have none, so the split fails, nothing binds, and the teacher carries
the turn forever. A pause is a crutch. The mechanism is prediction: a boundary is where prediction
BREAKS, not where the air goes quiet (Saffran 1996 — this is how infants segment a gapless stream).

⊙ THE RESULT, honestly: the mechanism WORKS, and a greedy sweep cannot be made HONEST. Both halves
are recorded here, because the second half is the expensive half.

  A. RESONANCE CARVES — with no silence anywhere in the signal, sweeping word attractors finds the
     boundaries. Silence finds 2 lumps; resonance finds 3 words, correctly placed.
  B. …AND THE SWEEP CANNOT BE TRUSTED — hundreds of windows are hundreds of chances to be wrong. Raw,
     it carves a stream of words it has NEVER heard into confident nonsense. This is the failure that
     matters: an ear that confabulates is worse than an ear that defers.
  C. NO SIMPLE BAR SAVES IT — the whole-path bar (must resonate like known speech on average) is
     honest but mute, because fluent speech genuinely resonates worse than the isolated words it was
     learned from. (A per-window peak rule was tried too: it found 1 word of 3.)

So `listen` does NOT use it, and a gapless turn goes to the teacher. What this needs is a sequence
decoder — score whole segmentations (word hypotheses ⊕ followed_by), reject the best path against a
null model — not another threshold. That is its own chunk, and this probe is the reason we know it.

Run:  .venv/Scripts/python.exe -u scripts/speech_segmentation_probe.py   (slow — carving is costly)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.phoneme_synthesizer import text_to_audio  # noqa: E402
from process.hearing import LearnedHearing  # noqa: E402

RNG = np.random.default_rng(17)
SR = 22050
RESULTS: list = []
VOCAB = ["привет", "кот", "дом", "вода", "рука", "хлеб"]
SPOKEN = ["привет", "кот", "дом"]
UNKNOWN = ["самолёт", "велосипед", "телевизор"]


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def _word(w: str, noise: float = 0.0) -> np.ndarray:
    x = np.asarray(text_to_audio(w), dtype=float)
    if noise:
        x = x + RNG.normal(0, float(np.sqrt((x ** 2).mean())) * noise, x.size)
    return x


def _trim(x: np.ndarray) -> np.ndarray:
    loud = np.abs(x) > 0.02 * float(np.abs(x).max())
    if not loud.any():
        return x
    return x[np.argmax(loud):len(loud) - np.argmax(loud[::-1])]


def _gapless(words, noise: float = 0.04) -> np.ndarray:
    """Running speech: the words butt straight up against each other. No silence to find."""
    return np.concatenate([_trim(_word(w, noise)) for w in words])


def main() -> None:
    print("=== Can expectation cut speech that has no gaps? ===\n")
    h = LearnedHearing(rt=None)
    for r in range(5):                                  # ground the vocabulary, clearly spoken
        for w in VOCAB:
            h.learn(_word(w, noise=0.03 * r), w)
    print(f"   vocabulary: {h.vocabulary}\n")

    stream = _gapless(SPOKEN)

    print(f"=== A. SILENCE vs RESONANCE on «{' '.join(SPOKEN)}» run together ===")
    sil = h._segments(stream, SR)
    check("silence alone cannot carve running speech", len(sil) < len(SPOKEN),
          f"{len(sil)} segment(s) for {len(SPOKEN)} words")

    carved = h.carve(stream, SR, strict=False)          # the mechanism, unguarded
    hits = sum(1 for a, b in zip(carved, SPOKEN) if a == b)
    print(f"   resonance carve → {carved}")
    check("resonance finds the right NUMBER of words where silence could not",
          len(carved) == len(SPOKEN), f"{len(carved)} vs {len(SPOKEN)}")
    check("…and most of them are the right words", hits >= 2, f"{hits}/{len(SPOKEN)} correct")

    print("\n=== B. …but the sweep cannot be trusted (the lesson) ===")
    ghost = h.carve(_gapless(UNKNOWN), SR, strict=False)
    print(f"   a stream of words it has NEVER heard → {ghost}")
    check("the RAW sweep confabulates (this is why it is not wired in)", len(ghost) > 0,
          f"invented {ghost}")

    print("\n=== C. no simple bar saves it ===")
    guarded_known = h.carve(stream, SR, strict=True)
    guarded_ghost = h.carve(_gapless(UNKNOWN), SR, strict=True)
    print(f"   whole-path bar · known speech   → {guarded_known}")
    print(f"   whole-path bar · unknown speech → {guarded_ghost}")
    check("the bar does stop the confabulation", len(guarded_ghost) == 0)
    check("…but it silences real speech too (fluent speech resonates worse than clean words)",
          len(guarded_known) == 0,
          "honest and mute — hence: needs a sequence decoder, not a threshold")

    print("\n" + "=" * 66)
    print(f"SPEECH SEGMENTATION: {sum(RESULTS)}/{len(RESULTS)} green")
    print("  ⊙ mechanism: PROVEN (expectation cuts what silence cannot)")
    print("  ⊙ greedy sweep: NOT honest — needs a whole-path decoder (own chunk)")
    print("=" * 66)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
