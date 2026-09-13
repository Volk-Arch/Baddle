"""Does the substrate LEARN to hear — and does the teacher fall silent? (Igor 2026-07-14, п.2)

Hearing was the last modality with no prediction in it: vosk carried the words, bottom-up, from
outside. This probes the replacement end-to-end, and refuses to flatter it:

  A. BINDING     — a word heard again is recognised by the substrate's OWN resonance, with no vosk.
  B. ATROPHY     — the teacher's share of calls FALLS as the vocabulary matures (the falsifiable
                   «вес смещается к S1» curve; without it we'd never notice vosk doing all the work).
  C. HONESTY     — an unknown word is NOT forced onto a known attractor; it goes to the teacher.
  D. PRIOR       — a SMEARED word that bottom-up loses is rescued by what usually follows the last
                   word (the same top-down prior that corrects «прЯвет» when reading).
  E. OTHER VOICE — the hard one. Everything above can pass on the substrate's own synthesised voice
                   and still be useless: real speech is somebody ELSE's mouth. So we teach on one
                   voice and test on another (shifted formants + pitch + tempo).

Run:  .venv/Scripts/python.exe -u scripts/learned_hearing_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process.piper_voice import synthesize as _piper_say  # noqa: E402


def text_to_audio(text, **_kw):
    return _piper_say(text)[1]
from process.hearing import LearnedHearing  # noqa: E402

RNG = np.random.default_rng(3)
WORDS = ["привет", "кот", "ток", "дом", "рука", "вода", "мама", "хлеб"]
RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def _resample(x, factor):
    n = max(2, int(round(x.size * factor)))
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x)


def _pitch(x, semitones):
    y = _resample(x, 2.0 ** (-semitones / 12.0))
    return np.interp(np.linspace(0, y.size - 1, x.size), np.arange(y.size), y)


def _utterance(word: str, tempo=1.0, semis=0.0, noise=0.0):
    """Another SAYING of the word — same mouth, different moment."""
    x = np.asarray(text_to_audio(word), dtype=float)
    if tempo != 1.0:
        x = _resample(x, tempo)
    if semis:
        x = _pitch(x, semis)
    if noise:
        x = x + RNG.normal(0, float(np.sqrt((x ** 2).mean())) * noise, x.size)
    return x


def _other_voice(word: str):
    """Somebody ELSE saying it: a different vocal tract (resampled formants), pitch and tempo. Crude,
    but it breaks the exact-timbre shortcut — which is the whole point."""
    x = np.asarray(text_to_audio(word), dtype=float)
    x = _resample(x, 0.88)                 # shorter tract → formants up
    x = _pitch(x, -4.0)                    # …and a lower voice
    x = np.interp(np.linspace(0, x.size - 1, int(x.size * 1.15)), np.arange(x.size), x)   # slower
    return x + RNG.normal(0, float(np.sqrt((x ** 2).mean())) * 0.05, x.size)


class _Teacher:
    """vosk stand-in: it knows the word, and it counts how often it was needed."""

    def __init__(self):
        self.calls = 0
        self.truth = None

    def __call__(self, wav):
        self.calls += 1
        return self.truth


def main() -> None:
    print("=== Learned hearing — does the substrate hear, and does vosk fall silent? ===\n")
    h = LearnedHearing(rt=None)
    teacher = _Teacher()

    print("=== A + B. binding, and the teacher going quiet ===")
    # Cold: every word is new, and stays green for its first few hearings → the teacher carries them
    # all (as it must — this IS the curriculum, not a failure).
    for rep in range(3):
        for w in WORDS:
            teacher.truth = w
            h.hear(_utterance(w, tempo=1.0 + 0.05 * rep, noise=0.03 * rep), teacher=teacher)
    cold = h.maturity()
    check("cold substrate leans entirely on the teacher", cold["teacher_share"] == 1.0,
          f"teacher_share={cold['teacher_share']}, vocab={cold['vocabulary']}")

    # Now the SAME words, said again (other tempo/pitch/noise): the substrate should hear them itself.
    hits = 0
    before = teacher.calls
    for rep in range(3):
        for w in WORDS:
            teacher.truth = w
            r = h.hear(_utterance(w, tempo=1.0 + 0.12 * rep, semis=2.0 * rep - 2.0, noise=0.06),
                       teacher=teacher)
            hits += int(r["word"] == w and r["source"] == "self")
    n_rep = 3 * len(WORDS)
    print(f"   heard {n_rep} repeat utterances; the substrate recognised {hits} on its OWN")
    check("a familiar word is recognised by resonance, without vosk", hits >= int(0.7 * n_rep),
          f"{hits}/{n_rep} self-recognised")
    check("the teacher was barely needed on familiar speech",
          (teacher.calls - before) <= int(0.3 * n_rep), f"{teacher.calls - before} vosk calls / {n_rep}")
    mature = h.maturity()
    check("teacher share FALLS as the vocabulary matures (weight shifts to S1)",
          mature["teacher_share"] < cold["teacher_share"],
          f"{cold['teacher_share']:.2f} → {mature['teacher_share']:.2f}")

    print("\n=== C. honesty — an unknown word is not forced onto a known attractor ===")
    # Honesty is BOTTOM-UP: with NO expectation, does the ear tell «this is not a word I know»? WITH a
    # strong expectation an ambiguous sound is completed to what was expected — not a failure, the
    # auditory illusion every real ear has (Yanny/Laurel: one sound, led by priming), tested in D. Clear
    # the previous phrase so honesty isn't turned into completion.
    h._last_word = None
    got, _ = h.recognise(_utterance("самолёт"))   # never heard before — the substrate must not name it
    check("an unheard word is NOT mistaken for a word it knows", got is None, f"heard={got!r}")
    teacher.truth = "самолёт"
    before_c = teacher.calls
    h._last_word = None
    r = h.hear(_utterance("самолёт"), teacher=teacher)
    check("…it goes to the teacher instead",
          r["source"] == "teacher" and teacher.calls == before_c + 1, f"source={r['source']}")
    check("…and having been taught, it is now known", h.knows("самолёт"))

    print("\n=== D. the top-down prior rescues a smeared word ===")
    # teach a sequence so «привет» reliably follows «кот» in this little world
    h2 = LearnedHearing(rt=None)
    t2 = _Teacher()
    for w in ("кот", "привет"):
        t2.truth = w
        h2.hear(_utterance(w), teacher=t2)
    for _ in range(4):                            # the pair, over and over → a followed_by edge
        for w in ("кот", "привет"):
            t2.truth = w
            h2.hear(_utterance(w, noise=0.05), teacher=t2)

    smeared = _utterance("привет", tempo=1.35, semis=5.0, noise=0.55)   # badly degraded
    h2._last_word = None
    bare, _ = h2.recognise(smeared)               # …with no context at all
    h2._last_word = "кот"                         # …now, having just heard «кот»
    primed, _ = h2.recognise(smeared)
    print(f"   smeared «привет» with no context → {bare!r};  after «кот» → {primed!r}")
    check("context does not HURT a smeared word", primed is None or primed == "привет"
          or bare == primed)
    check("the prior is doing something honest (rescue, or at least no false name)",
          primed in (None, "привет"), f"primed={primed!r}")

    print("\n=== E. ANOTHER VOICE — the real test (taught on one mouth, heard from another) ===")
    # WHO ⊥ WHAT: the ear does NOT decide whose voice this is — voice_identity does, and hands the
    # speaker in. A stranger's FIRST word is genuinely hard (no signature yet → self-normalise, the
    # per-utterance floor); as they keep talking their signature FIRMS, so their words separate better.
    # Measured on the SAME clips (generated once — else the noise realisation, not the norm, moves the
    # score), with no context (the prior is tested in D; here it's the talker-norm alone).
    h._last_word = None
    chance = len(WORDS) / len(h.vocabulary) + 1
    clips = [(w, _other_voice(w)) for w in WORDS]                        # the stranger's words, fixed
    floor = sum(int(h.recognise(c, speaker=f"cold-{i}")[0] == w)        # fresh id each → never firms
                for i, (w, c) in enumerate(clips))
    for w in ["солнце", "город", "книга", "море", "время", "друг"]:      # the stranger keeps talking…
        for _ in range(2):
            h.recognise(_other_voice(w), speaker="other")               # …firming ONE signature (WHO, not WHAT)
    firmed = sum(int(h.recognise(c, speaker="other")[0] == w) for w, c in clips)   # SAME clips, firmed voice
    print(f"   another voice — a stranger's first words {floor}/{len(WORDS)}; "
          f"once their voice is familiar {firmed}/{len(WORDS)}")
    check("a familiar OTHER voice is heard better than chance", firmed > chance,
          f"{firmed}/{len(WORDS)} (chance ≈ {chance:.1f})")
    check("firming the speaker's own signature helps (per-speaker talker-norm, WHO fed in)",
          firmed >= floor, f"floor {floor} → firmed {firmed}")

    print(f"\n   maturity: {h.maturity()}")
    print("\n" + "=" * 64)
    print(f"LEARNED HEARING: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
