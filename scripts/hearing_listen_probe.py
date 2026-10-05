"""The listening TRACT — does the substrate hear a spoken PHRASE, and does vosk go quiet there?

`learned_hearing_probe` proved the organ on single words. This probes what the microphone actually
delivers: a whole spoken turn. Three things have to hold, and one boundary has to stay honest.

  A. SEGMENTATION — an utterance is cut at its own silences (a substrate-relative bar: a fraction of
     the sound's median energy, so a whisper and a shout segment alike).
  B. HEARS THE PHRASE ITSELF — once the words are grounded, a whole turn is transcribed by the
     substrate's own resonance and the teacher is never called (source='self').
  C. ATROPHY ON A REAL TRACT — the teacher's share falls as the same phrases recur.
  D. HONEST BOUNDARY — running speech with no gaps stays ONE segment. Then the teacher's word count
     disagrees with the split, and nothing is bound: mis-binding a sound to the wrong label would
     poison the vocabulary permanently, so that turn is carried, not learned from. This probe asserts
     that silence rather than hiding it.

Run:  .venv/Scripts/python.exe -u scripts/hearing_listen_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.determinism import pin  # noqa: E402
pin()                                      # рот без шума и сиды — судья повторяем (шум piper качал его прогон от прогона)
from speech.mouth import synthesize as _piper_say  # noqa: E402


def text_to_audio(text, **_kw):
    return _piper_say(text)[1]
from hearing.words import LearnedHearing  # noqa: E402

RNG = np.random.default_rng(5)
SR = 22050
RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def _say(words, gap_ms: int = 140, noise: float = 0.04) -> np.ndarray:
    """Speak a phrase: each word, with a silence between them (as a person speaking clearly)."""
    gap = np.zeros(int(SR * gap_ms / 1000.0))
    parts = []
    for w in words:
        x = np.asarray(text_to_audio(w), dtype=float)
        if noise:
            x = x + RNG.normal(0, float(np.sqrt((x ** 2).mean())) * noise, x.size)
        parts.append(x)
        parts.append(gap)
    return np.concatenate(parts[:-1])


def _run_together(words) -> np.ndarray:
    """The same words with NO gaps — running speech, the case the split cannot serve.

    The synthesiser leaves a little silence at each word's edges, so a naive concatenation still
    has gaps in it (and the splitter, correctly, finds them). Trim the edges first, so this really
    is the elided-speech case and not a fake one."""
    out = []
    for w in words:
        x = np.asarray(text_to_audio(w), dtype=float)
        loud = np.abs(x) > 0.02 * float(np.abs(x).max())
        if loud.any():
            x = x[np.argmax(loud):len(loud) - np.argmax(loud[::-1])]
        out.append(x)
    return np.concatenate(out)


class _Teacher:
    def __init__(self, truth: str = ""):
        self.calls = 0
        self.truth = truth

    def __call__(self, wav):
        self.calls += 1
        return self.truth


def main() -> None:
    print("=== The listening tract — a spoken PHRASE, not a lone word ===\n")
    h = LearnedHearing()
    PHRASE = ["привет", "кот", "дом"]
    OTHER = ["вода", "рука", "хлеб"]

    print("=== A. an utterance is cut at its own silences ===")
    segs = h._segments(_say(PHRASE))
    print(f"   «{' '.join(PHRASE)}» → {len(segs)} segments")
    check("the phrase splits into one segment per word", len(segs) == len(PHRASE),
          f"{len(segs)} segments for {len(PHRASE)} words")

    print("\n=== B + C. the teacher carries it, then falls silent ===")
    t = _Teacher(" ".join(PHRASE))
    r1 = h.listen(_say(PHRASE), teacher=t)
    print(f"   1st hearing: source={r1['source']!r} text={r1['text']!r}")
    check("cold: the teacher carries the phrase", r1["source"] == "teacher" and t.calls == 1)
    bound = sorted(h.to_dict()["trajectories"])            # что ухо выучило — снаружи видно по связке
    check("…and its words were bound to the segments", all(w in bound for w in PHRASE), f"vocabulary={bound}")

    # more hearings ground the attractors (a word is not learned from one exposure — and the
    # familiarity guard is deliberately conservative, so a word earns self-recognition slowly)
    for k in range(4):
        h.listen(_say(PHRASE, gap_ms=150 + 5 * k, noise=0.04 + 0.005 * k), teacher=t)
    t2 = _Teacher(" ".join(PHRASE))
    r2 = h.listen(_say(PHRASE, gap_ms=130, noise=0.06), teacher=t2)
    print(f"   after grounding: source={r2['source']!r} text={r2['text']!r}, "
          f"teacher called {t2.calls}×")
    check("the substrate now hears the whole phrase ITSELF", r2["source"] == "self",
          f"source={r2['source']!r}")
    check("…without calling the teacher at all", t2.calls == 0)
    check("…and it heard the right words", r2["text"] == " ".join(PHRASE), f"«{r2['text']}»")

    t_rep = _Teacher(" ".join(PHRASE))       # доля учителя — по его же вызовам, не по счётчику в ухе
    for _ in range(3):                        # keep hearing the same phrase — the teacher should idle
        h.listen(_say(PHRASE, gap_ms=150, noise=0.05), teacher=t_rep)
    share = t_rep.calls / 3
    check("the teacher's share falls as the same phrases recur", share < 0.5, f"teacher_share={share:.2f}")

    print("\n=== an UNKNOWN phrase still goes to the teacher (no confabulation) ===")
    t3 = _Teacher(" ".join(OTHER))
    r3 = h.listen(_say(OTHER), teacher=t3)
    check("words never heard are not guessed from the known ones",
          r3["source"] in ("teacher", "mixed") and t3.calls == 1, f"source={r3['source']!r}")

    print("\n=== D. the honest boundary — running speech with no gaps ===")
    h2 = LearnedHearing()
    t4 = _Teacher(" ".join(PHRASE))
    run_on = _run_together(PHRASE)
    n_seg = len(h2._segments(run_on))
    r4 = h2.listen(run_on, teacher=t4)
    learned = sorted(h2.to_dict()["trajectories"])
    print(f"   no-gap speech → {n_seg} segment(s) for {len(PHRASE)} words; learned: {learned}")
    check("the split does not invent word boundaries that aren't there", n_seg < len(PHRASE),
          f"{n_seg} segments")
    check("…so NOTHING is bound (a wrong label would poison the word for good)",
          learned == [], f"vocabulary={learned}")
    check("…and the turn is still carried by the teacher", r4["text"] == " ".join(PHRASE))

    print("\n" + "=" * 64)
    print(f"LISTENING TRACT: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
