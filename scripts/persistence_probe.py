"""Does what the senses LEARNED survive a restart? (Igor 2026-07-14, «персистентность в первую очередь»)

It did not. The bundle saved the soul, the graph, the action log, the known people — but nothing the
eye or the ear had learned. So every boot: the alphabet gone, the drawable shapes gone, the heard
words gone. Which quietly hollowed out the central claim of learned hearing — the atrophy curve
(teacher 1.00 → 0.25) RESET on every start, the substrate re-learned «привет» from zero each time,
and vosk could never actually fall silent. It only fell silent within a session.

Maturity that doesn't accumulate across a life is not maturity. This probe holds the fix to that:

  A. THE EAR REMEMBERS — words learned before the restart are recognised after it, by the substrate's
     own resonance, with NO teacher call.
  B. THE CURVE CONTINUES — the teacher's share carries over rather than resetting to 1.0.
  C. THE GUARD SURVIVES — «what a known word feels like» (the bar that stops confabulation) is
     restored too. Relearning it from zero would leave a grounded vocabulary briefly unguarded —
     which is precisely when it hallucinated before.
  D. ⊗ THE EYE'S HALF went with reading 08-28 — it tested the letters floor, not the eye
     read and still draw from memory.
  E. NOTHING IS LOST BY NOT LOOKING — a run that never opens the eye must not erase what an earlier
     one learned (the organs are lazy; a naive save would have written null over them).

Run:  .venv/Scripts/python.exe -u scripts/persistence_probe.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.runtime import Runtime  # noqa: E402
from process.piper_voice import synthesize as _piper_say  # noqa: E402


def text_to_audio(text, **_kw):
    return _piper_say(text)[1]

RNG = np.random.default_rng(23)
RESULTS: list = []
WORDS = ["привет", "кот", "дом", "вода", "рука", "хлеб"]


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def _say(w: str, noise: float = 0.0) -> np.ndarray:
    x = np.asarray(text_to_audio(w), dtype=float)
    if noise:
        x = x + RNG.normal(0, float(np.sqrt((x ** 2).mean())) * noise, x.size)
    return x


def main() -> None:
    print("=== Does the learned life survive a restart? ===\n")
    tmp = Path(tempfile.mkdtemp()) / "bundle.json"

    # ── life 1 — learn ────────────────────────────────────────────────────────────────
    rt = Runtime()
    for r in range(4):                                   # ground a vocabulary by ear
        for w in WORDS:
            rt.ear.hearing.learn(_say(w, noise=0.03 * r), w)
    rt.ear.hearing.teacher_calls, rt.ear.hearing.own_calls = 12, 8    # a lived curve, mid-atrophy

    before = rt.ear.hearing.maturity()
    print(f"   life 1: heard {before['vocabulary']} words, teacher_share={before['teacher_share']}")
    # ⊗ ЗРИТЕЛЬНАЯ ПОЛОВИНА ЭТОЙ ПРОБЫ БЫЛА ЭТАЖОМ БУКВ (`_letter_concepts` · `_letter_forms` ·
    #   `_object_forms` · `_word_memory` · кривая учителя) и ушла с ним 08-28. Вопрос «переживает ли
    #   выученное перезапуск» остаётся живым на СЛУХЕ; для зрения он вернётся, когда чтение
    #   переделается от обычного зрения, а не от наследования видеотика.
    res = rt.save(tmp)
    check("the bundle writes", res.get("ok"), f"{res.get('bytes', 0) / 1024:.0f} KB")

    # ── life 2 — a fresh process, loading that bundle ─────────────────────────────────
    rt2 = Runtime()
    rt2.load(tmp)

    print("\n=== A + B + C. the ear ===")
    mat = rt2.ear.hearing.maturity()
    print(f"   life 2 wakes with: {rt2.ear.hearing.vocabulary}")
    check("the words are still there", set(rt2.ear.hearing.vocabulary) == set(WORDS),
          f"{len(rt2.ear.hearing.vocabulary)}/{len(WORDS)}")

    heard = [rt2.ear.hearing.recognise(_say(w, noise=0.06))[0] for w in WORDS]
    hits = sum(1 for a, b in zip(heard, WORDS) if a == b)
    check("…and it recognises them by its OWN resonance after the restart", hits >= 4,
          f"{hits}/{len(WORDS)} heard without a teacher")

    check("the atrophy curve CONTINUES (does not reset to 1.0)",
          abs(mat["teacher_share"] - before["teacher_share"]) < 1e-9,
          f"teacher_share {before['teacher_share']} → {mat['teacher_share']}")
    check("the anti-confabulation guard survived", rt2.ear.hearing._match_n >= 4,
          f"match_n={rt2.ear.hearing._match_n}")

    unknown, _ = rt2.ear.hearing.recognise(_say("самолёт"))
    check("…and still refuses a word it never heard", unknown is None, f"heard={unknown!r}")

    print("\n=== D. the eye ===")

    print("\n=== E. a run that never opens its eyes must not ERASE them ===")
    rt3 = Runtime()
    rt3.load(tmp)                       # …and never touches rt3.ear.hearing or a VideoStream
    rt3.save(tmp)                       # a naive save would write null over both organs here
    rt4 = Runtime()
    rt4.load(tmp)
    check("the words survive a life that never listened",
          set(rt4.ear.hearing.vocabulary) == set(WORDS), f"{rt4.ear.hearing.vocabulary}")

    print("\n" + "=" * 64)
    print(f"PERSISTENCE: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
