"""Does the substrate stumble on an ODD WORD planted mid-sentence? (Igor 2026-07-14)

«Можно субстрату читать и предсказывать по мере чтения того что написали — чтобы удивлялся на
вставленные в текст неожиданные слова. Но не в процессе печатания.» Exactly right, and the
distinction matters: predicting a message while it is being TYPED is a different (and probably
pointless) thing. Predicting while READING what was written is how a sentence is actually met — the
reader runs ahead of the text, and trips where the text refuses to go where he was going.

Until now a turn was judged WHOLE: one surprise number for the whole message, computed after all of
it arrived. So a sentence about a familiar subject with one absurd word in the middle read as…
familiar. The word-order model to catch it already existed — `_word_cooc`, grown from every sentence
ever ingested and persisted across lives — and nothing ever read it forward.

  A. THE STUMBLE IS LOCAL — it names the offending WORD and what preceded it, not «the message was
     surprising».
  B. FAMILIAR SENTENCES DON'T JOLT — a sentence made of words that belong together passes quietly.
  C. AN ODD WORD IN A FAMILIAR SENTENCE DOES — the same sentence, one word swapped, trips it.
  D. NOVELTY IS NOT VIOLATION — a word never met is skipped, not shouted about (novelty already has
     its own channel; this measures a KNOWN word turning up where nothing led to it).

Run:  .venv/Scripts/python.exe -u scripts/reading_stumble_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process.role_topology import accumulate_cooc, reading_surprise  # noqa: E402

RESULTS: list = []

# A little life of reading — the substrate's word-order model grows from ordinary sentences.
CORPUS = [
    "кошка пила молоко из блюдца",
    "кошка спала на диване весь вечер",
    "кошка поймала мышку под шкафом",
    "собака грызла кость во дворе",
    "собака бежала через поле быстро",
    "мальчик читал книгу перед сном",
    "мальчик пил молоко утром",
    "девочка рисовала домик карандашом",
    "мама варила суп на кухне",
    "папа чинил машину в гараже",
] * 3


class _RT:
    pass


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def main() -> None:
    print("=== Does it stumble on an odd word, where it reads? ===\n")
    rt = _RT()
    accumulate_cooc(rt, CORPUS)
    print(f"   the substrate has read {len(CORPUS)} sentences; "
          f"its word-order model holds {len(rt._word_cooc)} words\n")

    print("=== B. a sentence whose words belong together passes quietly ===")
    calm = reading_surprise(rt, "кошка пила молоко из блюдца")
    print(f"   «кошка пила молоко» → {calm}")
    check("a familiar sentence barely surprises it", calm is None or calm["surprise"] < 0.5,
          f"surprise={calm['surprise']:.2f}" if calm else "None")

    print("\n=== A + C. the same sentence with an ODD word planted in it ===")
    odd = reading_surprise(rt, "кошка пила кость из блюдца")     # «кость» belongs to the dog
    print(f"   «кошка пила КОСТЬ из блюдца» → {odd}")
    check("it stumbles", odd is not None and odd["surprise"] > 0.5,
          f"surprise={odd['surprise']:.2f}" if odd else "None")
    check("…and it names the OFFENDING WORD, not «the message»", odd and odd["word"] == "кость",
          f"stumbled on «{odd['word']}»" if odd else "—")
    check("…and says what it was reading when it tripped", odd and odd["after"] == "пила",
          f"after «{odd['after']}»" if odd else "—")
    check("the odd word surprises MORE than the honest one",
          odd and (calm is None or odd["surprise"] > calm["surprise"]),
          f"{odd['surprise']:.2f} > {calm['surprise']:.2f}" if (odd and calm) else "—")

    print("\n=== D. a word it has NEVER met is novelty, not a violation ===")
    novel = reading_surprise(rt, "кошка пила гидроксихлорохин из блюдца")
    hit = novel["word"] if novel else None
    print(f"   «кошка пила ГИДРОКСИХЛОРОХИН» → stumbled on {hit!r}")
    check("an unmet word is not reported as a broken expectation", hit != "гидроксихлорохин",
          f"reported {hit!r} instead")

    print("\n=== the substrate's own bar — it habituates to its own reading ===")
    for _ in range(10):
        reading_surprise(rt, "мальчик читал книгу перед сном")
    z_calm = reading_surprise(rt, "мальчик пил молоко утром")
    z_odd = reading_surprise(rt, "мальчик читал кость перед сном")
    print(f"   familiar → z={z_calm['z']:+.2f}   ·   odd word → z={z_odd['z']:+.2f}")
    check("the odd word stands out against its OWN reading history",
          z_odd["z"] > z_calm["z"], f"{z_odd['z']:+.2f} > {z_calm['z']:+.2f}")

    print("\n" + "=" * 64)
    print(f"READING STUMBLE: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
