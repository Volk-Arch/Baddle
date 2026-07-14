"""«Вес к S1» — measured at last, and measured as the thing it actually means (Igor 2026-07-14)

The phrase sat in the architecture for months and was quietly ambiguous. One reading promised a GATE:
once confident, the substrate answers alone and the language organ shuts up. That reading is rejected
— teaching the wave to speak COHERENTLY is a hard separate problem, and a language organ given rich
context does not invent; it validates and voices. Turning the organ off for purity would buy ideology
with quality.

So the weight was never about WHO SPEAKS. It is about WHOSE CONTENT — how much of the answer came out
of the substrate's own recall, and how much the organ filled in. That is measurable, and nothing
measured it.

  A. GROUNDED — an answer built from what the substrate recalled scores high.
  B. INVENTED — an answer about something else, while the substrate offered memories, scores ~0.
  C. HONEST WHEN MUTE — if the wave recalled NOTHING, the weight is 0 and `offered` says so. A metric
     of groundedness that flattered itself here would be worthless.
  D. THE CURVE — it accumulates as a running mean, so the claim «the weight shifts to S1» becomes a
     line you can watch instead of a slogan.

Run:  .venv/Scripts/python.exe -u scripts/s1_weight_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process.s1_weight import s1_content_weight  # noqa: E402

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


class _Snap:
    def __init__(self, text):
        self.text = text


class _RT:
    """Only what the metric reads: the memory fragments the substrate put into the prompt."""

    def __init__(self, recalled):
        self._last_chain_snap_refs = [_Snap(t) for t in recalled]


RECALL = ["кошка спала на диване весь вечер", "кошка пила молоко из блюдца"]


def main() -> None:
    print("=== Whose content is in the answer — the substrate's, or the language organ's? ===\n")

    print("=== A. the answer is built from what the substrate recalled ===")
    rt = _RT(RECALL)
    g = s1_content_weight(rt, "Твоя кошка снова спала на диване и пила молоко.")
    print(f"   {g}")
    check("a grounded answer scores high", g["weight"] > 0.6, f"weight={g['weight']}")
    check("…and it is visible how much the substrate had to offer", g["offered"] > 0,
          f"offered={g['offered']}")

    print("\n=== B. the substrate offered memories; the organ talked about something else ===")
    rt2 = _RT(RECALL)
    inv = s1_content_weight(rt2, "Квантовая хромодинамика описывает взаимодействие кварков.")
    print(f"   {inv}")
    check("an invented answer scores ~0", inv["weight"] < 0.1, f"weight={inv['weight']}")
    check("…while still showing the substrate DID have something to say", inv["offered"] > 0,
          f"offered={inv['offered']}")

    print("\n=== C. the wave recalled nothing — say so, don't flatter ===")
    rt3 = _RT([])
    mute = s1_content_weight(rt3, "Расскажу тебе про двигатель внутреннего сгорания.")
    print(f"   {mute}")
    check("nothing recalled → weight 0 (all of it came from the organ)", mute["weight"] == 0.0)
    check("…and `offered` = 0 says WHY, so the zero can't be misread",
          mute["offered"] == 0)

    print("\n=== D. the curve — «вес смещается к S1» becomes a line, not a slogan ===")
    rt4 = _RT(RECALL)
    for _ in range(3):                       # a stretch of grounded turns
        s1_content_weight(rt4, "кошка спала на диване и пила молоко из блюдца")
    grounded_mean = float(rt4._s1_weight_mean)
    rt4._last_chain_snap_refs = []           # …then a stretch with nothing recalled
    for _ in range(3):
        s1_content_weight(rt4, "поговорим о квантовой хромодинамике и кварках")
    after = float(rt4._s1_weight_mean)
    print(f"   mean after grounded turns {grounded_mean:.2f} → after ungrounded turns {after:.2f}")
    check("the curve RISES on grounded turns", grounded_mean > 0.5, f"{grounded_mean:.2f}")
    check("…and FALLS when the substrate stops carrying the content", after < grounded_mean,
          f"{after:.2f} < {grounded_mean:.2f}")

    print("\n" + "=" * 64)
    print(f"S1 WEIGHT: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
