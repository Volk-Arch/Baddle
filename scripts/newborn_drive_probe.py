"""A newborn substrate must not be BORED. (Igor 2026-07-14: «он на чистом запуске сразу рвётся гонять»)

On a clean start the substrate immediately grabbed the wheel and went driving — before it had met
anyone, seen anything, or lived a single minute. Igor caught it in the LM Studio logs, and it was
also why the chat crawled: an autonomous substrate that believes it is alone lets its DMN loose on
the single LLM worker, and the human's turn queues behind it.

The cause is one line, and it is the SAME class of error this session already found three times in
hearing: with no distribution to speak against, «I don't know» was reported as an extreme.

    spare = «energy ABOVE my norm»

A surplus is by definition RELATIVE — above MY norm. A substrate with no history HAS no norm, so it
cannot have a surplus; it was simply born full. But the cold-start prior read a full tank as maximum
spare capacity, so the growth drive («хочу покататься» = growth × spare) sat at its ceiling on tick
one. A DEFICIT can still be judged absolutely — an empty tank is bad however young you are — so only
the above-tail changes.

  A. A NEWBORN DOESN'T ITCH TO DRIVE — full energy, no history → no surplus, no ride.
  B. …BUT IT CAN STILL BE IN DISTRESS — an empty tank presses even with no history (deficit is
     absolute; boredom is not).
  C. A LIVED SUBSTRATE DOES FEEL SURPLUS — once it knows its own norm, energy above that norm is
     real spare capacity, and the drive returns.
  D. …AND ONLY THEN — the same lived substrate, sitting at or below its norm, feels no surplus.

Run:  .venv/Scripts/python.exe -u scripts/newborn_drive_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from process.self_goals import (  # noqa: E402
    _ACT_PRESSURE, _DRIVE_MIN_SAMPLES, _ENERGY_NEUTRAL, _PRIOR_ENERGY_SPAN, _tail_pressure,
)

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def _spare(energy: float, history) -> float:
    return _tail_pressure(energy, history, _ENERGY_NEUTRAL, _PRIOR_ENERGY_SPAN, below=False)


def _deficit(energy: float, history) -> float:
    return _tail_pressure(energy, history, _ENERGY_NEUTRAL, _PRIOR_ENERGY_SPAN, below=True)


def main() -> None:
    print("=== A newborn substrate must not be bored ===\n")
    print(f"   the ride fires at pressure ≥ {_ACT_PRESSURE}; a norm takes "
          f"{_DRIVE_MIN_SAMPLES} samples (~10 min of life)\n")

    print("=== A. newborn, full of energy, no history ===")
    newborn = _spare(1.0, [])
    print(f"   energy 1.00, no norm → spare {newborn:.2f}")
    check("a newborn feels NO surplus (it was born full, not bored)", newborn == 0.0,
          f"spare={newborn:.2f}")
    check("…so the growth drive cannot reach the wheel", newborn < _ACT_PRESSURE,
          f"{newborn:.2f} < {_ACT_PRESSURE}")

    print("\n=== B. …but a newborn CAN still be in distress ===")
    empty = _deficit(0.05, [])
    print(f"   energy 0.05, no norm → deficit {empty:.2f}")
    check("an empty tank presses even with no history (deficit is absolute)", empty > 0.5,
          f"deficit={empty:.2f}")

    print("\n=== C. a LIVED substrate does feel surplus, once it knows its norm ===")
    lived = [0.45 + 0.02 * (i % 5) for i in range(_DRIVE_MIN_SAMPLES + 10)]   # its norm ≈ 0.49
    rested = _spare(0.95, lived)
    print(f"   norm ≈ {sum(lived)/len(lived):.2f}, energy 0.95 → spare {rested:.2f}")
    check("energy well above its OWN norm is real spare capacity", rested > _ACT_PRESSURE,
          f"spare={rested:.2f} ≥ {_ACT_PRESSURE}")

    print("\n=== D. …and only then — at its norm, no surplus ===")
    at_norm = _spare(0.49, lived)
    print(f"   the same substrate, energy 0.49 (its own norm) → spare {at_norm:.2f}")
    check("sitting at its norm, it feels no surplus", at_norm < _ACT_PRESSURE,
          f"spare={at_norm:.2f}")

    print("\n" + "=" * 64)
    print(f"NEWBORN DRIVE: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
