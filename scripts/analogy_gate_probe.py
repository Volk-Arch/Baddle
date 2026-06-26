"""analogy_gate_probe — does the analogy channel fire only «когда неочевидно»? (engagement-ladder gate)

Igor 2026-06-25. The recall-side topology analogy (role_match slice-2) used to fire EVERY turn — but
analogy is a FALLBACK rung: people search for connections when something isn't obvious, not every step.
`_input_settled(retrieved)` is the gate: if a retrieval hit STANDS OUT over the rest (substrate-relative
adaptive_resonance_threshold, the same standout test the ladder's step-4 detector uses), the input found
direct material → the analogy channel stays quiet. Only when nothing stood out (or the retrieval is thin)
does slice-2 reach for a cross-domain role-mate.

Verdict: a strong standout retrieval → settled (analogy SKIPPED); a flat / thin / empty retrieval →
not settled (analogy FIRES). No embedder.  Run:  python scripts/analogy_gate_probe.py
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from process.chat import _input_settled  # noqa: E402


def _r(sims):
    return [(i, s) for i, s in enumerate(sims)]   # (node_id, sim), sorted desc as retrieve_similar returns


CASES = {
    "strong standout (one dominant hit)":
        _r([0.92, 0.44, 0.43, 0.43, 0.42, 0.42, 0.41, 0.41, 0.40, 0.40, 0.40, 0.40]),
    "flat — no winner":
        _r([0.50, 0.50, 0.50, 0.49, 0.49, 0.49, 0.50, 0.49, 0.50, 0.49, 0.50, 0.49]),
    "thin (one hit, no rest to judge)":
        _r([0.80]),
    "empty (nothing matched directly)":
        _r([]),
}
EXPECT = {
    "strong standout (one dominant hit)": True,    # settled → analogy SKIPPED
    "flat — no winner": False,                     # not settled → analogy FIRES
    "thin (one hit, no rest to judge)": False,     # not settled → analogy FIRES
    "empty (nothing matched directly)": False,     # not settled → analogy FIRES
}


def main() -> None:
    print(f"{'case':<38}{'settled':>9}{'expect':>8}   analogy")
    ok_all = True
    for label, retrieved in CASES.items():
        got = _input_settled(retrieved)
        exp = EXPECT[label]
        ok = got == exp
        ok_all = ok_all and ok
        analogy = "QUIET (skip)" if got else "FIRES"
        print(f"{label:<38}{str(got):>9}{str(exp):>8}   {analogy}  {'✓' if ok else '✗'}")

    print("\n   " + (
        "ANALOGY IS A FALLBACK — it stays quiet when the input found a standout direct match, and fires only\n"
        "   when nothing stood out (flat / thin / empty retrieval). «Связи когда неочевидно, не каждый шаг»\n"
        "   (Igor). Substrate-relative gate, no magic threshold — same standout test as the ladder's step 4."
        if ok_all else
        "GATE WRONG — settled/fire decision didn't match expectation (see ✗); the standout test needs tuning."))
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
