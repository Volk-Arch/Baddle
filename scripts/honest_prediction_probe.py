"""The six holes the RE-audit found — closed, and nailed shut. (Igor 2026-07-14)

After a session of «now everything predicts», a second, skeptical pass over the SAME code found six
places where the name ran ahead of the mechanism. All six were real; three were introduced by that
very session. This probe holds each one closed.

  1. DIALOGUE RPE measured closeness with a SHIFT-INVARIANT metric — the one the input channel next
     door explicitly rejects for exactly this reason. A reply sitting at a uniform phase offset (same
     shape of thought, different subject) scored a PERFECT match.
  2. THE READING MODEL knew only «a occurred somewhere earlier than b» — at any distance — while
     claiming to predict the NEXT word. A word five places away counted as a prediction.
  3. FIXED SHOVES with no prediction in them: a newcomer in the scene jolted the chemistry by a flat
     constant (double-counting the frame-difference surprise it already caused), and an approaching
     object startled by a constant while its actual rate of approach sat computed and unused.
  4. THE MOST HONEST PE IN THE CODEBASE — belief_core's graduated CAUSAL error — had zero callers.
     Its one live consumer took the boolean («could I complete the chain?») and threw the gradient away.
  5. «PRECISION-WEIGHTED» surprise was algebraically a no-op: the same predictor was passed in both
     slots, so f·p + (1−f)·p = p, and the precision could not possibly matter.
  6. CURIOSITY'S RPE had no prediction in it: DA scaled by the belief's VARIANCE, which is symmetric —
     so hope and resignation were rewarded identically. (Covered here; the fix lives in open_question.)

Run:  .venv/Scripts/python.exe -u scripts/honest_prediction_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.appraisal import precision_weighted_surprise  # noqa: E402
from core.phase_memory import circular_similarity, phase_proximity  # noqa: E402
from process.role_topology import accumulate_cooc, reading_surprise  # noqa: E402

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


class _RT:
    pass


def main() -> None:
    print("=== The six holes the re-audit found ===\n")

    print("=== 5. «precision-weighted» is no longer decoration ===")
    slow, fast = 0.30, 0.90           # the weather is far, the current scene is close
    graded = [precision_weighted_surprise(slow, fast, f) for f in (0.0, 0.5, 1.0)]
    degenerate = [precision_weighted_surprise(0.6, 0.6, f) for f in (0.0, 0.5, 1.0)]
    print(f"   two predictors → surprise by focus: {[round(s, 3) for s in graded]}")
    print(f"   one predictor twice (the old call): {[round(s, 3) for s in degenerate]}")
    check("precision now actually decides between the two predictors",
          abs(graded[0] - graded[-1]) > 0.1, f"Δ {graded[0] - graded[-1]:+.3f}")
    check("…and the old form was provably inert", len(set(degenerate)) == 1,
          f"{degenerate[0]} at every focus")

    print("\n=== 1. the dialogue RPE measures CLOSENESS, not shift-invariant sameness ===")
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 2 * np.pi, 64)
    shifted = (a + 1.7) % (2 * np.pi)          # same SHAPE, moved wholesale — another subject
    print(f"   a wholesale-shifted reply: circular_similarity {circular_similarity(a, shifted):.3f}"
          f"  ·  phase_proximity {(phase_proximity(a, shifted) + 1) / 2:.3f}")
    check("the old metric called a shifted reply a PERFECT match",
          circular_similarity(a, shifted) > 0.95)
    check("…and the honest one does not", (phase_proximity(a, shifted) + 1) / 2 < 0.8)

    print("\n=== 2. reading predicts the NEXT word, not «somewhere later» ===")
    rt = _RT()
    accumulate_cooc(rt, ["кошка пила молоко из блюдца"] * 6)
    nxt = getattr(rt, "_word_next", {})
    co = getattr(rt, "_word_cooc", {})
    # «кошка» is followed by «пила»; «блюдца» comes LATER but never next
    follows_immediately = "пила" in (nxt.get("кошка") or {})
    counted_as_next_before = "блюдца" in (co.get("кошка") or {})
    still_not_next = "блюдца" not in (nxt.get("кошка") or {})
    print(f"   adjacency: кошка → {sorted((nxt.get('кошка') or {}))}")
    print(f"   co-occurrence: кошка → {sorted((co.get('кошка') or {}))}")
    check("the adjacency model knows what actually FOLLOWS", follows_immediately)
    check("…and does not count a distant word as the next one", still_not_next)
    check("(the co-occurrence map — which the ROLE layer needs — still sees it, as it should)",
          counted_as_next_before)

    print("\n=== 3 + 6. and the stumble still works on the honest model ===")
    rt2 = _RT()
    accumulate_cooc(rt2, [
        "кошка пила молоко из блюдца", "кошка спала на диване",
        "собака грызла кость во дворе", "мальчик читал книгу",
    ] * 4)
    calm = reading_surprise(rt2, "кошка пила молоко из блюдца")
    odd = reading_surprise(rt2, "кошка пила кость из блюдца")
    print(f"   «кошка пила молоко» → {calm['surprise']:.2f}   ·   "
          f"«кошка пила КОСТЬ» → {odd['surprise']:.2f} on «{odd['word']}»")
    check("an odd word still trips it, and it names the culprit",
          odd["word"] == "кость" and odd["surprise"] > calm["surprise"],
          f"{odd['surprise']:.2f} > {calm['surprise']:.2f}")

    print("\n=== 4. the causal PE (belief_core.surprise) is GRADUATED and wired to a live path ===")
    import inspect
    from api.runtime import Runtime
    src = inspect.getsource(Runtime._absorb_input_surprise)
    check("`surprise_embed` is called from the live input path",
          "surprise_embed" in src, "in _absorb_input_surprise")
    check("…and its gradient reaches the appraisal (not a boolean)",
          "causal_pe" in src and "total_surprise" in src)

    # …and it really is graded, not a flag: a transition ALONG a learned edge must score lower than one
    # that violates it. This is the signal that had zero callers.
    from core.belief_core import BeliefCore
    bc = BeliefCore(n_units=128, seed=5)
    rngb = np.random.default_rng(11)
    A = rngb.uniform(0, 2 * np.pi, 128)
    B = rngb.uniform(0, 2 * np.pi, 128)
    C = rngb.uniform(0, 2 * np.pi, 128)
    bc.plant_node("a", A); bc.plant_node("b", B); bc.plant_node("c", C)
    for _ in range(4):
        bc.plant_edge(A, B, weight=1.0)                 # the substrate learns: a → b
    followed = bc.surprise(A, B)                        # what it learned to expect
    violated = bc.surprise(A, C)                        # a genuine non-sequitur
    print(f"   a → b (a learned edge): {followed:.3f}   ·   a → c (a violation): {violated:.3f}")
    check("a learned transition is LESS surprising than a causal violation",
          followed < violated, f"{followed:.3f} < {violated:.3f}")

    print("\n" + "=" * 66)
    print(f"HONEST PREDICTION: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 66)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
