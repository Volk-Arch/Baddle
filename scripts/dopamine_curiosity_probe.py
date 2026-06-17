"""dopamine_curiosity_probe — dopamine as the vc.ru article models it (Schultz RPE + Berridge wanting).

Igor 2026-06-16: dopamine is NOT a flat reward for an answer. It is:
  (1) WANTING is STRUCTURAL — an open question's pull lives in its Zeigarnik charge (the node's
      Beta variance), NOT in a DA level; merely standing open does NOT pump DA (the old per-tick
      integrator did → action-threshold collapse → scout storm, see scout_storm_probe);
  (2) a positive reward-PREDICTION-ERROR on an answer that RESOLVES a question — a DA выброс scaled
      by cleared uncertainty × how sharply the answer landed (`resolution`), VARYING not flat;
  (3) a NEGATIVE RPE when a question goes unanswered — DA подавление + felt dip;
  (4) wanting ≠ liking — `novelty_satiation` (liking, «доволен») is a separate contour.

Run: BADDLE_TEXT_ENCODER=api python scripts/dopamine_curiosity_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")   # resolution = answer↔question cosine
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    from process.open_question import (
        note_gap, close_question, maybe_close_question, open_questions)
    from process.scout import _node_uncertainty

    rt = Runtime(auto_load=False)
    st = rt.loop.state

    print("=== 1. WANTING is STRUCTURAL (Zeigarnik charge), NOT a DA level — open Qs DON'T pump DA ===")
    st.chem[0] = 0.50
    da0 = float(st.chem[0])
    for t in ("зачем ты записываешь разговор", "зачем ты взял нож", "что значит этот звук"):
        note_gap(rt, t, valence=-0.2)            # three open, max-uncertainty loops
    da1 = float(st.chem[0])                        # merely standing open must NOT move DA
    pull = max((_node_uncertainty(q) for q in open_questions(rt)), default=0.0)
    # frontier α=β=1 carries the MAX Beta variance (1/12 ≈ 0.083, uniform) — the pull is there,
    # at its peak; DA must not have moved at all (no tonic pump).
    c1 = abs(da1 - da0) < 1e-9 and pull > 0.08
    print(f"   3 open questions → DA {da0:.3f}→{da1:.3f} (unmoved)   Zeigarnik pull={pull:.3f}   "
          f"{_ok(c1)}  (wanting = open-loop charge, not a tonic DA pump)")

    print("\n=== 2. REWARD (positive RPE) — an on-topic answer RESOLVES → DA выброс + liking ===")
    qid = note_gap(rt, "зачем ты записываешь наш разговор", valence=-0.2)
    rt._last_voiced_question = qid
    da2, sat2 = float(st.chem[0]), float(rt.substrate.novelty_satiation)
    closed = maybe_close_question(rt, "записываю наш разговор чтобы потом всё вспомнить")
    da3, sat3 = float(st.chem[0]), float(rt.substrate.novelty_satiation)
    c2 = bool(closed) and da3 > da2 and sat3 >= sat2
    print(f"   closed={closed}   DA {da2:.3f}→{da3:.3f} (выброс)   liking {sat2:.3f}→{sat3:.3f}   {_ok(c2)}")

    print("\n=== 3. NEGATIVE RPE — a question let go UNanswered → DA подавление + felt dip ===")
    qid2 = note_gap(rt, "ещё один открытый вопрос про другое", valence=0.0)
    rt.loop._pending_felt_valence = None
    da4 = float(st.chem[0])
    close_question(rt, qid2, resolved=False)
    da5 = float(st.chem[0])
    dip = getattr(rt.loop, "_pending_felt_valence", None)
    c3 = da5 < da4 and dip is not None and float(dip) < 0
    print(f"   DA {da4:.3f}→{da5:.3f} (подавление)   felt nudge={dip}   {_ok(c3)}")

    print("\n=== 4. RPE is VARYING, not flat — a SHARP answer rewards more than a vague one ===")
    st.chem[0] = 0.50
    qa = note_gap(rt, "зачем ты купил камеру", valence=-0.2)
    rt._last_voiced_question = qa
    maybe_close_question(rt, "купил камеру чтобы снимать на ней видео")     # sharp on-topic
    da_sharp = float(st.chem[0]) - 0.50
    st.chem[0] = 0.50
    qb = note_gap(rt, "зачем ты купил камеру", valence=-0.2)
    rt._last_voiced_question = qb
    maybe_close_question(rt, "ну не знаю, наверное просто так захотелось купить")  # vaguer
    da_vague = float(st.chem[0]) - 0.50
    c4 = da_sharp > da_vague > 0
    print(f"   sharp ΔDA={da_sharp:+.4f}  vs  vague ΔDA={da_vague:+.4f}   {_ok(c4)}  (RPE scales with answer)")

    n = sum([c1, c2, c3, c4])
    print(f"\n  {n}/4 — "
          + ("dopamine = RPE + wanting (article model)" if n == 4 else "needs work"))


if __name__ == "__main__":
    main()
