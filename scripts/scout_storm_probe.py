"""scout_storm_probe — WHY does scout fire (near) every tick? Trace the two automatic paths.

Igor 2026-06-17: «scout зовётся постоянно». There are exactly two automatic call sites
(a third is the intentional /api/scout button — paid for by intent, ignored here):

  · PATH A — event-driven (runtime.py:1312): the tick's dissonance block calls `scout_fn` on a
    wave `dissonance` event, rate-limited by a 90s cooldown. BUT `_last_wave_probe_ts` only
    advances when scout CREATED a node (runtime.py:1316) — a BARREN scout (3 attempts, nothing
    novel) does NOT move the cooldown, so the next dissonance re-fires it.

  · PATH B — urge-driven (autonomic.py:186 → maybe_scout → scout_until_no_novelty, CONVERGENT
    up to 15 LLM calls per fire): `run_autonomic` fires the highest-urge drive each tick.
    `_urge_scout = chem[0]·(1−coherence·satiation)` ∝ DA, and `_action_threshold = 0.3·(1.5−DA)`
    FALLS as DA rises — DA bites twice. `question_anticipation` ADDS to chem[0] every tick while
    questions stay open → DA climbs → scout-urge climbs, threshold drops.

Hypothesis: unanswered open questions pump DA monotonically → drive a scout storm via path B.
This probe runs REAL ticks (real chem reversion, not isolated calls) idle, with open questions
vs a no-questions control, counting each path at its true call site.

Run:  BADDLE_TEXT_ENCODER=char python scripts/scout_storm_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")   # offline embedder, no LM Studio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _build():
    """Fresh Runtime with the LLM gates forced open and a fast, deterministic, VARYING mock
    chat (so scout can actually find novelty and create nodes). Wrap the two scout call sites
    at their real names to count fires per path without touching runtime code."""
    import api.runtime as R
    import process.autonomic as A
    import process.scout as S
    from api.runtime import Runtime

    rt = Runtime(auto_load=False)
    # Force the OFFLINE char encoder regardless of the saved /api/config — the probe measures scout
    # FIRING dynamics, not embedding quality, and a config-pinned `api` backend hangs encode() on a
    # dead LM Studio (precedence is config-file > env, so BADDLE_TEXT_ENCODER=char alone won't do it).
    from adapters.text import CharTextEncoder
    rt.text_encoder = CharTextEncoder(rt.char_encoder)

    state = {"chat": 0}

    def _mock_chat(*a, **k):
        state["chat"] += 1
        return f"смежная мысль номер {state['chat']} про что-то другое"

    rt.llm_gateway.chat = _mock_chat
    rt._llm_active = lambda: True          # force the central gates open
    rt._llm_busy = lambda: False

    counts = {"A": 0, "B": 0}

    _orig_scout_fn = R.scout_fn            # PATH A — runtime.py calls module global scout_fn
    def _wrap_A(*a, **k):
        counts["A"] += 1
        return _orig_scout_fn(*a, **k)
    R.scout_fn = _wrap_A

    _orig_maybe = S.maybe_scout            # PATH B — autonomic Drive fires maybe_scout
    def _wrap_B(rt_):
        counts["B"] += 1
        return _orig_maybe(rt_)
    S.maybe_scout = _wrap_B
    A._DRIVES = None                       # rebuild the registry so the Drive captures _wrap_B

    return rt, counts, state


def _run(label: str, n_open: int, n_ticks: int = 200):
    from process.open_question import note_gap, open_questions
    from process.autonomic import _urge_scout, _action_threshold, _coherence, _satiation

    rt, counts, state = _build()
    rt._last_user_activity_ts = 0.0        # idle — nobody present → path B drives eligible
    topics = [
        "зачем ты записываешь наш разговор",
        "зачем ты взял нож утром на кухне",
        "что это был за звук среди ночи",
    ]
    for i in range(n_open):
        note_gap(rt, topics[i], valence=-0.2)

    da0 = float(rt.loop.state.chem[0])
    print(f"\n=== {label}: idle · {n_open} open questions · {n_ticks} ticks ===")
    print(f"   {'tick':>5} {'DA':>6} {'sat':>5} {'coh':>5} {'urgeS':>6} {'thr':>6} "
          f"{'pathA':>6} {'pathB':>6} {'openQ':>5}")
    for i in range(1, n_ticks + 1):
        rt.tick(1)
        if i == 1 or i % 25 == 0:
            print(f"   {i:>5} {float(rt.loop.state.chem[0]):>6.3f} {_satiation(rt):>5.2f} "
                  f"{_coherence(rt):>5.2f} {_urge_scout(rt):>6.3f} {_action_threshold(rt):>6.3f} "
                  f"{counts['A']:>6} {counts['B']:>6} {len(open_questions(rt)):>5}")
    da1 = float(rt.loop.state.chem[0])
    print(f"   → DA {da0:.3f}→{da1:.3f} (Δ{da1 - da0:+.3f})   "
          f"scout fires: path A={counts['A']}  path B={counts['B']}   "
          f"open now={len(open_questions(rt))}   mock_chat_calls={state['chat']}")
    return counts["A"], counts["B"], da0, da1


def main() -> None:
    print("scout has TWO automatic call paths (third = /api/scout, intentional, excluded):")
    print("   A event  runtime.py:1312   on wave dissonance, cooldown 90s (advances ONLY on a node)")
    print("   B urge   autonomic → maybe_scout   urge_scout ∝ DA, threshold ↓ as DA ↑ (convergent ×15)")

    a_ctl, b_ctl, da0_ctl, da1_ctl = _run("CONTROL — no questions", n_open=0)
    a_st, b_st, da0_st, da1_st = _run("STORM — 3 open questions", n_open=3)

    print("\n=== verdict ===")
    print(f"   path B scout fires:   control {b_ctl}/200 ({50.0*b_ctl/100:.0f}%)   "
          f"3-open {b_st}/200 ({50.0*b_st/100:.0f}%)")
    print(f"   DA drift:   control Δ{da1_ctl - da0_ctl:+.3f}   3-open Δ{da1_st - da0_st:+.3f}")
    structural = min(b_ctl, b_st) > 150        # scout wins almost every tick, with OR without questions
    da_decoupled = abs((da1_st - da0_st) - (da1_ctl - da0_ctl)) < 0.10
    print("   → scout fires ~every tick in BOTH → STRUCTURAL tonic-drive storm, not question-driven"
          if structural else "   → path-B firing is question-sensitive")
    print("   → DA: questions no longer pump it past idle drift (anticipation removed) ✓"
          if da_decoupled else "   → DA still question-amplified — anticipation not fully removed")


if __name__ == "__main__":
    main()
