"""flow_line_probe — does the EMERGENT (EMA) flow line fire on a topic JUMP, not within a thread?

Line 2 (Igor): a topic jump off the current thread is its own question. The thread is an embedder-EMA
of inputs (lives from turn 1, ~2-3 message memory); CONTINUITY = cosine(input, thread); a jump =
thread-SURPRISE (1−continuity) is an outlier-HIGH vs the substrate's own running thread-surprise
(EMA mean+σ). No «прогрев ≥N» cutoff — it warms over a couple of turns.

Prints the real surprise / mean / bar so the numbers are visible. Wave-only (no LLM), fast.

Run: BADDLE_TEXT_ENCODER=api python scripts/flow_line_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from api.runtime import Runtime
from process.open_question import _input_breaks_flow

print("constructing FRESH substrate (wave-only, no LLM)…", flush=True)
rt = Runtime(auto_load=False)
rt.wave_only_global = True


def _surprise_now(text):
    """The thread-surprise _input_breaks_flow will see, computed BEFORE it updates the EMA."""
    prev = getattr(rt, "_thread_emb", None)
    if prev is None:
        return None
    emb = np.asarray(rt.text_encoder.encode(text), dtype=float)
    emb = emb / (float(np.linalg.norm(emb)) or 1.0)
    return 1.0 - float(emb @ prev)


SCRIPT = [
    ("привет, я работаю врачом в больнице", None), ("у меня часто ночные дежурства", False),
    ("за смену осматриваю десятки пациентов", False), ("бывают очень тяжёлые случаи", False),
    ("после смены я совсем без сил", False), ("коллеги тоже постоянно устают", False),
    ("медицина для меня это призвание", False), ("я мечтал лечить людей с детства", False),
    ("поступил в мед и не пожалел", False),
    # SHARP SWITCHES
    ("кстати я купил красный велосипед", True),
    ("катаюсь на нём по выходным", False), ("он лёгкий и быстрый", False),
    ("вчера я приготовил пасту с грибами", True),
    ("добавил много чеснока и сыра", False),
    ("иногда я думаю о смысле жизни", True),
    ("и о том, что будет после", False),
    ("кажется, скоро пойдёт дождь", True),
]

print(f"{'turn':>4}  {'flow':>5}  {'surp':>6} {'mean':>6} {'bar':>6}  exp   input")
print("-" * 78)
hits = miss = 0
for i, (text, exp) in enumerate(SCRIPT, 1):
    surp = _surprise_now(text)
    brk = _input_breaks_flow(rt, text)
    m = getattr(rt, "_thread_surp_mean", None)
    var = max(0.0, float(getattr(rt, "_thread_surp_m2", 0.0)) - (m or 0.0) ** 2) if m is not None else 0.0
    bar = (m + 1.5 * var ** 0.5) if m is not None else None
    mark = ""
    if exp is not None:
        ok = (brk == exp)
        mark = "✓" if ok else "✗"
        hits += ok
        miss += (not ok)
    ss = f"{surp:+.3f}" if surp is not None else "  —   "
    ms = f"{m:+.3f}" if m is not None else "  —   "
    bs = f"{bar:+.3f}" if bar is not None else "  —   "
    print(f"{i:>4}  {('BREAK' if brk else '·'):>5}  {ss:>6} {ms:>6} {bs:>6}  {str(exp):>5} {mark}  {text}")

print(f"\n  flow-line scored: {hits}/{hits + miss} correct "
      f"({'PASS' if miss == 0 and hits > 0 else 'needs work'})")
