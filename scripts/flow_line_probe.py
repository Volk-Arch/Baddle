"""flow_line_probe — does the FELT flow line fire on a topic JUMP, not within a thread?

Line 2 (Igor): a topic jump off the current thread is its own question («а это к чему сейчас?»). FELT
since 2026-06-22 — the LAST measured jump-driver removed. The brain FEELS the jolt; it does NOT compute a
topic-fit score. `_input_breaks_flow` reads the input's SEMANTIC surprise against the CURRENT thread
(`_FlowFelt`: 1 − cos(input, thread-EMA) = a prediction-error vs what the thread led it to expect, LC-
noradrenaline), and fires when that surprise STANDS OUT above the substrate's OWN recent thread-surprise
(mean+1.5σ, like the autonomic `_urge_standout`) — with OUTLIER REJECTION, so a run of jumps can't drag the
bar up after itself. It replaced `_portrait_disruption` (theme_fit), which softened on a wide held portrait
and let a clear jump (disrupt 0.34 below an in-theme 0.45) slip; and it beats global hippocampal `novelty`,
whose jumps overlap its continuations (a topic-jump is a break with the THREAD, not global unfamiliarity).

Drives the REAL decision: each turn `_input_breaks_flow` runs the felt gate (one `_FlowFelt` per runtime,
accreting the thread). Prints the felt surprise + its stand-out bar so the numbers are visible. Offline char
encoder — the wiring/separation, not semantics. Wave-only, fast, no LLM.

A warm-up thread comes first: the substrate must accrue its OWN thread-surprise distribution before it can
call a jolt. There is NO warmup CONSTANT — the bar bakes in the uncertainty of its own estimate (unbiased σ
+ prediction-interval √(1+1/n)), so it sits HIGH while samples are few (see the bar fall 0.86→0.62 across the
warm-up) and the substrate stays quiet of itself until a felt sense of «typical» exists. THEN sharp switches,
each followed by coherent continuations (which must NOT fire).

Run:  python scripts/flow_line_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime
from process.open_question import _input_breaks_flow

# A coherent dacha WARM-UP (builds the thread-surprise baseline; silent for the first 8 messages), then SHARP
# switches off it; each new topic gets a couple of lexically-coherent continuation lines (must NOT fire).
SCRIPT = [
    ("поехать в выходные на дачу за город", None),
    ("на даче посадить грядки с овощами", None),
    ("полить огород и грядки на даче", None),
    ("собрать на даче спелый урожай яблок", None),
    ("прополоть на даче сорняки между грядок", None),
    ("удобрить на даче землю в огороде", None),
    ("на даче починить старый деревянный забор", None),
    ("вечером на даче затопить баню и попариться", None),
    ("на даче спилить сухие ветки у старых яблонь", None),
    ("кстати я купил новый красный велосипед", True),
    ("катаюсь на велосипеде по выходным", False),
    ("мой велосипед лёгкий и быстрый", False),
    ("вчера приготовил на ужин пасту с грибами", True),
    ("в пасту добавил много чеснока и сыра", False),
    ("эту пасту я готовлю довольно часто", False),
    ("записаться к врачу на приём в поликлинику", True),
    ("в поликлинике сдать анализы крови натощак", False),
    ("врач назначил осмотр через неделю", False),
    ("кажется, скоро на улице пойдёт дождь", True),
]


def main() -> None:
    print("constructing FRESH substrate (wave-only, no LLM)…", flush=True)
    rt = Runtime(auto_load=False)

    print(f"{'turn':>4}  {'flow':>5}  {'surpr':>6} {'bar':>6}  {'exp':>5}   input")
    print("-" * 80)
    hits = miss = 0
    for i, (text, exp) in enumerate(SCRIPT, 1):
        brk = _input_breaks_flow(rt, text)             # REAL decision (felt thread-surprise jolt)
        ff = rt._flow_felt
        s = f"{ff.last_s:.3f}" if ff.last_s is not None else "   —  "
        bar = f"{ff.last_bar:.3f}" if ff.last_bar is not None else "   —  "
        mark = ""
        if exp is not None:
            ok = (brk == exp)
            mark = "OK " if ok else "XX "
            hits += ok
            miss += (not ok)
        print(f"{i:>4}  {('BREAK' if brk else '·'):>5}  {s:>6} {bar:>6}  {str(exp):>5} {mark}  {text}")

    print(f"\n  flow-line scored: {hits}/{hits + miss} correct "
          f"({'PASS' if miss == 0 and hits > 0 else '**needs work**'})")
    if miss:
        sys.exit(1)


if __name__ == "__main__":
    main()
