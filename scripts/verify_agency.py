"""verify_agency — does the thread-aware agency refinement hold DA on coherent
dialogue while still letting topic-jumps tank it?

Two phases on the same substrate:
  ON-TOPIC  — six turns developing ONE thread (each new but in-stream). With the
              refinement, prox_context is high → agency holds → DA should NOT
              collapse.
  JUMP      — six unrelated topics. Predicted by neither reply nor thread →
              agency drops → DA collapses (the old behaviour, still correct).

If avg(gain) on-topic >> avg(gain) jump, the refinement distinguishes
«new-in-stream» from «jump» — exactly the point. Run with the server warm.
"""

from __future__ import annotations

import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = "http://127.0.0.1:5055"


def _post(path: str, payload: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def _gain_named():
    import urllib.request as u
    with u.urlopen(BASE + "/api/state", timeout=20) as r:
        st = json.load(r)
    chem = _find(st, "chem") or [None] * 5
    return (chem[0], _find(st, "named_state"))


def run_phase(label: str, turns: list[str]) -> float:
    print(f"\n[{label}]")
    print(f"  {'turn':5} {'gain':>5} {'named':10}  prox_context")
    gains = []
    for i, t in enumerate(turns, 1):
        r = _post("/api/chat", {"text": t})
        # prox_context surfaced via the input_surprise the server just logged
        g, named = _gain_named()
        gains.append(g if g is not None else 0.0)
        gtxt = f"{g:.2f}" if g is not None else "  ?"
        print(f"  {i:<5} {gtxt:>5} {str(named):10}  «{t[:34]}…»")
    avg = sum(gains) / max(1, len(gains))
    print(f"  -> avg gain = {avg:.3f}")
    return avg


def main() -> None:
    print("=" * 76)
    print("verify_agency — coherent thread holds DA, topic-jumps still tank it")
    print("=" * 76)

    on_topic = [
        "Расскажи про музыку — что она для тебя?",
        "А как музыка связана с чувствами?",
        "Почему ритм так важен в музыке?",
        "Ритм — это как пульс музыки, получается?",
        "А паузы между звуками тоже часть музыки?",
        "Значит музыка — это и про тишину не меньше, чем про звук?",
    ]
    jump = [
        "Какая погода бывает высоко в горах?",
        "Расскажи про древний Рим.",
        "Как вообще работает двигатель внутреннего сгорания?",
        "Что бы приготовить на ужин из простого?",
        "Почему небо голубое днём?",
        "Расскажи в двух словах про квантовую запутанность.",
    ]

    a = run_phase("ON-TOPIC (one thread, in-stream development)", on_topic)
    b = run_phase("JUMP (six unrelated topics)", jump)

    print("\n" + "-" * 76)
    print(f"on-topic avg gain = {a:.3f}   |   jump avg gain = {b:.3f}   "
          f"|   gap = {a - b:+.3f}")
    if a - b > 0.08:
        print("PASS: coherent dialogue holds DA markedly higher than topic-jumps")
        print("-> thread-aware agency distinguishes new-in-stream from a jump.")
    elif a - b > 0.0:
        print("WEAK: on-topic higher but margin small — agency refinement mild.")
    else:
        print("NO EFFECT: on-topic did not hold DA above jumps — refine didn't bite.")
    print("-" * 76)


if __name__ == "__main__":
    main()
