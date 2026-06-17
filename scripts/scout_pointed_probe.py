"""scout_pointed_probe — scout is no longer a tonic urge-drive; it fires POINTED at a surfaced
open_question (step 2, Igor 2026-06-17: «волновая формирует запрос → точечно в scout, вариант 1»).

Verifies, on real idle ticks:
  1. NOT tonic — the old autonomic scout (path B) fires 0× now (removed from the registry).
  2. POINTED — a directed scout fires ONLY when a charged open_question SURFACES and nobody's here
     to ask (idle). No open question → no scout. With a question → it fires (emits `question_scout`).
  3. PRESENCE routes it — if the user IS here, the surfaced gap is VERBALIZED (`question` event)
     instead of scouted. Same gap, different act.
  4. Where did the firing go? Counts which autonomic drive wins each idle tick — if a sibling
     LLM-drive (idea_pool/…) now storms the freed slot, step 3 must reach it too.

Run:  BADDLE_TEXT_ENCODER=char python scripts/scout_pointed_probe.py
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _build():
    import api.runtime as R
    import process.autonomic as A
    import process.scout as S
    from api.runtime import Runtime

    rt = Runtime(auto_load=False)
    from adapters.text import CharTextEncoder
    rt.text_encoder = CharTextEncoder(rt.char_encoder)

    st = {"chat": 0}
    def _mock_chat(*a, **k):
        st["chat"] += 1
        return f"мысль про запись разговора номер {st['chat']}"
    rt.llm_gateway.chat = _mock_chat
    rt._llm_active = lambda: True
    rt._llm_busy = lambda: False

    counts = {"B": 0}                     # the OLD tonic autonomic scout path
    _orig_b = S.maybe_scout if hasattr(S, "maybe_scout") else None
    if _orig_b is not None:               # maybe_scout was deleted in step 2 — guard for it
        def _wrap_b(rt_):
            counts["B"] += 1
            return _orig_b(rt_)
        S.maybe_scout = _wrap_b
    A._DRIVES = None
    return rt, counts, st


def _run(label: str, n_open: int, present: bool, n_ticks: int = 200):
    from process.autonomic import Drive
    import process.autonomic as A
    from process.open_question import note_gap

    rt, counts, st = _build()

    # Count which autonomic drive actually fires (wrap each registry fire fn — Drive is frozen,
    # so rebuild the list with wrapped fns).
    A._drives()
    fired: dict[str, int] = {}
    wrapped = []
    for d in A._DRIVES:
        def mk(orig, name):
            def f(rt_):
                fired[name] = fired.get(name, 0) + 1
                return orig(rt_)
            return f
        wrapped.append(Drive(d.name, d.urge, mk(d.fire, d.name),
                             d.pause_when_present, d.needs_llm))
    A._DRIVES = wrapped

    # Count emitted events (question_scout = pointed scout; question = verbalized aloud).
    ev: dict[str, int] = {}
    _orig_emit = rt._emit_event
    def _emit(kind, payload):
        ev[kind] = ev.get(kind, 0) + 1
        return _orig_emit(kind, payload)
    rt._emit_event = _emit

    # Count POINTED-scout INVOCATIONS (fired on a surfaced gap while idle), separate from
    # node-creation success — char encoder + a repetitive mock often finds no novelty, so scout()
    # returns None and emits nothing, but the directed probe still fired.
    import process.open_question as _OQ
    sc = {"n": 0}
    _orig_sog = _OQ._scout_on_gap
    def _wrap_sog(rt_, node, lang="ru"):
        sc["n"] += 1
        return _orig_sog(rt_, node, lang)
    _OQ._scout_on_gap = _wrap_sog

    for t in ["я работаю врачом", "люблю горы", "вчера шёл дождь"]:
        rt.graph.add_node(t, node_type="user_message", topic="chat")
    for i in range(n_open):
        note_gap(rt, "зачем ты записываешь наш разговор", valence=-0.2,
                 state_phases=rt._state_phase_signature())   # felt stamp → can SURFACE by resonance
    rt._last_user_activity_ts = time.time() if present else 0.0

    for _ in range(n_ticks):
        rt.tick(1)

    print(f"\n=== {label} ===")
    print(f"   tonic scout (old path B):  {counts['B']}")
    print(f"   pointed scout calls: {sc['n']}   (of those created a node → question_scout: "
          f"{ev.get('question_scout', 0)})   verbalized (question): {ev.get('question', 0)}")
    print(f"   autonomic drives fired: {fired or '∅'}")
    return counts["B"], sc["n"], ev.get("question", 0), fired


def main() -> None:
    b0, qs0, qv0, f0 = _run("idle · NO open question", n_open=0, present=False)
    b1, qs1, qv1, f1 = _run("idle · 1 open question (nobody to ask)", n_open=1, present=False)
    b2, qs2, qv2, f2 = _run("present · 1 open question (someone to ask)", n_open=1, present=True)

    print("\n=== verdict ===")
    c1 = (b0 == b1 == b2 == 0)
    print(f"   1. scout is NOT tonic — old path B fires 0× everywhere: B={b0}/{b1}/{b2}   {_ok(c1)}")
    c2 = (qs0 == 0 and qs1 > 0)
    print(f"   2. pointed scout fires IFF a question surfaced (idle): no-Q={qs0}  with-Q={qs1}   {_ok(c2)}")
    c3 = (qv2 > 0 and qs2 == 0)
    print(f"   3. presence routes it to VERBALIZE not scout: question={qv2}  question_scout={qs2}   {_ok(c3)}")
    sib = {k: v for k, v in (f1 or {}).items() if v > 50}
    print(f"   4. did firing storm a sibling drive in idle? {sib or 'no — idle is quiet'}   "
          f"{'⚠ step 3 must reach it' if sib else 'OK'}")
    n = sum([c1, c2, c3])
    print(f"\n  {n}/3 — " + ("scout is pointed, not tonic" if n == 3 else "needs work"))


if __name__ == "__main__":
    main()
