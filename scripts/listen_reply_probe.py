"""Listen-reply probe — «слушает, копит реколлы, отвечает накопившимся».

Igor's turn-taking process (2026-06-11), asserted end-to-end without an LLM
(the gateway is stubbed; the LLM's role here is verbalization only):

  A. a voiced chunk opens a turn; recall-class events BUFFER while listening;
     non-recall kinds and silent periods don't.
  B. the reply is SUPPRESSED while the voice is active (no fire before the
     silence boundary) and fires exactly ONCE per turn after it — grounded
     in the accumulated texts.
  C. a too-short burst (a click) closes without a reply; an EMPTY buffer
     (nothing resonated) closes silently — the honest listener never invents.

Run from repo root:  python scripts/listen_reply_probe.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    from process import listen_reply as lr

    checks: list[bool] = []
    rt = Runtime(auto_load=False)
    if rt.text_encoder is None:
        print("(SKIP — no encoder)")
        return

    sent: list[str] = []

    def fake_chat(prompt, *a, **kw):
        sent.append(prompt)
        return "отозвалось — я помню эту волну."

    rt.llm_gateway.chat = fake_chat                      # type: ignore[assignment]
    rt._llm_active = lambda: True                        # type: ignore[assignment]
    rt._llm_busy = lambda: False                         # type: ignore[assignment]
    # Stub the encoder node-write too — the probe asserts the turn-taking
    # WIRING (nid flows into the event), not the embedder being online.
    rt.text_encoder.to_graph_node = (                    # type: ignore[assignment]
        lambda graph, text, **kw: 4242)

    print("=== A. voiced chunk opens a turn; recalls buffer while listening ===")
    lr.mark_voiced(rt)
    st = rt._listen_turn
    a1 = st["replied"] is False and st["buffer"] == []
    rt._emit_event("wave_event", {"event_kind": "recall", "text": "тёплый вечер у моря"})
    rt._emit_event("wave_event", {"event_kind": "focus", "coherence": 0.9})
    rt._emit_event("spontaneous", {"text": "залив пах солью"})
    a2 = st["buffer"] == ["тёплый вечер у моря", "залив пах солью"]
    print(f"   turn opened, buffer empty:            {_ok(a1)}")
    print(f"   recall-class kinds buffer, focus не:  {_ok(a2)}  ({len(st['buffer'])} entries)")
    checks += [a1, a2]

    print("\n=== B. suppressed while voiced; fires ONCE at the silence boundary ===")
    st["speech_start"] = time.time() - 4.0
    st["last_voiced"] = time.time() - 0.3                # ещё говорит
    lr.maybe_listen_reply(rt)
    b1 = not sent and st["replied"] is False
    st["last_voiced"] = time.time() - (lr.SILENCE_S + 0.2)   # граница тишины
    lr.maybe_listen_reply(rt)
    b2 = len(sent) == 1 and "тёплый вечер у моря" in sent[0] and "не распознаны" in sent[0]
    b3 = st["replied"] is True
    lr.maybe_listen_reply(rt)                            # second tick — no double fire
    b4 = len(sent) == 1
    ev = [e for e in rt._emitted_events if e.get("kind") == "listen_reply"]
    b5 = (len(ev) == 1 and ev[0].get("text", "").startswith("отозвалось")
          and ev[0].get("node_id") == 4242)
    print(f"   no fire while voice active:           {_ok(b1)}")
    print(f"   fires once, grounded in the buffer:   {_ok(b2)}")
    print(f"   turn closed after the reply:          {_ok(b3)}")
    print(f"   no double fire:                       {_ok(b4)}")
    print(f"   event carries text + node id:         {_ok(b5)}")
    checks += [b1, b2, b3, b4, b5]

    print("\n=== C. a click closes silently; an empty buffer never invents ===")
    sent.clear()
    lr.mark_voiced(rt)
    st = rt._listen_turn
    st["speech_start"] = time.time() - 0.4               # слишком коротко
    st["last_voiced"] = time.time() - (lr.SILENCE_S + 0.2)
    lr.maybe_listen_reply(rt)
    c1 = not sent and st["replied"] is True
    lr.mark_voiced(rt)                                   # настоящая речь, но пусто
    st["speech_start"] = time.time() - 3.0
    st["last_voiced"] = time.time() - (lr.SILENCE_S + 0.2)
    st["buffer"] = []
    lr.maybe_listen_reply(rt)
    c2 = not sent and st["replied"] is True
    print(f"   click → closes, no reply:             {_ok(c1)}")
    print(f"   nothing resonated → honest silence:   {_ok(c2)}")
    checks += [c1, c2]

    print(f"\n{'=' * 56}\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
