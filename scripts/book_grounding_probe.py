"""book_grounding_probe — does the book-warmed substrate answer FROM the book,
on the FIRST query of a cold session?

After ingest_book.py warmed the wave with «Бывшие. Папина копия» (≈1138 graph
nodes + matured phase_memory), recall-confidence USED to need ~30 in-session
queries to warm a rolling buffer before grounding would fire (magic-30 cold-start,
reset every boot — so a freshly-loaded mature corpus still felt «cold»). That
buffer is gone: grounding strength now EMERGES per-query from the
adaptive_resonance_threshold outlier filter, so a loaded corpus grounds on query 1.

This probe shows it: ask about the book → the resonant book fragments surface into
the LLM prompt under the grounding header, and the reply leans on them (the
substrate's OWN read memory, not general qwen). A book question grounds; the reply
weaves in book content. (Personal-memory «помнишь, я…?» questions are a SEPARATE
concern — book content can be misread as episodic memory; tracked separately.)

Run (book server up on 5057): python scripts/book_grounding_probe.py [base_url]
"""

from __future__ import annotations

import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5057"


def _post(path, payload, timeout=300.0):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(path, timeout=25.0):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.load(r)


def _ask(q):
    r = _post("/api/chat", {"text": q})
    dbg = _get("/api/debug/last_llm_prompt")
    body = str(dbg.get("system_prompt", "")).split("/no_think", 1)[-1]
    grounded = "это всплыло у тебя на этот вопрос" in body.lower()
    surfaced = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("•")]
    return {
        "resp": (r.get("response") or "").strip(),
        "grounded": grounded,
        "surfaced": surfaced,
    }


# book-content probes — answers live in the read text, not general knowledge
BOOK_QS = [
    "Опиши, как герой спасал человека из задымлённого горящего здания.",
    "Расскажи про девочку с большими синими глазами — что с ней случилось?",
]
CONTROL_Q = "Какая столица Франции?"


def _report(tag, q, a):
    print(f"\n[{tag}] {q}")
    print(f"  grounds in recall: {a['grounded']}")
    for ln in a["surfaced"][:3]:
        print(f"    {ln[:120]}")
    print(f"  reply: «{a['resp'][:220]}»")


def main():
    print("=" * 78)
    print(f"book_grounding_probe @ {BASE}")
    print("=" * 78)
    st = _get("/api/state")

    def f(o, k):
        if isinstance(o, dict):
            if k in o:
                return o[k]
            for v in o.values():
                r = f(v, k)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = f(v, k)
                if r is not None:
                    return r
        return None
    print(f"  graph_nodes={f(st,'graph_nodes')}  phase_memory={f(st,'phase_memory')}")

    book = [_ask(q) for q in BOOK_QS]
    for q, a in zip(BOOK_QS, book):
        _report("BOOK", q, a)
    _report("CONTROL", CONTROL_Q, _ask(CONTROL_Q))

    print("\n" + "-" * 78)
    grounded_n = sum(1 for a in book if a["grounded"])
    print(f"  book questions grounding in recall (cold session): {grounded_n}/{len(book)}")
    print("-" * 78)


if __name__ == "__main__":
    main()
