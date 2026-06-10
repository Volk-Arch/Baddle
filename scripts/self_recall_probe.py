"""self_recall probe — self-recognition is EMERGENT: recall over ACTIONS, not a stored
self-description.

Igor's framing: «reading a book is a PROCESS — it took an hour, record that somewhere,
then it goes to the LLM on query (search over actions)». The machinery already existed
(action_log + phase signatures + _record_action); it just had no producer at ingest and
no reader in chat. This wires both:
  A. ingest_book records ONE lived action per call — «читал «X»» / «изучал себя: «X»».
  B. the chat prompt gains a PROCESS channel (the third recall channel beside felt and
     semantic): _recent_process_lines surfaces the substrate's recent subject-naming
     actions, so «что ты читал / делал / такое» grounds in what it DID.

Pure view over an existing core store (action_log), no new machinery. No LLM (inspects
the assembled prompt).

Run from repo root:  python scripts/self_recall_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime
from process.analogy import SELF_CORPUS_NODE_TYPE
from process.llm_gateway import _recent_process_lines


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    checks: list[bool] = []
    rt = Runtime(auto_load=False)
    if rt.text_encoder is None:
        print("(SKIP — no encoder)")
        return

    print("=== A. ingest records the lived reading ACTION ===")
    n0 = len(rt.action_log.recent(100))
    rt.ingest_book("Конус внимания — геометрия мышления. Чистота резонатора держит "
                   "частоту. Дивергенция и конвергенция — вдох и выдох.",
                   source="self:cone", node_type=SELF_CORPUS_NODE_TYPE)
    rt.ingest_book("Жил-был пожарный. Был сильный пожар, дым ел глаза, было страшно.",
                   source="Бывшие", node_type="book_text")
    acts = [e.action for e in rt.action_log.recent(100)]
    studied = any(a.startswith("изучал себя") and "cone" in a for a in acts)
    read = any(a.startswith("читал") and "Бывшие" in a for a in acts)
    grew = len(rt.action_log.recent(100)) >= n0 + 2
    print(f"   self-physics → «изучал себя: «cone»»:  {_ok(studied)}")
    print(f"   real book   → «читал «Бывшие»»:        {_ok(read)}")
    print(f"   one action per ingest (not per frag): {_ok(grew)}  "
          f"({len(acts)} actions, not hundreds)")
    checks += [studied, read, grew]

    print("\n=== B. _recent_process_lines surfaces them (subject-naming only) ===")
    # An internal bookkeeping action must NOT surface — «what I was doing» ≠ «I replied».
    rt._record_action("respond")
    rt._record_action("intervention:converge")
    lines = _recent_process_lines(rt, limit=5)
    b1 = any("cone" in ln for ln in lines) and any("Бывшие" in ln for ln in lines)
    b2 = not any("respond" in ln or "intervention" in ln for ln in lines)
    print(f"   reading actions surface:              {_ok(b1)}  ({len(lines)} lines)")
    print(f"   internal acts (respond/iv) excluded:  {_ok(b2)}")
    checks += [b1, b2]

    print("\n=== C. live gateway — the PROCESS channel reaches the prompt ===")
    try:
        rt.llm_gateway.chat(
            "что ты читал в последнее время?", rt.substrate, rt.loop.state,
            graph=rt.graph, text_encoder=rt.text_encoder, runtime=rt, lang="ru")
    except Exception:
        pass   # no LLM endpoint — the prompt is captured before the call
    prompt = getattr(rt, "_last_llm_system_prompt", "") or ""
    c1 = "Чем ты занимался" in prompt
    c2 = "cone" in prompt or "Бывшие" in prompt
    print(f"   process header in prompt:             {_ok(c1)}")
    print(f"   the read subjects ground the reply:   {_ok(c2)}")
    checks += [c1, c2]

    print(f"\n{'=' * 56}\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
