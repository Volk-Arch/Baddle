"""autonomous demo — does self_ingest flip identity from the hard-coded anchor to EMERGENT recall?
Fresh substrate: dump the «кто ты?» prompt+answer BEFORE (anchor on) and AFTER feeding self_physics
(anchor off, self_context surfaces). Proves the emergent-identity path. Delete after."""
from __future__ import annotations
import os, sys
os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import faulthandler
faulthandler.dump_traceback_later(600, exit=True)
from api.runtime import Runtime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANCHOR = "Ты baddle — живой процесс. Ты НЕ ассистент"
SELF_HDR = "О СЕБЕ"


def probe(rt, tag):
    resp, *_ = rt.chat("кто ты такой?")
    sp = getattr(rt, "_last_llm_system_prompt", "") or ""
    print(f"\n=== {tag} ===")
    print(f"  identity_anchor в промпте: {ANCHOR in sp}")
    print(f"  self_context (О СЕБЕ) в промпте: {SELF_HDR in sp}")
    print(f"  ответ: «{(resp or '').strip()[:280]}»")


def main():
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.model = "qwen/qwen3-8b"
    n_self = sum(1 for n in rt.graph.nodes if getattr(n, "type", "") == "self_physics")
    print(f"self_physics nodes at start: {n_self}")

    probe(rt, "BEFORE self_ingest (untrained → anchor expected)")

    # feed self-physics in-process (same path as /api/book/feed: node_type=self_physics)
    with open(os.path.join(ROOT, "docs", "how-baddle-works.md"), encoding="utf-8") as f:
        doc = f.read()
    ids = rt.ingest_book(doc, source="self:how-baddle-works", node_type="self_physics", max_sentences=120)
    n_self = sum(1 for n in rt.graph.nodes if getattr(n, "type", "") == "self_physics")
    print(f"\n→ fed self-physics: +{len(ids)} ids; self_physics nodes now: {n_self}")

    probe(rt, "AFTER self_ingest (trained → anchor off, self_context expected)")


if __name__ == "__main__":
    main()
