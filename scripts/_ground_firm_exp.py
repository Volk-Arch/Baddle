"""throwaway A/B — does the faithfulness lever (_ground_firm) reduce IN-domain drift on qwen? Delete after."""
from __future__ import annotations
import os, sys, re
os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import faulthandler
faulthandler.dump_traceback_later(900, exit=True)
from api.runtime import Runtime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_QS = [
    "почему на Светлой отмели случается большой отлив?",
    "зачем народу меори нужна жемчужная соль?",
    "кто такие сольники и что они делают?",
    "что такое сонная вода и чем она опасна для меори?",
]


def stems(t):
    return {w[:5] for w in re.findall(r"[а-яёa-z]+", (t or "").lower()) if len(w) >= 5}


def main():
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.model = "qwen/qwen3-8b"   # drift is visible on substantive answers
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        doc = f.read()
    rt.ingest_book(doc, source="etalon:meori", max_sentences=200)
    doc_words = stems(doc)

    res = {}
    for firm in (False, True):
        rt._ground_firm = firm
        faith = []
        print(f"\n{'='*70}\n  _ground_firm = {firm}\n{'='*70}")
        for q in IN_QS:
            best = None
            for _ in range(2):
                resp, *_ = rt.chat(q)
                aw = stems(resp)
                f = len(aw & doc_words) / max(1, len(aw))
                faith.append(f)
                if best is None:
                    best = (resp or "").strip()
            print(f"\n  Q: {q}")
            print(f"  «{best[:240]}»")
        res[firm] = sum(faith) / len(faith)

    print(f"\n{'='*70}")
    print(f"  mean faithfulness — OFF {res[False]:.3f}  vs  FIRM {res[True]:.3f}  (Δ {res[True]-res[False]:+.3f})")


if __name__ == "__main__":
    main()
