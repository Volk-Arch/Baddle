"""ingest_book — feed a real fb2 book into the wave via /api/book/feed.

fb2 is FictionBook XML; book_ingest wants plain text. This strips the XML to the
text of <p> elements inside <body> (drops <description> metadata + <binary>
images), then posts it in batches so each /api/book/feed call stays bounded.
Warming the substrate with real long-form text makes recall / form-corpus / DMN
genuinely mature — the «week of use» effect, on demand.

Run (server up): python scripts/ingest_book.py [path.fb2] [max_sentences]
"""

from __future__ import annotations

import glob
import json
import sys
import urllib.request
import xml.etree.ElementTree as ET

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = "http://127.0.0.1:5055"
NS = "{http://www.gribuser.ru/xml/fictionbook/2.0}"


def fb2_to_paragraphs(path: str) -> list[str]:
    """Plain-text paragraphs from an fb2 — <p> text inside <body>, tags stripped."""
    root = ET.parse(path).getroot()
    paras: list[str] = []
    for body in root.iter(NS + "body"):
        for p in body.iter(NS + "p"):
            t = " ".join("".join(p.itertext()).split())
            if len(t) >= 3:
                paras.append(t)
    return paras


def _post(path: str, payload: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path:
        hits = glob.glob("book/*.fb2")
        path = hits[0] if hits else None
    max_total = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    if not path:
        print("no fb2 found in book/")
        return

    paras = fb2_to_paragraphs(path)
    chars = sum(len(p) for p in paras)
    print(f"book: {path}")
    print(f"  paragraphs={len(paras)}  chars={chars}  (cap {max_total} sentences)")
    print(f"  sample: «{(paras[0] if paras else '')[:120]}…»")

    # warm the embedder so the first real batch doesn't time out on model load
    try:
        _post("/api/book/feed", {"text": "Прогрев.", "max_sentences": 1}, timeout=600)
        print("  embedder warmed")
    except Exception as e:  # noqa: BLE001
        print(f"  warmup failed: {e}")

    BATCH = 15  # paragraphs per call — 2 encodes/sentence, keep batches small
    total = 0
    for i in range(0, len(paras), BATCH):
        if total >= max_total:
            print(f"  reached cap ({max_total}); stopping early.")
            break
        chunk = "\n\n".join(paras[i:i + BATCH])
        try:
            r = _post("/api/book/feed", {
                "text": chunk, "source": "book:fb2", "max_sentences": 400,
            })
            cnt = int(r.get("count", 0))
        except Exception as e:  # noqa: BLE001
            print(f"  batch {i // BATCH + 1} FAILED: {e}")
            break
        total += cnt
        print(f"  batch {i // BATCH + 1:>3}: +{cnt} sentences  (total {total})")

    print(f"\ndone: ~{total} sentences ingested into the wave.")
    try:
        st = json.loads(urllib.request.urlopen(BASE + "/api/state", timeout=20).read())
        def _find(o, k):
            if isinstance(o, dict):
                if k in o: return o[k]
                for v in o.values():
                    r = _find(v, k)
                    if r is not None: return r
            elif isinstance(o, list):
                for v in o:
                    r = _find(v, k)
                    if r is not None: return r
            return None
        print(f"  phase_memory now = {_find(st, 'phase_memory')}, "
              f"graph_nodes = {_find(st, 'graph_nodes')}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
