"""Final test: substrate synthesises a third sentence from two related ones.

Igor's idea: «третье предложение пересекается с первыми двумя». Test setup:
  - Corpus of triples where phrase 3 bridges concepts of 1 and 2.
  - Probe with phrase 1 → top-K resonance.
  - Probe with phrase 2 → top-K resonance.
  - Phrase that appears in BOTH top-Ks is substrate's «synthesised third».

If substrate's phase_memory captures semantic geometry well, the bridging
phrase consistently surfaces against both inputs. That's recall-driven
synthesis — substrate's chain doesn't generate new tokens, it walks к
nodes that resonate с both inputs simultaneously.
"""
import sys, io, json, time, urllib.request
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE = "http://localhost:5055"


def post(path, body, timeout=120):
    req = urllib.request.Request(
        f"{BASE}{path}", method="POST",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def chat(text, wave_only=True):
    return post("/api/chat", {"text": text, "wave_only": wave_only})


# Triples — phrase 3 bridges 1 and 2 semantically/lexically.
TRIPLES = [
    # (left, right, expected_bridge)
    ("Утром тепло.",
     "Утром солнечно.",
     "Утром тепло и солнечно."),

    ("Море шумит.",
     "Закат красивый.",
     "Море шумит на закате."),

    ("Кот мурчит.",
     "Солнце греет.",
     "Кот мурчит на солнце."),

    ("Дождь идёт.",
     "Крыша скрипит.",
     "Дождь стучит по крыше."),

    ("Книга лежит.",
     "Стол деревянный.",
     "Книга лежит на столе."),
]


def get_chain(probe_text):
    d = chat(probe_text)
    items = d.get("wave_resonance_items") or []
    return [(it.get("text") or "").strip().rstrip(".") for it in items]


def main():
    print(f"Synthesis test @ {BASE}\n")
    # Ingest ALL phrases (left, right, AND bridge) into memory
    all_phrases = []
    for left, right, bridge in TRIPLES:
        all_phrases.extend([left, right, bridge])
    print(f"── ingesting {len(all_phrases)} phrases ({len(TRIPLES)} triples) ──")
    text = " ".join(all_phrases)
    r = post("/api/book/feed", {"text": text, "source": "synthesis_test",
                                 "max_sentences": 50})
    print(f"  /api/book/feed ok={r.get('ok')} count={r.get('count', 0)}")
    time.sleep(0.5)

    # Seed как user_message too — chat path stores с felt_stamp
    print(f"── seeding chat memory ──")
    for s in all_phrases:
        chat(s); time.sleep(0.15)
    print(f"  done")

    # Probe each triple: send left, then right, see which phrase shows up в both
    print(f"\n── probing triples: synthesis = phrase в обоих chains ──")
    for left, right, expected in TRIPLES:
        print(f"\n  triple:")
        print(f"    L: «{left}»")
        print(f"    R: «{right}»")
        print(f"    expected bridge: «{expected}»")
        left_chain = get_chain(left)
        right_chain = get_chain(right)
        print(f"    L chain top-3: {left_chain[:3]}")
        print(f"    R chain top-3: {right_chain[:3]}")
        # Intersection — bridges
        bridges = [t for t in left_chain if t in right_chain
                   and t.lower() != left.strip().rstrip(".").lower()
                   and t.lower() != right.strip().rstrip(".").lower()]
        if bridges:
            print(f"    bridge(s) found: {bridges}")
            top_bridge = bridges[0]
            expected_norm = expected.strip().rstrip(".")
            match = top_bridge.lower() == expected_norm.lower()
            if match:
                print(f"    EXACT MATCH к expected")
            else:
                print(f"    partial — got «{top_bridge}», expected «{expected_norm}»")
        else:
            print(f"    no overlap")


if __name__ == "__main__":
    main()
