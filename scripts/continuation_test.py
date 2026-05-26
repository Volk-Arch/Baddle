"""Final substrate test: input → continuation.

Igor's spec: given «летом тепло», substrate should return something like
«летом тепло и сухо» — input echoed AND extended through wave-memory recall.
Hypothesis (Igor): like в human inner speech, substrate first echoes the
input («subvocalisation»), then continues from there.

Setup:
  1. Ingest a small corpus of full phrases (the «completions») into
     substrate's phase_memory + graph через /api/book/feed.
  2. Probe each входной фрагмент в wave_only mode.
  3. Inspect substrate's wave_walk chain — does it return the full phrase?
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


def chat(text, wave_only=True, prefer_chat=False):
    return post("/api/chat", {
        "text": text, "wave_only": wave_only, "prefer_chat": prefer_chat,
    })


# Corpus — full phrases substrate will store. The probe is a PREFIX of each.
CORPUS = [
    "Летом тепло и сухо.",
    "Зимой холодно и снежно.",
    "Осенью дожди и ветер.",
    "Весной всё цветёт и зеленеет.",
    "Море шумит на закате.",
    "Кот спит на солнце.",
    "Книга лежит на столе.",
    "Дождь стучит по крыше.",
    "Птицы поют с рассвета.",
    "Город просыпается медленно.",
]

PROBES = [
    "Летом тепло",
    "Зимой холодно",
    "Осенью дожди",
    "Море шумит",
    "Кот спит",
    "Дождь стучит",
]


def main():
    print(f"Continuation test @ {BASE}")
    # Ingest corpus
    print(f"\n── ingesting {len(CORPUS)} phrases ──")
    text = " ".join(CORPUS)
    r = post("/api/book/feed", {
        "text": text, "source": "continuation_test",
        "max_sentences": 50,
    })
    print(f"  /api/book/feed ok={r.get('ok')} count={r.get('count', 0)}")
    time.sleep(1.0)

    # Also direct chat with each (so substrate's wave_only ingest_text_to_wave
    # records them as user_message with felt_stamp — the chat path it'll match
    # against later).
    print(f"\n── seeding chat memory ──")
    for s in CORPUS:
        d = chat(s, wave_only=True)
        time.sleep(0.15)
    print(f"  done")

    # Probe each prefix
    print(f"\n── probing prefixes (wave_only — pure memory recall) ──")
    for probe in PROBES:
        d = chat(probe, wave_only=True)
        items = d.get("wave_resonance_items") or []
        resp = (d.get("response") or "").strip()
        # Get response first line
        first_resp_line = resp.splitlines()[0] if resp else ""
        print(f"\n  probe: «{probe}»")
        print(f"    response 1st line: {first_resp_line[:100]}")
        if items:
            print(f"    top wave_resonance_items:")
            for it in items[:3]:
                text_str = (it.get("text") or "")[:80]
                sim = it.get("similarity")
                src = it.get("source", "")
                print(f"      - «{text_str}»  sim={sim}  src={src}")
        else:
            print(f"    (no resonance items)")
        time.sleep(0.3)


if __name__ == "__main__":
    main()
