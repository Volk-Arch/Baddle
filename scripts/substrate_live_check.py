"""Comprehensive live-verify suite — exercises substrate's main behaviour
through /api/chat with wave_only=true, then reports.

Five scenarios:
  1. Identity recognition — sustained different «hands» (terse vs formal)
     should spawn separate profiles + recognize on switchback.
  2. Phonetic similarity — близкие/далёкие phonemic pairs should produce
     different surprise levels via the cochlear path.
  3. Memory accumulation — repeated «привет» should grow resonance_items
     each send (after the wave_walk fix).
  4. Episodic recall — emotive utterance, then later query for it.
  5. Voice synthesis — POST /api/voice/say, validate WAV bytes.
"""
import sys, io, os, json, time, urllib.request
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE = "http://localhost:5055"


def post(path: str, body: dict, timeout: float = 90) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}", method="POST",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path: str, timeout: float = 30) -> dict:
    req = urllib.request.Request(f"{BASE}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def chat(text: str, cadence: dict | None = None, wave_only: bool = True) -> dict:
    body = {"text": text, "wave_only": wave_only}
    if cadence:
        body["cadence"] = cadence
    return post("/api/chat", body)


def state() -> dict:
    return get("/api/state")


def scenario_1_identity():
    print("\n── (1) Identity recognition: terse vs formal hands ──")
    terse_cad = {"mean": 120, "std": 30, "n": 8}
    formal_cad = {"mean": 420, "std": 160, "n": 12}
    msgs_terse = ["ок норм", "да", "ок", "норм", "ага"]
    msgs_formal = [
        "Здравствуйте, не могли бы Вы уточнить детали?",
        "Прошу обратить внимание на этот вопрос.",
        "Хотел бы поинтересоваться вашим мнением, если возможно.",
        "Будьте любезны, разъясните этот момент подробнее.",
        "Позвольте уточнить — правильно ли я понимаю?",
    ]
    print("  hand A (terse):")
    for t in msgs_terse:
        chat(t, terse_cad)
        time.sleep(0.2)
    s = state(); ident = s["identity"]
    print(f"    after hand A: n_profiles={ident['n_profiles']}  active={ident['active_profile']}  "
          f"unfam={ident['unfamiliarity']:.3f}  switched={ident.get('switched')}")
    print("  hand B (formal):")
    for t in msgs_formal:
        chat(t, formal_cad)
        time.sleep(0.2)
    s = state(); ident = s["identity"]
    print(f"    after hand B: n_profiles={ident['n_profiles']}  active={ident['active_profile']}  "
          f"unfam={ident['unfamiliarity']:.3f}  switched={ident.get('switched')}")
    print("  switch back к A:")
    chat("ок норм", terse_cad)
    s = state(); ident = s["identity"]
    print(f"    after switchback: n_profiles={ident['n_profiles']}  active={ident['active_profile']}  "
          f"switched={ident.get('switched')}  familiar={ident.get('familiar')}")


def scenario_2_phonetic_similarity():
    print("\n── (2) Phonetic similarity through cochlear path ──")
    # Establish baseline expectation with «дом»
    chat("дом")
    time.sleep(0.2)
    chat("дом")
    time.sleep(0.2)
    print("  probes after «дом дом»:")
    for probe in ["дом", "дым", "электрон", "философия"]:
        chat(probe); time.sleep(0.2)
        s = state(); isi = s["input_surprise"]
        print(f"    «{probe:14s}» surprise={isi['surprise']:.3f}  prox_g={isi['prox_global']:+.3f}  arousal={isi['arousal']:.3f}")


def scenario_3_resonance_growth():
    print("\n── (3) Memory accumulation — repeated probe should grow resonance ──")
    chat("уникальная фраза для теста памяти")
    time.sleep(0.2)
    last_count = 0
    for i in range(6):
        d = chat("уникальная фраза для теста памяти")
        res = d.get("wave_resonance_items") or []
        resp = (d.get("response") or "").strip().splitlines()[0] if d.get("response") else ""
        print(f"    send #{i+1}: resonance_items={len(res)}  Δ={len(res)-last_count:+d}  resp head: «{resp[:50]}»")
        last_count = len(res)
        time.sleep(0.2)


def scenario_4_episodic_recall():
    print("\n── (4) Episodic recall с felt-stamp ──")
    # Push something emotive
    chat("я очень устал и не могу работать")
    time.sleep(0.4)
    chat("устал тяжело прямо сейчас")
    time.sleep(0.4)
    # Now query about it
    d = chat("ты помнишь когда я уставал")
    res_items = d.get("wave_resonance_items") or []
    res_lines = d.get("wave_resonance") or []
    print(f"  recall query: resonance_items={len(res_items)}  lines={len(res_lines)}")
    for it in res_items[:3]:
        text = (it.get("text") or "")[:60]
        sim = it.get("similarity")
        print(f"    - «{text}»  sim={sim}")


def scenario_5_voice():
    print("\n── (5) Voice synthesis — /api/voice/say ──")
    req = urllib.request.Request(
        f"{BASE}/api/voice/say", method="POST",
        data=json.dumps({"text": "проверка голоса"}).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        wav = r.read()
        ctype = r.headers.get("Content-Type")
    print(f"    status: OK  type: {ctype}  bytes: {len(wav)}")
    print(f"    WAV header: {wav[:12]!r}  (valid: {wav[:4] == b'RIFF' and wav[8:12] == b'WAVE'})")


def main():
    print(f"Substrate live verification @ {BASE}")
    s0 = state()
    print(f"\nBaseline state:")
    print(f"  phase_memory.total = {s0['phase_memory_stats']['total']}")
    print(f"  phase_memory.by_source = {s0['phase_memory_stats']['by_source']}")
    print(f"  graph_nodes = {s0['graph_nodes']}")
    print(f"  coherence_R = {s0['coherence_R']:.3f}")
    print(f"  identity = {s0['identity']}")

    scenario_1_identity()
    scenario_2_phonetic_similarity()
    scenario_3_resonance_growth()
    scenario_4_episodic_recall()
    scenario_5_voice()

    s1 = state()
    print(f"\nFinal state:")
    print(f"  phase_memory.total = {s1['phase_memory_stats']['total']}")
    print(f"  phase_memory.by_source = {s1['phase_memory_stats']['by_source']}")
    print(f"  graph_nodes = {s1['graph_nodes']}")
    print(f"  identity = {s1['identity']}")


if __name__ == "__main__":
    main()
