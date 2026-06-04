"""warmup_to_llm_probe — does warming the WAVE change the LLM's grounding?

The substrate's «voice» is supposed to shift from general-knowledge to its OWN
memory as the wave fills. This probes that end-to-end:

  COLD  — ask Q. With an empty wave, the system prompt says «no resonance, answer
          from general knowledge», wave_lines = 0.
  WARM  — feed several on-topic turns (wave_only: fast, no LLM, still moves chem
          + ingests). The wave now holds the topic.
  WARM  — ask Q again. Now the prompt grounds («это всплыло у тебя — обопрись»),
          wave_lines > 0, and the reply leans on what was said.

Tail: the noise gate — after warmup the substrate has a form-distribution, so
gibberish reads as alien → flagged noise, NOT ingested (phase_memory doesn't grow).

Run: python scripts/warmup_to_llm_probe.py
"""

from __future__ import annotations

import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = "http://127.0.0.1:5055"


def _post(path, payload, timeout=300.0):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(path, timeout=25.0):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.load(r)


def _find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def _pm():
    return _find(_get("/api/state"), "phase_memory")


def _ask(q):
    r = _post("/api/chat", {"text": q})
    dbg = _get("/api/debug/last_llm_prompt")
    sysp = str(dbg.get("system_prompt", ""))
    grounds = "всплыло" in sysp
    no_reson = "нет резонанса" in sysp
    return {
        "resp": (r.get("response") or "").strip(),
        "wave_lines": dbg.get("wave_lines_count"),
        "grounds": grounds, "no_reson": no_reson,
        "prompt_tag": ("GROUNDS" if grounds else "NO-RESON" if no_reson else "?"),
    }


def main():
    Q = "Что для тебя значит доверие между людьми?"
    base_warm = [
        "Доверие — это когда можно не проверять каждое слово.",
        "Оно строится медленно, а рушится в один миг.",
        "Без доверия близость невозможна, остаётся только вежливость.",
        "Доверять — значит позволить себе быть уязвимым.",
        "Предательство ранит именно потому, что мы доверяли.",
        "Маленькие обещания, сдержанные вовремя, и есть доверие.",
        "Доверие к себе важно не меньше, чем к другим.",
        "Когда доверяешь, отпускаешь контроль — и становится легче.",
    ]
    warm = base_warm * 5   # 40 turns → a mature form-corpus + a warm wave
    noise = "фыва олдж эхъя чсмить укенг шщзхй ролдо"  # same-alphabet key-mash

    print("=" * 76)
    print("warmup_to_llm_probe — wave warmup -> LLM grounding (+ noise gate)")
    print("=" * 76)

    # True cold start: wipe phase_memory (the form-corpus rebuilds from warmup).
    try:
        c = _post("/api/memory/clear", {}, timeout=20)
        print(f"  wiped phase_memory ({c.get('cleared')} snaps)")
    except Exception as e:  # noqa: BLE001
        print(f"  wipe failed: {e}")

    print(f"\n[COLD]  pm={_pm()}")
    cold = _ask(Q)
    print(f"  prompt={cold['prompt_tag']}  wave_lines={cold['wave_lines']}")
    print(f"  reply: «{cold['resp'][:120]}…»")

    print(f"\n[WARM-UP] feeding {len(warm)} on-topic turns (wave_only, no LLM)…")
    for t in warm:
        _post("/api/chat", {"text": t, "wave_only": True}, timeout=30)
    print(f"  pm now = {_pm()}")

    print("\n[WARM]  same question Q again:")
    hot = _ask(Q)
    print(f"  prompt={hot['prompt_tag']}  wave_lines={hot['wave_lines']}")
    print(f"  reply: «{hot['resp'][:120]}…»")

    print("\n[NOISE] gibberish after warmup — should be flagged, NOT ingested:")
    pm_before = _pm()
    nz = _post("/api/chat", {"text": noise})
    pm_after = _pm()
    print(f"  reply: «{(nz.get('response') or '')[:90]}…»")
    print(f"  pm {pm_before} -> {pm_after}  (Δ={pm_after - pm_before})")

    print("\n" + "-" * 76)
    warmed = (cold["wave_lines"] or 0) == 0 and (hot["wave_lines"] or 0) > 0
    grounded = cold["no_reson"] and hot["grounds"]
    noise_ok = (pm_after - pm_before) <= 1   # a normal turn would add several sentences
    print(f"  wave warmed (lines 0 -> N):        {'PASS' if warmed else 'no'}")
    print(f"  prompt shifted (no-reson->grounds):{'PASS' if grounded else 'no'}")
    print(f"  noise not ingested (pm ~flat):     {'PASS' if noise_ok else 'NO — still ingested'}")
    print("-" * 76)


if __name__ == "__main__":
    main()
