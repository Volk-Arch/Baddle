"""e2e_smoke — показательный end-to-end прогон живого субстрата.

Drives the running preview server (:5055) through a realistic session and
checks for the failure modes that would embarrass a demo: silence on a real
message, confabulated «memory» on noise, a crash/500, a frozen substrate, or
recall that never warms. NOT a unit test — a sanity sweep you read.

Steps: baseline → themed dialogue (memory grows, state drifts) → recall test
(does an earlier theme resonate?) → noise test (key-mash must NOT confabulate
or escalate to research) → autonomous ticks (does spontaneous emission fire?).

Run with the server already up: python scripts/e2e_smoke.py
"""

from __future__ import annotations

import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = "http://127.0.0.1:5055"


def _post(path: str, payload: dict, timeout: float = 200.0) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(path: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.load(r)


def _find(obj, key: str):
    """First value for `key` anywhere in a nested dict/list."""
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


def _state() -> dict:
    s = _get("/api/state")
    return {
        "pm": _find(s, "phase_memory"),
        "named": _find(s, "named_state"),
        "regime": _find(s, "sync_regime"),
        "balance": _find(s, "balance"),
        "energy": _find(s, "energy"),
    }


def _say(text: str) -> dict:
    r = _post("/api/chat", {"text": text})
    resp = (r.get("response") or "").strip()
    return {
        "resp": resp,
        "reson": r.get("wave_resonance") or [],
        "escalated": resp.startswith("◊"),
        "rid": r.get("response_id"),
    }


def main() -> None:
    fails: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
        if not ok:
            fails.append(name)

    print("=" * 72)
    print("e2e_smoke — live substrate end-to-end")
    print("=" * 72)

    st0 = _state()
    print(f"\n[baseline] named={st0['named']} regime={st0['regime']} "
          f"pm={st0['pm']} balance={st0['balance']} energy={st0['energy']}")
    check("server alive + state readable", st0["pm"] is not None)

    # ── themed dialogue ────────────────────────────────────────────────────
    theme = [
        "Расскажи, что ты думаешь про сны.",
        "А память во сне работает иначе, чем наяву?",
        "Иногда я помню сон только первые минуты после пробуждения.",
        "Почему яркие переживания запоминаются лучше?",
    ]
    print("\n[dialogue] themed turns (dreams / memory):")
    pm_prev = st0["pm"] or 0
    grew_any = False
    for t in theme:
        try:
            o = _say(t)
        except Exception as e:  # noqa: BLE001
            check(f"turn: {t[:30]}", False, f"exception {e}")
            continue
        st = _state()
        pm = st["pm"] or 0
        grew = pm > pm_prev
        grew_any = grew_any or grew
        nonempty = len(o["resp"]) > 0 and "тишина" not in o["resp"].lower()
        print(f"  · «{t[:34]}…» -> {len(o['resp'])} chars, pm {pm_prev}->{pm}, "
              f"named={st['named']}, reson={len(o['reson'])}, esc={o['escalated']}")
        print(f"      «{o['resp'][:110]}…»")
        check(f"reply non-empty: {t[:24]}", nonempty,
              "" if nonempty else f"got «{o['resp'][:40]}»")
        pm_prev = pm
    check("memory grew across dialogue", grew_any, f"pm now {pm_prev}")

    # ── recall warming ─────────────────────────────────────────────────────
    print("\n[recall] reference an earlier theme — does it resonate?")
    o = _say("Ты говорил про сны — что тебе из этого ближе?")
    st = _state()
    print(f"  · reson={len(o['reson'])} items; named={st['named']}")
    if o["reson"]:
        print(f"      surfaced: «{str(o['reson'][0])[:90]}…»")
    check("recall surfaces past dialogue", len(o["reson"]) > 0,
          f"{len(o['reson'])} resonance items")

    # ── noise discrimination ───────────────────────────────────────────────
    print("\n[noise] key-mash — must reply sanely, NOT confabulate / escalate:")
    o = _say("фыва пролд жэхъ ячсмитьукен гшщз")
    confab = any(w in o["resp"].lower() for w in ("помню", "вспоминаю", "напомина"))
    print(f"      «{o['resp'][:110]}…» esc={o['escalated']}")
    check("noise: no research escalation", not o["escalated"])
    check("noise: no confabulated memory", not confab,
          "claimed to 'remember' noise" if confab else "")
    check("noise: still answered", len(o["resp"]) > 0)

    # ── repeat guard ───────────────────────────────────────────────────────
    print("\n[repeat] two close questions must NOT draw the identical reply:")
    a = _say("Что важнее в дружбе — доверие или честность?")
    b = _say("А что главное в близких отношениях?")
    ra, rb = a["resp"][:120], b["resp"][:120]
    identical = (ra == rb and len(ra) > 20)
    print(f"      A: «{ra[:78]}…»")
    print(f"      B: «{rb[:78]}…»")
    check("close questions -> distinct replies", not identical,
          "identical answer to both" if identical else "")

    # ── autonomous life ────────────────────────────────────────────────────
    print("\n[autonomous] vary felt-state + tick, hunt spontaneous emission:")
    spont = 0
    allkinds: list[str] = []
    for seed in ("Вспомнил детство.", "Думаю о будущем.", "Сейчас тихо, спокойно."):
        try:
            _say(seed)                          # nudge felt-state to a fresh moment
            _post("/api/tick", {"n": 600}, timeout=90)
            stream = _get("/api/thinking-stream")
            items = _find(stream, "stream") or []
            kinds = [str(_find(it, "kind") or "") for it in items[:40]]
            allkinds += kinds
            spont += sum(k == "spontaneous" for k in kinds)
        except Exception as e:  # noqa: BLE001
            check("autonomous round", False, f"exception {e}")
            break
    st = _state()
    uniq = sorted(set(allkinds))
    print(f"      after 3×(nudge+600 ticks): spontaneous={spont}, "
          f"stream kinds seen={uniq}, named={st['named']} energy={st['energy']}")
    check("substrate alive after autonomous", st["pm"] is not None)
    check("spontaneous emission fired", spont > 0,
          "DMN silent — check z-threshold on fresh memory" if spont == 0 else f"{spont} fired")

    # ── verdict ────────────────────────────────────────────────────────────
    print("\n" + "-" * 72)
    if fails:
        print(f"VERDICT: {len(fails)} issue(s) — {', '.join(fails)}")
    else:
        print("VERDICT: clean end-to-end — no silence, no confabulation, "
              "recall warms, autonomous life ticks.")
    print("-" * 72)


if __name__ == "__main__":
    main()
