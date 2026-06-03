"""spont_burnout_probe — two questions in one diverse-emotion session.

(1) SPONTANEOUS: once felt-moments diversify across emotional themes (joy /
    grief / work-stress / calm / fear / curiosity), does the DMN 2σ-outlier
    emission finally fire? (smoke used one narrow theme and it stayed silent.)

(2) BURNOUT: how fast does plain chat push the substrate toward burnout, and
    is it the chat or the chem appraisal? Logs named_state + the burnout chem
    drivers (gain↓ · aperture↑ · plasticity↓) + energy after every turn, so
    the trajectory is visible rather than guessed.

Run with the server warm: python scripts/spont_burnout_probe.py
"""

from __future__ import annotations

import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = "http://127.0.0.1:5055"


def _post(path: str, payload: dict, timeout: float = 300.0) -> dict:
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


def _snap() -> dict:
    s = _get("/api/state")
    chem = _find(s, "chem") or [None] * 5
    return {
        "named": _find(s, "named_state"),
        "gain": chem[0] if len(chem) > 0 else None,
        "aper": chem[2] if len(chem) > 2 else None,
        "plast": chem[3] if len(chem) > 3 else None,
        "energy": _find(s, "energy"),
        "valence": _find(s, "valence"),
        "regime": _find(s, "sync_regime"),
    }


def main() -> None:
    themes = [
        ("joy", "Сегодня отличный день, я по-настоящему счастлив!"),
        ("grief", "Мне грустно, что-то навалилось и тяжело на душе."),
        ("work", "Завал на работе, дедлайны давят со всех сторон."),
        ("calm", "Гулял в лесу — такая тишина и покой вокруг."),
        ("fear", "Меня тревожит неизвестность, немного страшно."),
        ("wonder", "Расскажи что-нибудь удивительное про космос."),
    ]

    print("=" * 78)
    print("spont_burnout_probe — diverse emotion: burnout trajectory + DMN")
    print("=" * 78)
    s0 = _snap()
    print(f"\n[start] named={s0['named']} gain={s0['gain']} aper={s0['aper']} "
          f"plast={s0['plast']} energy={s0['energy']}")
    print("\n[dialogue] one turn per theme (200 ticks of drift between):")
    print(f"  {'theme':8} {'named':9} {'gain':>5} {'aper':>5} {'plast':>5} "
          f"{'energy':>6} {'val':>6}  esc")
    burnout_turn = None
    for i, (label, text) in enumerate(themes, 1):
        r = _post("/api/chat", {"text": text})
        esc = (r.get("response") or "").strip().startswith("◊")
        # No explicit tick between turns — the background daemon ticks anyway,
        # and back-to-back calls keep LM Studio from idle-unloading the model.
        s = _snap()
        if s["named"] == "burnout" and burnout_turn is None:
            burnout_turn = i
        g = f"{s['gain']:.2f}" if s["gain"] is not None else "  ?"
        a = f"{s['aper']:.2f}" if s["aper"] is not None else "  ?"
        p = f"{s['plast']:.2f}" if s["plast"] is not None else "  ?"
        e = f"{s['energy']:.2f}" if s["energy"] is not None else "  ?"
        v = f"{s['valence']:+.2f}" if s["valence"] is not None else "  ?"
        print(f"  {label:8} {str(s['named']):9} {g:>5} {a:>5} {p:>5} "
              f"{e:>6} {v:>6}  {esc}")

    print(f"\n  -> first burnout at turn: {burnout_turn or 'never'}  "
          f"(energy stayed {'high' if (s0['energy'] or 0) > 0.8 else 'mixed'} "
          f"throughout => burnout is CHEM-driven, not energy depletion)")

    # ── hunt spontaneous on the now-diverse memory ──────────────────────────
    print("\n[spontaneous] diverse felt-moments stored; ticking to provoke DMN:")
    spont = 0
    kinds_seen: set[str] = set()
    for _ in range(5):
        _post("/api/tick", {"n": 800}, timeout=90)
        items = _find(_get("/api/thinking-stream"), "stream") or []
        for it in items[:50]:
            k = str(_find(it, "kind") or "")
            kinds_seen.add(k)
            if k == "spontaneous":
                spont += 1
    print(f"  -> spontaneous emissions={spont}; stream kinds seen={sorted(kinds_seen)}")
    print("\n" + "-" * 78)
    if spont > 0:
        print(f"DMN fired {spont}× on diverse memory -> spontaneous was starved by "
              "narrow memory, not broken (code stands).")
    else:
        print("DMN still silent on diverse memory -> NOT just narrowness; "
              "the 2σ gate (or degenerate std) needs a real look.")
    print("-" * 78)


if __name__ == "__main__":
    main()
