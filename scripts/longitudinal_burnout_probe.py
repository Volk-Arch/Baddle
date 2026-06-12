"""longitudinal_burnout_probe — long COHERENT session, watch WHAT drifts.

Igor's observation: the substrate holds focus/state at first, then starts to
burn out over a session. The agency refine holds the START (coherent input →
agency holds). This probe isolates the SLOW drag: over a 12-turn on-topic thread
(prox_context stays high, so agency shouldn't be the cause), which axis sags?

Logs per turn: gain(DA) · aperture · plasticity · energy · felt-agency ·
felt-burnout · negative_rpe_streak · named_state — so the burnout CURVE and its
driver are visible, not guessed.

Run with the server warm: python scripts/longitudinal_burnout_probe.py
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


def _get(path: str, timeout: float = 25.0) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.load(r)


def _find(obj, key, _seen=None):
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


def _felt(st):
    """Live felt affect = the top-level `aux` vector [valence, agency, burnout]."""
    aux = _find(st, "aux") or []
    ag = aux[1] if isinstance(aux, list) and len(aux) > 1 else None
    bo = aux[2] if isinstance(aux, list) and len(aux) > 2 else None
    return ag, bo


def snap():
    st = _get("/api/state")
    chem = _find(st, "chem") or [None] * 5
    ag, bo = _felt(st)
    return {
        "gain": chem[0], "aper": chem[2], "plast": chem[3],
        "energy": _find(st, "energy"),
        "agency": ag, "burnout": bo,
        "streak": _find(st, "negative_rpe_streak"),
        "named": _find(st, "named_state"),
        "_raw_felt_dumped": st,
    }


def main():
    thread = [
        "Что такое память, по-твоему?",
        "А память меняет нас со временем?",
        "Получается, мы — это во многом наши воспоминания?",
        "Но воспоминания искажаются. Значит, и мы меняемся?",
        "Выходит, каждый раз вспоминая, мы немного переписываем себя?",
        "А если так — есть ли вообще постоянное «я»?",
        "Может, «я» — это не точка, а процесс?",
        "Тогда сон — это пауза в этом процессе?",
        "Что происходит с «я», когда мы спим?",
        "Утром мы те же или уже чуть другие?",
        "Получается, каждое утро — маленькое перерождение?",
        "И в этом есть что-то успокаивающее, правда?",
    ]

    print("=" * 84)
    print("longitudinal_burnout_probe — coherent 12-turn thread; what sags over time?")
    print("=" * 84)
    s0 = snap()
    # one-time felt-shape debug so we know if agency/burnout resolved
    if s0["agency"] is None:
        keys = list((_find(s0["_raw_felt_dumped"], "felt_sense") or {}).keys())
        print(f"  (felt-sense keys seen: {keys or 'none — agency/burnout unresolved'})")
    print(f"\n  {'#':>2} {'gain':>5} {'aper':>5} {'plast':>5} {'enrgy':>5} "
          f"{'agcy':>6} {'burn':>5} {'strk':>4} {'named':10}")

    def row(i, s):
        def f(x, p=2):
            return f"{x:.{p}f}" if isinstance(x, (int, float)) else "  ?"
        print(f"  {i:>2} {f(s['gain']):>5} {f(s['aper']):>5} {f(s['plast']):>5} "
              f"{f(s['energy']):>5} {f(s['agency']):>6} {f(s['burnout']):>5} "
              f"{str(s['streak']):>4} {str(s['named']):10}")

    row(0, s0)
    traj = [s0]
    for i, t in enumerate(thread, 1):
        try:
            _post("/api/chat", {"text": t})
        except Exception as e:  # noqa: BLE001
            print(f"  turn {i} FAILED: {e}")
            break
        s = snap()
        traj.append(s)
        row(i, s)

    # which axis drifted most start->end?
    def drift(key):
        a = traj[0].get(key)
        b = traj[-1].get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return b - a
        return None

    print("\n  drift start->end:")
    for k in ("gain", "aper", "plast", "energy", "agency", "burnout"):
        d = drift(k)
        print(f"    {k:8} {('%+.3f' % d) if d is not None else 'n/a'}")
    print("\n  READ: if gain sags while energy/circadian barely move, and agency/")
    print("  burnout drift down -> it's felt-sense inertia dragging DA. If energy")
    print("  is the mover -> depletion. If nothing felt drifts -> circadian/baseline.")


if __name__ == "__main__":
    main()
