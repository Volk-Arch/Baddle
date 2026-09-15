"""longitudinal_burnout_probe — long COHERENT session, watch WHAT drifts.

Igor's observation: the substrate holds focus/state at first, then starts to
burn out over a session. This probe isolates the SLOW drag: over a 12-turn
on-topic thread, which axis sags?

Logs per turn: gain(DA) · aperture(NE) · plasticity(ACh) · energy · felt-agency ·
felt-burnout — read from the living runtime (the field lives on the wall clock
between turns, as in the server), so the burnout CURVE and its driver are
visible, not guessed.

Run (LM Studio): PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/longitudinal_burnout_probe.py
     LB_WARM=<bundle> — start from a saved bundle instead of a newborn
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def snap(rt) -> dict:
    """Живое состояние: химия (DA · NE · ACh), энергия, ощущаемое (агентность · выгорание — `aux`)."""
    chem, aux = rt.loop.state.chem, rt.loop.state.aux
    return {"gain": float(chem[0]), "aper": float(chem[2]), "plast": float(chem[3]),
            "energy": float(rt.substrate.energy), "agency": float(aux[1]), "burnout": float(aux[2])}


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

    from api.runtime import Runtime
    warm = os.environ.get("LB_WARM", "")
    rt = Runtime(data_path=warm, auto_load=True) if warm else Runtime(auto_load=False)
    if not rt._llm_active():
        print("⚠ язык не поднят (LM Studio) — разговора нет, дрейф мерить не на чем")
        return 1
    rt.start_wall_clock()                        # поле живёт между ходами, как на сервере

    print("=" * 84)
    print("longitudinal_burnout_probe — coherent 12-turn thread; what sags over time?")
    print("=" * 84)
    s0 = snap(rt)
    print(f"\n  {'#':>2} {'gain':>5} {'aper':>5} {'plast':>5} {'enrgy':>5} "
          f"{'agcy':>6} {'burn':>5}")

    def row(i, s):
        print(f"  {i:>2} {s['gain']:>5.2f} {s['aper']:>5.2f} {s['plast']:>5.2f} "
              f"{s['energy']:>5.2f} {s['agency']:>6.2f} {s['burnout']:>5.2f}")

    row(0, s0)
    traj = [s0]
    try:
        for i, t in enumerate(thread, 1):
            try:
                rt.chat(t)
            except Exception as e:  # noqa: BLE001
                print(f"  turn {i} FAILED: {e}")
                break
            s = snap(rt)
            traj.append(s)
            row(i, s)
    finally:
        rt.stop_wall_clock()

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
    return 0


if __name__ == "__main__":
    sys.exit(main())
