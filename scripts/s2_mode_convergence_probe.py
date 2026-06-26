"""s2_mode_convergence_probe — do the S2 thinking-modes CONVERGE?

Igor: «проверить сходимость режимов» — the S2 thinking-modes (process/modes.py: исследование=horizon,
сравнение=tournament, дебаты=dispute, брейншторм=fan, фокус=vector, …). Each runs through the SAME
convergence orchestrator (cognitive_engine.hybrid_think, «пока не сойдётся»): observe → pick weakest →
tool → execute → is_converged? The loop must stop on CONVERGENCE — a confidence plateau (avg ≥ ~0.85)
or a stall/decline — NOT by hitting the max_iter safety cap (that means it never settled). It also must
not stop on iteration 1 (no real deliberation).

This drives each mode on the LIVE LLM and checks stop_reason + iteration count + a non-empty answer.
A mode that runs to max_iter every time is the failure this catches (cf. the plateau bug that once
killed research at iter 3).

Needs the local LLM + embedder (localhost:1234). Run:
  BADDLE_TEXT_ENCODER=api python scripts/s2_mode_convergence_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import faulthandler
faulthandler.dump_traceback_later(1200, exit=True)

# (mode_id, query, args) — representative across the recipe families (0-goal / 1-goal / AND / OR / XOR).
CASES = [
    ("horizon", "влияние сна на память", {"topic": "влияние сна на память"}),
    ("vector", "запустить pet-проект за месяц", {"goal": "запустить pet-проект за месяц"}),
    ("tournament", "что выбрать для бэкенда", {
        "topic": "что выбрать для бэкенда", "options": ["python", "go", "rust"],
        "criteria": "скорость разработки и производительность"}),
    ("dispute", "удалёнка против офиса", {
        "topic": "удалёнка против офиса",
        "positions": ["удалёнка продуктивнее", "офис продуктивнее"]}),
    ("fan", "идеи подарка другу-программисту", {"goal": "идеи подарка другу-программисту"}),
]

MAX_ITER = 14   # safety cap for the probe; convergence should stop the loop well before this


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    from process.cognitive_engine import hybrid_think

    rt = Runtime(auto_load=False)
    if not rt._llm_active():
        print("**SKIP** — no live LLM at localhost:1234 (S2 modes need it)")
        return

    print(f"=== S2 thinking-mode convergence (max_iter={MAX_ITER}) ===\n")
    print(f"   {'mode':<12}{'stop_reason':<22}{'iters':<7}{'ans':<6}verdict")
    fails = []
    for mode_id, query, args in CASES:
        try:
            res = hybrid_think(rt, query=query, max_iter=MAX_ITER, mode_id=mode_id,
                               args=args, bypass_budget=True)
        except Exception as e:
            print(f"   {mode_id:<12}{'EXCEPTION':<22}{'-':<7}{'-':<6}**FAIL** {e}")
            fails.append(f"{mode_id}: raised {type(e).__name__}: {e}")
            continue
        stop = str(res.get("stop_reason", "?"))
        iters = int(res.get("iterations", 0))
        ans = bool((res.get("final_text") or "").strip())
        # converged = stopped by the substrate's own signal, not the safety cap; and it actually
        # deliberated (≥2 iters) and produced an answer.
        converged = stop in ("confidence_converged", "stall") and iters >= 2 and ans
        # max_iter is the failure: the loop never settled. (budget shouldn't fire — bypassed.)
        verdict = _ok(converged)
        print(f"   {mode_id:<12}{stop:<22}{iters:<7}{('yes' if ans else 'NO'):<6}{verdict}")
        if stop == "max_iter":
            fails.append(f"{mode_id}: ran to max_iter — never converged")
        elif not ans:
            fails.append(f"{mode_id}: empty final_text")
        elif iters < 2:
            fails.append(f"{mode_id}: stopped at iter {iters} — no real deliberation")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — some S2 modes don't converge:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — every S2 thinking-mode converges on its own signal (confidence plateau / stall),")
    print("  deliberates for ≥2 iterations, and produces an answer. The orchestrator settles per mode.")


if __name__ == "__main__":
    main()
