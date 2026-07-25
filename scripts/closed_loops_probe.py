"""Are the loops CLOSED — does a consequence come back as a cause? (Igor 2026-07-14, п.4)

The audit found three seams where the substrate acted and never felt the result:

  1. HAND   — the best predictor in the project (the held wave IS the expectation of what should be
              on the paper) wrote, the eye read its own ink back… and the read-back went into a UI
              string. No comparison to the intent, no outcome, no learning. Writing is a forward
              model — «to write X is to predict I will SEE X» — so the mismatch is an honest
              sensorimotor prediction error, not |outcome|.
  2. DIALOG — the thread's expectation was built from the USER's turns only, so when the substrate
              changed the subject itself and the user followed, its own answer came back as a
              «surprise» against a conversation it had already left.
  3. CHEM   — the fragility predictor (critical slowing down, per axis) and the mood-recovery urge
              both existed; nothing connected them, so self-soothing waited for the 5HT dip to land.
              And the energy reserve was pure post-hoc accounting: spend → sag → defer once empty.

Plus the motor prediction error, which used to be |outcome| — a crash was called «ошибка
предсказания» merely for being bad, with no predicted term anywhere in the formula.

Run:  .venv/Scripts/python.exe -u scripts/closed_loops_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


# ── 1. the hand hears its own ink ───────────────────────────────────────────────────
def probe_hand() -> None:
    print("\n=== 1. HAND — the eye reads my ink, and it comes BACK into me ===")
    from process.hand import _close_write_loop

    class _Loop:
        _pending_felt_agency = None

    class _RT:
        def __init__(self):
            self.loop = _Loop()
            self.pe = []
            self.acts = []

        def _emit_prediction_error(self, source, mag, trigger, verdict=None):
            self.pe.append((source, float(mag), trigger))

        def _record_action(self, action, subject="", **kw):
            class _E:
                outcome_rpe = None
            e = _E()
            self.acts.append((action, subject, e))
            return e

    # wrote what it meant — the eye reads it back correctly
    rt = _RT()
    m_good = _close_write_loop(rt, "привет", "привет")
    good_pe = rt.pe[0][1] if rt.pe else None
    good_rpe = rt.acts[0][2].outcome_rpe if rt.acts else None
    check("a faithful hand → tiny prediction error", good_pe is not None and good_pe < 0.05,
          f"err={good_pe}")
    check("…logged as an ACT with a good outcome", good_rpe is not None and good_rpe > 0.4,
          f"outcome_rpe={good_rpe}")
    check("…and felt as AGENCY («я причина»)", rt.loop._pending_felt_agency is not None
          and rt.loop._pending_felt_agency > 0.4)

    # a scrawl — the eye reads back something else
    rt2 = _RT()
    m_bad = _close_write_loop(rt2, "привет", "нрвет")
    bad_pe = rt2.pe[0][1] if rt2.pe else None
    bad_rpe = rt2.acts[0][2].outcome_rpe if rt2.acts else None
    check("a scrawl → a REAL prediction error (intended ≠ seen)",
          bad_pe is not None and bad_pe > good_pe, f"err={bad_pe:.2f} > {good_pe:.2f}")
    check("…and a worse outcome than the faithful hand", bad_rpe < good_rpe,
          f"{bad_rpe:.2f} < {good_rpe:.2f}")
    check("the error is graded, not binary", 0.0 < m_bad < m_good <= 1.0,
          f"match: scrawl {m_bad:.2f} < faithful {m_good:.2f}")


# ── 2. the substrate hears itself speak ─────────────────────────────────────────────
def probe_dialog() -> None:
    print("\n=== 2. DIALOG — my own turn moves what I expect to hear next ===")
    from api.runtime import Runtime

    rt = Runtime()
    rt._absorb_input_surprise("поговорим о кошках и котятах")
    before = rt._context_expectation.copy()
    weather_before = rt._input_expectation.copy()

    rt._absorb_own_utterance("на самом деле меня занимает устройство двигателя внутреннего сгорания")
    after = rt._context_expectation

    moved = float(np.abs(np.cos(after - before) - 1.0).mean())
    check("my own words MOVED the thread's expectation", moved > 1e-6, f"Δ={moved:.4f}")
    check("…but did NOT corrupt the model of the USER's weather (no self-echo)",
          np.allclose(rt._input_expectation, weather_before))

    # ⚠ The payoff canNOT yet be measured as «a topic jump rattles it less», and the reason is a
    # SEPARATE defect this probe refuses to paper over: both expectations live on
    # `_cortical_text_adapter` = PhoneticTextAdapter — the phase code for how a phrase SOUNDS, built
    # on the whole-clip cochlea. That average is blind to content (scripts/cochlear_meaning_probe:
    # «кот» ≈ «папа» ≈ 1.000), and measured here: «привет как дела» vs «квантовая хромодинамика
    # разрушила мой отпуск» → proximity 1.000, i.e. IDENTICAL. So the standing dialogue expectation
    # predicts the SOUND of the next turn, not its meaning, and `_absorb_input_surprise`'s promise
    # that «a topic jump rattles it» is structurally impossible on that channel. The semantic channel
    # (`_cortical_semantic_adapter`, PhaseTextAdapter) sits right beside it, unused by the
    # expectation, and DOES separate those pairs (0.858 / 0.900 vs 1.000 for identical).
    # Fixing that moves every downstream calibration (surprise → NE/ACh, chips, камертон), so it is
    # its own chunk — not smuggled in here. What IS closed and provable is the loop itself:
    check("the loop is closed regardless of the channel's resolution: my turn re-enters the "
          "expectation that judges the next one", moved > 1e-6)


# ── 3. the chemistry anticipates instead of waiting for the fall ────────────────────
def probe_chem() -> None:
    print("\n=== 3. CHEM — soothe BEFORE the dip; hold back BEFORE the burnout ===")
    from process.autonomic import _urge_mood_recovery
    from process.capacity_forecast import forecast_energy

    class _S:
        energy = 1.0

    class _L:
        class state:
            chem = np.array([0.5, 0.55, 0.5, 0.5, 0.5])   # 5HT healthy — nothing has fallen yet
        tick_count = 0

    class _RT:
        loop = _L()
        substrate = _S()

    rt = _RT()
    calm = _urge_mood_recovery(rt)
    check("5HT healthy, no precursor → no urge (doesn't cry wolf)", calm == 0.0, f"urge={calm}")

    rt._fragility_latest = {"per_axis": {"hyst": {"rising": True, "strength": 0.7}}}
    urge = _urge_mood_recovery(rt)
    check("5HT still healthy but the axis is SLOWING → urge fires ANYWAY (allostasis)",
          urge > 0.5, f"urge={urge:.2f} while 5HT={rt.loop.state.chem[1]}")

    # energy: falling fast, still above the floor
    rt2 = _RT()
    rt2.substrate = _S()
    for e in np.linspace(0.95, 0.55, 12):          # a steady drain, never yet under 0.3
        rt2.substrate.energy = float(e)
        proj = forecast_energy(rt2)
    check("a reserve that is still comfortable but DRAINING projects below itself",
          proj < 0.55, f"now=0.55 → projected={proj:.2f}")
    check("…so the LLM gate trips BEFORE the floor is reached", proj < 0.3,
          f"projected {proj:.2f} < floor 0.30")

    rt3 = _RT()
    rt3.substrate = _S()
    for e in np.linspace(0.4, 0.9, 12):            # recovering
        rt3.substrate.energy = float(e)
        proj_up = forecast_energy(rt3)
    check("a RECOVERING reserve foresees nothing (no phantom brake)", proj_up >= 0.9 - 1e-9,
          f"projected={proj_up:.2f}")


def main() -> None:
    print("=== Closed loops — does the consequence return as a cause? ===")
    probe_hand()
    probe_dialog()
    probe_chem()
    print("\n" + "=" * 62)
    print(f"CLOSED LOOPS: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 62)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
