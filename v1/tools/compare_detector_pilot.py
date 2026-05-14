"""compare_detector_pilot.py — Phase 3 D pilot comparison tool.

Прогон сценариев через original `detect_coherence_crit` vs wave replacement
`coherence_crit_from_wave`. Output — ASCII matrix кто когда fires, +
agreement metrics. ASCII-only чтобы Windows cp1251 не ломал print.

Run: `python tools/compare_detector_pilot.py`
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# Force UTF-8 stdout (Windows default cp1251 ломает unicode)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.process.detectors import detect_coherence_crit, build_detector_context
from src.wave_engine.detector_replacements import coherence_crit_from_wave
from src.wave_engine.generator import EmissionEvent
from src.process.signals import Signal


# ── Scenario fixtures ────────────────────────────────────────────────────


def make_dissonance(coh: float = 0.1) -> EmissionEvent:
    return EmissionEvent(
        tick=100, kind='dissonance',
        phases=np.zeros(64),
        coherence=coh, distinctness=0.5,
        note=f'R={coh:.2f} below 0.4-2σ',
    )


def make_focus(coh: float = 0.5) -> EmissionEvent:
    return EmissionEvent(
        tick=100, kind='focus',
        phases=np.zeros(64),
        coherence=coh, distinctness=0.5,
        note=f'R={coh:.2f} > q75',
    )


def make_recall(coh: float = 0.4) -> EmissionEvent:
    return EmissionEvent(
        tick=100, kind='recall',
        phases=np.zeros(64),
        coherence=coh, distinctness=0.5,
        note='past pattern z=2.5',
    )


# Comprehensive scenarios — каждый тестит конкретный gate
SCENARIOS = [
    # (name, hrv_running, coh, emissions, expected_intuition)
    ("HRV off",                     False, 0.1, [],                              "both skip"),
    ("Normal coherence, no events", True,  0.5, [],                              "both skip"),
    ("Normal coherence, dissonance",True,  0.5, [make_dissonance()],             "both skip (coh ok)"),
    ("Low coh, no events",          True,  0.2, [],                              "ORIG only"),
    ("Low coh, focus only",         True,  0.2, [make_focus()],                  "ORIG only"),
    ("Low coh, recall only",        True,  0.2, [make_recall()],                 "ORIG only"),
    ("Low coh, dissonance",         True,  0.2, [make_dissonance()],             "BOTH"),
    ("Low coh, multi dissonance",   True,  0.15, [make_dissonance(), make_dissonance()], "BOTH"),
    ("Critical coh, dissonance",    True,  0.05, [make_dissonance()],            "BOTH (high urgency)"),
    ("Coh None (no HRV data)",      True,  None, [make_dissonance()],            "both skip"),
    ("Boundary coh=0.249",          True,  0.249, [make_dissonance()],           "BOTH (just below)"),
    ("Boundary coh=0.251",          True,  0.251, [make_dissonance()],           "both skip (just above)"),
    ("Mixed events",                True,  0.2, [make_focus(), make_dissonance(), make_recall()], "BOTH (any dissonance)"),
]


def run_original(scenario):
    """Simulate detect_coherence_crit за scenario."""
    name, hrv_running, coh, _, _ = scenario
    # Mock HRV manager
    mgr = MagicMock()
    mgr.is_running = hrv_running
    mgr.get_baddle_state.return_value = {'coherence': coh}

    # Mock ctx (only manager check matters)
    ctx = MagicMock()
    ctx.now = 1000.0

    with patch('src.sensors.manager.get_manager', return_value=mgr):
        return detect_coherence_crit(ctx)


def run_replacement(scenario):
    """Simulate coherence_crit_from_wave за scenario."""
    name, hrv_running, coh, emissions, _ = scenario
    mgr = MagicMock()
    mgr.is_running = hrv_running

    rgk = MagicMock()
    rgk.hrv_coherence = coh

    with patch('src.sensors.manager.get_manager', return_value=mgr):
        return coherence_crit_from_wave(rgk, emissions, now=1000.0)


def fmt(sig):
    """Render Signal for table cell."""
    if sig is None:
        return "—"
    return f"FIRES (u={sig.urgency:.2f})"


def main():
    print("# detect_coherence_crit vs coherence_crit_from_wave — pilot comparison\n")
    print(f"{'Scenario':<35} {'Original':<25} {'Replacement':<25} {'Match':<12}")
    print(f"{'-'*35} {'-'*25} {'-'*25} {'-'*12}")

    matches = 0
    fires_orig = 0
    fires_repl = 0
    both_fire = 0
    only_orig = 0
    only_repl = 0
    for scenario in SCENARIOS:
        name = scenario[0]
        orig = run_original(scenario)
        repl = run_replacement(scenario)
        same = (orig is None) == (repl is None)
        if same:
            matches += 1
        if orig is not None:
            fires_orig += 1
        if repl is not None:
            fires_repl += 1
        if orig is not None and repl is not None:
            both_fire += 1
        elif orig is not None and repl is None:
            only_orig += 1
        elif repl is not None and orig is None:
            only_repl += 1
        match_mark = "OK" if same else ("DIFF orig" if orig else "DIFF repl")
        print(f"{name:<35} {fmt(orig):<25} {fmt(repl):<25} {match_mark:<12}")

    n = len(SCENARIOS)
    print()
    print(f"## Summary ({n} scenarios)")
    print(f"- Agreement: {matches}/{n} ({100*matches/n:.0f}%)")
    print(f"- Both fire: {both_fire}")
    print(f"- Only original fires: {only_orig}  ← wave replacement МИССИТ эти")
    print(f"- Only replacement fires: {only_repl}  ← wave «галлюцинирует»?")
    print(f"- Both skip: {n - both_fire - only_orig - only_repl}")
    print()
    print(f"Original total fires:   {fires_orig}/{n}")
    print(f"Replacement total fires: {fires_repl}/{n}")


if __name__ == "__main__":
    main()
