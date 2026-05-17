"""Typing phase extraction — Path A — keystroke rate → body[2] oscillator.

См. ../../docs/target-architecture.md § Layer 1 — body rhythm phases.

Path A: typing rhythm becomes body oscillator. Rate (keystrokes/sec)
maps к frequency (Hz); body[2] phase advances per tick at that frequency.
When typing pauses, rate → 0, phase stops — substrate's «typing rhythm»
rests, body[2] reverts к Kuramoto-driven motion.

Mirrors hrv_phase.py shape (hr_phase, breath_phase) — each body phase
slot has a path A extractor от corresponding sensor stream.
"""

from __future__ import annotations

import math


def typing_phase_advance(
    keystroke_count: int,
    window_s: float,
    current_phase: float,
    dt: float = 0.05,
) -> float:
    """Advance body[2] phase based on typing rate over rolling window.

    rate = keystroke_count / window_s  (Hz, ≈ keystrokes per second)
    advance = 2π · rate · dt           (radians per tick)

    Args:
        keystroke_count: # of keystrokes observed в window.
        window_s: window duration in seconds (>0).
        current_phase: previous phase (radians).
        dt: tick interval (seconds).

    Returns:
        New phase ∈ [0, 2π).
    """
    if window_s <= 0 or keystroke_count <= 0:
        return current_phase % (2.0 * math.pi)
    rate = keystroke_count / window_s
    advance = 2.0 * math.pi * rate * dt
    return (current_phase + advance) % (2.0 * math.pi)
