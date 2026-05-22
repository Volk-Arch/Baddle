"""Biological time — the substrate's living heart + breath, and the autonomic
(симпатика↔парасимпатика) lean. Pure projections of chem (arousal NE / recovery
GABA), no new axis, no integration change (tick ≠ heartbeat)."""
from __future__ import annotations

import numpy as np

from core.projections import autonomic_tone, bio_rhythm
from core.state_vector import StateVector


def _state(ne=0.5, gaba=0.5) -> StateVector:
    chem = np.array([0.5, 0.5, ne, 0.5, gaba])
    return StateVector(chem=chem, aux=np.array([0.5, 0.5, 0.0]), body=np.zeros(3))


def test_aroused_heart_beats_faster_than_calm():
    aroused = bio_rhythm(_state(ne=1.0, gaba=0.1))
    calm = bio_rhythm(_state(ne=0.05, gaba=1.0))
    assert aroused["hr_bpm"] > calm["hr_bpm"]
    assert aroused["breath_per_min"] > calm["breath_per_min"]


def test_hr_hz_matches_bpm():
    r = bio_rhythm(_state(ne=0.7, gaba=0.4))
    assert abs(r["hr_hz"] - r["hr_bpm"] / 60.0) < 1e-3
    assert abs(r["breath_hz"] - r["breath_per_min"] / 60.0) < 1e-3


def test_recovery_slows_the_rate():
    # Same arousal, more recovery (GABA) → slower heart.
    low_rec = bio_rhythm(_state(ne=0.6, gaba=0.2))
    high_rec = bio_rhythm(_state(ne=0.6, gaba=0.9))
    assert high_rec["hr_bpm"] < low_rec["hr_bpm"]


def test_rate_bounded():
    fast = bio_rhythm(_state(ne=1.45, gaba=0.05))   # beyond [0,1] clamps via drive
    assert fast["hr_bpm"] <= 56.0 + 56.0 + 0.1      # drive clamped to 1.0


def test_autonomic_sympathetic_when_aroused():
    a = autonomic_tone(_state(ne=1.0, gaba=0.1))
    assert a["tone"] == "sympathetic"
    assert a["value"] > 0.2


def test_autonomic_parasympathetic_when_calm_recovering():
    a = autonomic_tone(_state(ne=0.05, gaba=1.0))
    assert a["tone"] == "parasympathetic"
    assert a["value"] < -0.2


def test_autonomic_balanced_at_baseline():
    a = autonomic_tone(_state(ne=0.5, gaba=0.5))
    assert a["tone"] == "balanced"


def test_autonomic_value_clamped():
    a = autonomic_tone(_state(ne=1.45, gaba=0.05))
    assert -1.0 <= a["value"] <= 1.0
