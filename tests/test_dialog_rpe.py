"""Dialog-level RPE feedback loop — substrate's last response IS prediction.

A+B+C combo:
A. Track last_response_phases (64-d PhaseTextAdapter projection).
B. On next user msg, dialog_rpe = circular_similarity(now, last_response).
   Centered (rpe − 0.5) perturbs 5HT axis (chem[1]) — substrate's
   own relaxation provides EMA semantics.
C. LTP/LTD on tracked wave_walk chain snaps по same centered RPE —
   anticipated-well snaps strengthen, missed ones fade.
"""

from __future__ import annotations

import numpy as np

from core.phase_memory import PhaseSnapshot
from api.runtime import Runtime


def test_first_turn_no_rpe():
    """No last_response_phases → _compute_dialog_rpe returns None.
    _apply_dialog_feedback на None is a no-op."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    assert rt._last_response_phases is None
    rpe = rt._compute_dialog_rpe("привет")
    assert rpe is None
    chem_before = rt.loop.state.chem.copy()
    rt._apply_dialog_feedback(rpe)
    np.testing.assert_array_equal(rt.loop.state.chem, chem_before)   # untouched


def test_response_tracking_round_trip():
    """Tracking a response makes the next message's RPE computable."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True

    rt._track_response_for_dialog_rpe("первая реплика substrate", chain_snap_refs=[])
    assert rt._last_response_phases is not None
    assert rt._last_response_phases.shape == (64,)
    rpe = rt._compute_dialog_rpe("следующее сообщение пользователя")
    assert rpe is not None
    assert 0.0 <= rpe <= 1.0


def test_identical_response_and_followup_gives_max_rpe():
    """If user repeats substrate's response verbatim, RPE ≈ 1.0 (perfect resonance)."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    response = "лето тёплое и долгое"
    rt._track_response_for_dialog_rpe(response, chain_snap_refs=[])
    rpe = rt._compute_dialog_rpe(response)
    # Same text → same phases → circular_similarity = 1.0.
    assert rpe == 1.0


def test_positive_rpe_raises_5ht():
    """Positive (>0.5) RPE → 5HT axis up; negative → down."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    # Pin 5HT к midpoint for a deterministic delta.
    rt.loop.state.chem[1] = 0.5

    # Synthetic phases: set last_response_phases directly + bypass adapter.
    rt._last_response_phases = np.zeros(64)
    # circular_similarity(zeros, zeros) = 1.0 → delta = +0.5 → chem[1] up.
    rt._apply_dialog_feedback(1.0)
    assert rt.loop.state.chem[1] > 0.5

    # Reset and check negative side.
    rt.loop.state.chem[1] = 0.5
    rt._apply_dialog_feedback(0.0)        # circ_sim=0 → delta=-0.5 → down
    assert rt.loop.state.chem[1] < 0.5


def test_ltp_strengthens_chain_on_positive_rpe():
    """Chain snaps gain weight на positive RPE (anticipated user well)."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    snap = PhaseSnapshot(phases=np.zeros(64), ts=0.0,
                         context={"text": "tracked"}, weight=1.0)
    rt._last_chain_snap_refs = [snap]
    rt._last_response_phases = np.zeros(64)        # required for non-None RPE path

    rt._apply_dialog_feedback(1.0)                  # full positive
    assert snap.weight > 1.0


def test_ltd_weakens_chain_on_negative_rpe():
    """Chain snaps lose weight на negative RPE (missed user's continuation)."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    snap = PhaseSnapshot(phases=np.zeros(64), ts=0.0,
                         context={"text": "tracked"}, weight=1.0)
    rt._last_chain_snap_refs = [snap]
    rt._last_response_phases = np.zeros(64)

    rt._apply_dialog_feedback(0.0)                  # full negative
    assert snap.weight < 1.0
    assert snap.weight >= 0.0                       # floor


def test_neutral_rpe_leaves_state_unchanged():
    """RPE = 0.5 (neutral resonance) → delta = 0 → нет изменений."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    snap = PhaseSnapshot(phases=np.zeros(64), ts=0.0,
                         context={"text": "neutral"}, weight=1.0)
    rt._last_chain_snap_refs = [snap]
    rt._last_response_phases = np.zeros(64)
    rt.loop.state.chem[1] = 0.5

    rt._apply_dialog_feedback(0.5)
    assert snap.weight == 1.0
    assert rt.loop.state.chem[1] == 0.5


def test_empty_response_resets_tracking():
    """Empty / failed response → state cleared so next-turn RPE doesn't fire on stale data."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    rt._track_response_for_dialog_rpe("a real response", chain_snap_refs=[
        PhaseSnapshot(phases=np.zeros(64), ts=0.0, context={"text": "x"}, weight=1.0),
    ])
    assert rt._last_response_phases is not None
    assert len(rt._last_chain_snap_refs) == 1

    rt._track_response_for_dialog_rpe("", chain_snap_refs=[])
    assert rt._last_response_phases is None
    assert rt._last_chain_snap_refs == []
