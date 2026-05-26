"""_current_phase_signature regression — gap E audit (2026-05-26).

Before fix: api/runtime.py:3446 read `self.CORTICAL_TEXT_SLOTS`, an attribute
never defined in __init__ — каждый вызов AttributeError'd, silently swallowed by
each caller's try/except. Action log stamping и universal-address tagging
quietly broke. Now: delegates к _state_phase_signature → 5-d body⊕affect.
"""

from __future__ import annotations

import numpy as np

from api.runtime import Runtime


def test_returns_finite_5d_vector_without_raising():
    rt = Runtime(auto_load=False)
    sig = rt._current_phase_signature()
    # 5-d body+affect — same shape as _state_phase_signature.
    assert isinstance(sig, np.ndarray)
    assert sig.shape == (5,)
    # Phases live в [0, 2π) — no NaN, no inf.
    assert np.all(np.isfinite(sig))


def test_record_action_actually_records():
    """The bug used к silently kill action logging — _record_action's
    try/except swallowed the AttributeError → action_log never got entries.
    After fix the action_log is populated normally."""
    rt = Runtime(auto_load=False)
    initial_count = len(list(rt.action_log.recent(500)))
    rt._record_action("test_action", outcome_rpe=0.0)
    after_count = len(list(rt.action_log.recent(500)))
    assert after_count == initial_count + 1


def test_phases_at_creation_tag_attached():
    """Universal-address tagging used к silently skip phases_at_creation
    via the same swallowed AttributeError. Now nodes carry the felt-context
    stamp at creation time."""
    rt = Runtime(auto_load=False)
    # _stamp_substrate_context calls _current_phase_signature к build
    # extras["phases_at_creation"]. Verify that happy path now produces it.
    stamp = rt._stamp_substrate_context()
    assert "phases_at_creation" in stamp
    assert isinstance(stamp["phases_at_creation"], list)
    assert len(stamp["phases_at_creation"]) == 5
