"""Smoke tests — module structure imports cleanly."""


def test_core_imports():
    from core import state_vector, couplings, energy, langevin, projections

    assert state_vector is not None
    assert couplings is not None
    assert energy is not None
    assert langevin is not None
    assert projections is not None
