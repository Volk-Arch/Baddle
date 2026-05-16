"""Reserved `subtractive_chem` flag (workstream c.1 в
`docs/diffusion-paradigm.md`).

Flag is a no-op marker at c.1 — c.2-c.10 will gate behaviour off it.
Tests check:
- Default False everywhere (no behaviour change pre-c.2)
- Constructor accepts the flag
- Runtime exposes it as `rt.subtractive_chem`
- Substrate dataclass field present
- Reset preserves OR explicitly flips the flag
- No regression on existing test suite (verified separately by full run)
"""

from __future__ import annotations


# ── Substrate-level ────────────────────────────────────────────────────


def test_substrate_fresh_default_subtractive_chem_false():
    from core.soul import Substrate
    s = Substrate.fresh()
    assert s.subtractive_chem is False


def test_substrate_fresh_subtractive_chem_true_accepted():
    from core.soul import Substrate
    s = Substrate.fresh(subtractive_chem=True)
    assert s.subtractive_chem is True


# ── Runtime-level ──────────────────────────────────────────────────────


def test_runtime_default_subtractive_chem_false():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt.subtractive_chem is False
    assert rt.substrate.subtractive_chem is False


def test_runtime_subtractive_chem_true_propagates():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False, subtractive_chem=True)
    assert rt.subtractive_chem is True
    assert rt.substrate.subtractive_chem is True


def test_runtime_subtractive_cortex_default_true_unchanged():
    """Regression — subtractive_cortex default unaffected by c.1 addition."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt.subtractive_cortex is True
    assert rt.substrate.cortical_resonator.subtractive is True


def test_runtime_reset_preserves_chem_flag_by_default():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False, subtractive_chem=True)
    rt.reset()
    assert rt.subtractive_chem is True
    assert rt.substrate.subtractive_chem is True


def test_runtime_reset_explicit_flip_to_false():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False, subtractive_chem=True)
    rt.reset(subtractive_chem=False)
    assert rt.subtractive_chem is False
    assert rt.substrate.subtractive_chem is False


def test_runtime_reset_explicit_flip_to_true():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False, subtractive_chem=False)
    rt.reset(subtractive_chem=True)
    assert rt.subtractive_chem is True
    assert rt.substrate.subtractive_chem is True


# ── No-op verification (no behaviour change at c.1) ────────────────────


def test_subtractive_chem_true_does_not_break_tick():
    """c.1 is reserve-only — flag=True must not break existing tick path."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False, subtractive_chem=True)
    rt.tick(5)
    snap = rt.state_snapshot()
    # Standard snapshot keys present — substrate operating normally
    for k in ("chem", "named_state", "sync_regime", "capacity_pressure"):
        assert k in snap


def test_subtractive_chem_does_not_alter_snapshot_shape():
    """A/B test — snapshot keys identical with flag on vs off."""
    from api.runtime import Runtime
    rt_off = Runtime(auto_load=False, subtractive_chem=False)
    rt_on = Runtime(auto_load=False, subtractive_chem=True)
    rt_off.tick(3)
    rt_on.tick(3)
    snap_off = rt_off.state_snapshot()
    snap_on = rt_on.state_snapshot()
    assert set(snap_off.keys()) == set(snap_on.keys())
