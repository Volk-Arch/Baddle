"""perturb_chem — one-shot stochastic annealing kick on the chem axes, fired on
a detected stuck-state to escape a chem attractor. Zero-mean (annealing, not a
directed push), clamped to the healthy corridor."""

import numpy as np

from core.diffusion_dynamics import STUCK_CHEM_ANNEAL_STD, perturb_chem


class _S:
    """Minimal stand-in — perturb_chem only touches `.chem`."""
    def __init__(self, chem):
        self.chem = np.asarray(chem, dtype=float)


def test_perturb_chem_moves_state():
    s = _S([0.5, 0.5, 0.5, 0.5, 0.5])
    before = s.chem.copy()
    perturb_chem(s, rng=np.random.default_rng(0))
    assert not np.allclose(s.chem, before)        # the kick actually moved chem
    assert s.chem.shape == before.shape


def test_perturb_chem_stays_in_corridor():
    s = _S([0.05, 1.45, 0.5, 0.06, 1.44])         # axes at the edges
    perturb_chem(s, magnitude=1.0, rng=np.random.default_rng(1))   # big kick
    assert np.all(s.chem >= 0.05)
    assert np.all(s.chem <= 1.45)


def test_perturb_chem_is_zero_mean():
    # Annealing, not a directed push: average displacement ≈ 0 over many kicks
    # (mid-corridor so no clamp asymmetry).
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(2000):
        s = _S([0.75] * 5)
        perturb_chem(s, rng=rng)
        deltas.append(s.chem - 0.75)
    assert abs(float(np.mean(deltas))) < 0.01


def test_default_magnitude_positive():
    assert STUCK_CHEM_ANNEAL_STD > 0
