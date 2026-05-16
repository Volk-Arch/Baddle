"""Biology-informed coupling initialization tests."""

import numpy as np

from core.couplings import CouplingMatrix
from core.soul import Substrate
from core.state_vector import StateVector


# Index map (см. biology_init docstring):
GAIN, HYST, APERTURE, PLASTICITY, DAMPING = 0, 1, 2, 3, 4
VALENCE, AGENCY, BURNOUT = 5, 6, 7


def test_biology_init_symmetric_and_zero_diag():
    c = CouplingMatrix.biology_init()
    np.testing.assert_allclose(c.w, c.w.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(c.w), 0.0, atol=1e-12)


def test_biology_init_shape():
    c = CouplingMatrix.biology_init()
    assert c.w.shape == (StateVector.n_units(), StateVector.n_units())


def test_da_5ht_mutual_inhibition():
    c = CouplingMatrix.biology_init(scale=0.3)
    assert c.w[GAIN, HYST] < -0.25  # strong negative
    assert c.w[HYST, GAIN] == c.w[GAIN, HYST]


def test_da_ne_co_activation():
    c = CouplingMatrix.biology_init(scale=0.3)
    assert c.w[GAIN, APERTURE] > 0.25  # strong positive (catecholamines)


def test_gaba_inhibits_chem():
    c = CouplingMatrix.biology_init(scale=0.3)
    assert c.w[DAMPING, GAIN] < 0      # GABA-DA inhibition
    assert c.w[DAMPING, APERTURE] < 0  # GABA-NE antagonism
    assert c.w[DAMPING, PLASTICITY] < 0  # GABA-ACh antagonism


def test_burnout_negative_к_da_5ht():
    c = CouplingMatrix.biology_init(scale=0.3)
    assert c.w[BURNOUT, GAIN] < -0.1
    assert c.w[BURNOUT, HYST] < -0.05


def test_da_valence_positive():
    c = CouplingMatrix.biology_init(scale=0.3)
    assert c.w[GAIN, VALENCE] > 0.05  # motivation → positive affect


def test_scale_parameter_scales_pairs():
    """Larger scale → proportionally stronger biology pairs."""
    c_small = CouplingMatrix.biology_init(scale=0.1)
    c_large = CouplingMatrix.biology_init(scale=0.5)
    # DA-5HT pair magnitudes scale linearly
    assert abs(c_large.w[GAIN, HYST]) > abs(c_small.w[GAIN, HYST])


def test_substrate_fresh_default_uses_biology():
    """Substrate.fresh() default biology_couplings=True."""
    s = Substrate.fresh()
    # Verify DA-5HT antagonism в default substrate
    assert s.couplings.w[GAIN, HYST] < -0.2


def test_substrate_fresh_opt_out_biology():
    """biology_couplings=False → random Gaussian."""
    s = Substrate.fresh(biology_couplings=False)
    # Symmetric + zero diag still enforced
    np.testing.assert_allclose(s.couplings.w, s.couplings.w.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(s.couplings.w), 0.0, atol=1e-12)
    # No specific biology structure (random N(0, 0.1²))
    # Just check magnitude reasonable
    assert np.max(np.abs(s.couplings.w)) < 0.5


def test_biology_couplings_persist_through_save_load(tmp_path):
    """Biology couplings round-trip через soul file."""
    s = Substrate.fresh()
    initial_da_5ht = s.couplings.w[GAIN, HYST]
    path = tmp_path / "soul.json"
    s.save(path)
    s2 = Substrate.load(path)
    assert s2.couplings.w[GAIN, HYST] == initial_da_5ht
