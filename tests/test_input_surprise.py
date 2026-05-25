"""User push = force: input surprise (vs a running expectation) rattles the
chemistry via perturb_chem ∝ surprise, then it resettles; expectation habituates."""
import numpy as np

from api.runtime import Runtime


def _stub_phases(rt, vec):
    # Override the cortical text adapter's encode → fixed phases (no ST load).
    rt._cortical_text_adapter.encode = lambda text, enc, v=np.asarray(vec, float): v


def test_first_input_sets_expectation_no_shove():
    rt = Runtime(auto_load=False)
    _stub_phases(rt, np.zeros(8))
    before = rt.loop.state.chem.copy()
    rt._absorb_input_surprise("hello")
    assert rt._input_expectation is not None
    assert rt._last_input_surprise["surprise"] == 0.0
    assert np.array_equal(rt.loop.state.chem, before)  # nothing to be surprised at


def test_surprising_input_rattles_chem():
    rt = Runtime(auto_load=False)
    _stub_phases(rt, np.zeros(8))
    rt._absorb_input_surprise("a")              # expectation = zeros
    _stub_phases(rt, np.full(8, np.pi))         # opposite phases → max surprise
    before = rt.loop.state.chem.copy()
    rt._absorb_input_surprise("b")
    assert rt._last_input_surprise["surprise"] > 0.5
    assert not np.array_equal(rt.loop.state.chem, before)  # chemistry moved
    assert np.all(rt.loop.state.chem >= 0.05) and np.all(rt.loop.state.chem <= 1.45)


def test_familiar_input_low_surprise_no_rattle():
    rt = Runtime(auto_load=False)
    _stub_phases(rt, np.full(8, 1.0))
    rt._absorb_input_surprise("x")              # expectation = [1...]
    before = rt.loop.state.chem.copy()
    rt._absorb_input_surprise("x")              # same → ~no surprise
    assert rt._last_input_surprise["surprise"] < 0.05
    assert np.allclose(rt.loop.state.chem, before, atol=1e-3)


def test_habituation_lowers_surprise():
    rt = Runtime(auto_load=False)
    _stub_phases(rt, np.zeros(8))
    rt._absorb_input_surprise("seed")           # expectation = zeros
    _stub_phases(rt, np.full(8, 2.0))           # a new repeated input
    s = []
    for _ in range(8):
        rt._absorb_input_surprise("same")
        s.append(rt._last_input_surprise["surprise"])
    assert s[-1] < s[0]  # expectation drifts toward it → surprise decays
