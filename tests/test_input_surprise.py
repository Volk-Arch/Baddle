"""User push = force: input surprise (vs a running expectation) rattles the
chemistry via perturb_chem ∝ surprise, then it resettles; expectation habituates."""
import numpy as np

import core.projections as proj
from api.runtime import Runtime


def _stub_phases(rt, vec):
    # Override the cortical text adapter's encode → fixed phases (no ST load).
    rt._cortical_text_adapter.encode = lambda text, v=np.asarray(vec, float): v


def test_first_input_sets_expectation_no_shove():
    rt = Runtime(auto_load=False)
    _stub_phases(rt, np.zeros(21))
    before = rt.loop.state.chem.copy()
    rt._absorb_input_surprise("hello")
    assert rt._input_expectation is not None
    assert rt._last_input_surprise["surprise"] == 0.0
    assert np.array_equal(rt.loop.state.chem, before)  # nothing to be surprised at


def test_surprising_input_rattles_chem():
    rt = Runtime(auto_load=False)
    _stub_phases(rt, np.zeros(21))
    rt._absorb_input_surprise("a")              # expectation = zeros
    _stub_phases(rt, np.full(21, np.pi))         # opposite phases → max surprise
    before = rt.loop.state.chem.copy()
    rt._absorb_input_surprise("b")
    assert rt._last_input_surprise["surprise"] > 0.5
    assert not np.array_equal(rt.loop.state.chem, before)  # chemistry moved
    assert np.all(rt.loop.state.chem >= 0.05) and np.all(rt.loop.state.chem <= 1.45)


def test_familiar_input_low_surprise_no_rattle():
    rt = Runtime(auto_load=False)
    _stub_phases(rt, np.full(21, 1.0))
    rt._absorb_input_surprise("x")              # expectation = [1...]
    before = rt.loop.state.chem.copy()
    rt._absorb_input_surprise("x")              # same → ~no surprise
    assert rt._last_input_surprise["surprise"] < 0.05
    assert np.allclose(rt.loop.state.chem, before, atol=1e-3)


def test_habituation_lowers_surprise():
    rt = Runtime(auto_load=False)
    _stub_phases(rt, np.zeros(21))
    rt._absorb_input_surprise("seed")           # expectation = zeros
    _stub_phases(rt, np.full(21, 2.0))           # a new repeated input
    s = []
    for _ in range(8):
        rt._absorb_input_surprise("same")
        s.append(rt._last_input_surprise["surprise"])
    assert s[-1] < s[0]  # expectation drifts toward it → surprise decays


def test_focus_raises_surprise_on_a_thread_jump(monkeypatch):
    # State-conditional predict-input: the substrate's precision (Q) weights the
    # sharp «current thread» predictor vs the broad «weather» baseline. A probe
    # that matches the weather but jumps from the thread → an OPEN substrate (Q=0)
    # shrugs; a FOCUSED one (Q=1) is jolted (it had committed to the thread).
    def probe_surprise(focus):
        rt = Runtime(auto_load=False)
        _stub_phases(rt, np.full(21, np.pi))           # probe = π
        rt._input_expectation = np.full(21, np.pi)     # weather centered at the probe
        rt._context_expectation = np.zeros(21)         # current thread elsewhere
        monkeypatch.setattr(proj, "q_factor", lambda *a, **k: focus)
        rt._absorb_input_surprise("probe")
        return rt._last_input_surprise

    open_s = probe_surprise(0.0)
    focused_s = probe_surprise(1.0)
    assert open_s["surprise"] < 0.05              # probe == weather → open shrugs
    assert focused_s["surprise"] > 0.95           # jump from the thread → focused jolts
    assert focused_s["focus"] == 1.0
    assert focused_s["surprise"] > open_s["surprise"]
