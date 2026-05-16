"""CounterWaveLayer tests."""

import numpy as np

from core.main_loop import MainLoop
from core.soul import Substrate
from core.state_vector import StateVector
from process.counter_wave import CounterWaveLayer
from process.dispatcher import Signal


def test_init_empty():
    layer = CounterWaveLayer()
    assert layer.active_count == 0
    np.testing.assert_array_equal(layer.bias_offset(), np.zeros(StateVector.n_units()))


def test_apply_non_counter_wave_signal_returns_none():
    layer = CounterWaveLayer()
    substrate = Substrate.fresh()
    sig = Signal(kind="dissonance", ts=1.0)
    assert layer.apply_signal(sig, substrate) is None
    assert layer.active_count == 0


def test_apply_counter_wave_picks_max_deviated_axis():
    """Most-deviated axis selected; offset opposite direction."""
    layer = CounterWaveLayer(shift_strength=0.5)
    substrate = Substrate.fresh()
    substrate.posteriors["gain"].mean = 0.9  # +0.4 от prior 0.5
    substrate.posteriors["damping"].mean = 0.45  # -0.05 от prior 0.5
    sig = Signal(kind="counter_wave", ts=1.0)
    axis_idx = layer.apply_signal(sig, substrate)
    assert axis_idx == 0  # "gain" = index 0
    assert layer.active_count == 1


def test_bias_offset_opposite_signed_deviation():
    """High-mean axis → offset negative (push down). Low-mean → offset positive."""
    layer = CounterWaveLayer(shift_strength=0.5)
    substrate = Substrate.fresh()
    substrate.posteriors["gain"].mean = 0.9  # +0.4 dev
    layer.apply_signal(Signal(kind="counter_wave", ts=1.0), substrate)
    offset = layer.bias_offset()
    # gain (idx 0): deviation +0.4, shift -0.4 * 0.5 = -0.2
    assert offset[0] < 0
    assert abs(offset[0] + 0.2) < 1e-9  # initial offset before any decay


def test_bias_offset_low_mean_positive_shift():
    layer = CounterWaveLayer(shift_strength=0.5)
    substrate = Substrate.fresh()
    substrate.posteriors["gain"].mean = 0.1  # -0.4 dev
    layer.apply_signal(Signal(kind="counter_wave", ts=1.0), substrate)
    offset = layer.bias_offset()
    # gain: dev -0.4, shift +0.4 * 0.5 = +0.2
    assert offset[0] > 0
    assert abs(offset[0] - 0.2) < 1e-9


def test_tick_decays_offset():
    layer = CounterWaveLayer(shift_strength=0.5, decay_ticks=10)
    substrate = Substrate.fresh()
    substrate.posteriors["gain"].mean = 0.9
    layer.apply_signal(Signal(kind="counter_wave", ts=1.0), substrate)
    initial_offset = float(layer.bias_offset()[0])

    for _ in range(5):
        layer.tick()
    halfway_offset = float(layer.bias_offset()[0])
    # After 5 of 10 ticks → ~half magnitude
    assert abs(halfway_offset) < abs(initial_offset)
    assert abs(halfway_offset - initial_offset / 2) < 1e-9


def test_tick_removes_expired():
    layer = CounterWaveLayer(decay_ticks=3)
    substrate = Substrate.fresh()
    substrate.posteriors["gain"].mean = 0.9
    layer.apply_signal(Signal(kind="counter_wave", ts=1.0), substrate)
    assert layer.active_count == 1
    for _ in range(3):
        layer.tick()
    assert layer.active_count == 0
    np.testing.assert_array_equal(layer.bias_offset(), np.zeros(StateVector.n_units()))


def test_no_op_when_substrate_at_prior():
    """No deviation → no shift to apply."""
    layer = CounterWaveLayer()
    substrate = Substrate.fresh()  # все axes at prior
    sig = Signal(kind="counter_wave", ts=1.0)
    assert layer.apply_signal(sig, substrate) is None


def test_main_loop_wiring_applies_bias_offset(tmp_path):
    """MainLoop reads counter_wave_layer.bias_offset() and tick()s it."""
    substrate = Substrate.fresh()
    substrate.posteriors["gain"].mean = 0.9
    layer = CounterWaveLayer(shift_strength=0.5, decay_ticks=10)
    layer.apply_signal(Signal(kind="counter_wave", ts=1.0), substrate)
    initial_offset = float(layer.bias_offset()[0])
    assert initial_offset != 0

    loop = MainLoop(substrate=substrate, counter_wave_layer=layer)
    rng = np.random.default_rng(0)
    loop.tick(dt=0.05, rng=rng)
    # Layer decayed by 1 tick
    after_offset = float(layer.bias_offset()[0])
    assert abs(after_offset) < abs(initial_offset)


def test_main_loop_without_counter_wave_layer():
    """Default loop (no counter_wave_layer) — works without it."""
    loop = MainLoop(Substrate.fresh())
    assert loop.counter_wave_layer is None
    rng = np.random.default_rng(0)
    result = loop.tick(dt=0.05, rng=rng)
    assert "state" in result


def test_e2e_generator_to_counter_wave_to_main_loop():
    """E2E: Generator emits counter_wave Signal → CounterWaveLayer applies →
    bias offset in MainLoop tick → state.chem[0] (gain) pushed против deviation."""
    substrate = Substrate.fresh()
    substrate.posteriors["gain"].mean = 0.9  # gain very high

    layer = CounterWaveLayer(shift_strength=0.5, decay_ticks=50)
    sig = Signal(kind="counter_wave", ts=1.0)
    layer.apply_signal(sig, substrate)

    # gain is at idx 0; offset negative (push down)
    loop = MainLoop(
        substrate=substrate,
        state=StateVector(chem=np.full(5, 0.5), aux=np.array([0.5, 0.5, 0.5]),
                          body=np.zeros(3)),
        counter_wave_layer=layer,
        sigma_amp=0.0,  # disable noise for deterministic test
    )
    # Без counter_wave: state would settle к bias[0]=0.9 (posterior mean)
    # С counter_wave: bias[0] = 0.9 + offset (-0.2) = 0.7 first tick, decays
    rng = np.random.default_rng(0)
    for _ in range(30):
        loop.tick(dt=0.1, rng=rng)
    # State should not reach 0.9 — counter_wave pulled effective bias к ~0.7
    # При decay_ticks=50, после 30 ticks ~40% strength remains, still significant
    assert loop.state.chem[0] < 0.9, f"chem[0]={loop.state.chem[0]:.3f}, expected < 0.9"
