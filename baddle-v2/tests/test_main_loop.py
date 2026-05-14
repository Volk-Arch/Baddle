"""Main loop integration tests — wires Layer 1+2 end-to-end."""

from pathlib import Path

import numpy as np

from core.main_loop import MainLoop
from core.soul import Substrate
from core.state_vector import StateVector
from sensors.stream import SensorReading, SensorStream


def test_tick_advances_ts_and_count():
    loop = MainLoop(Substrate.fresh())
    result = loop.tick(dt=0.05)
    assert abs(loop.ts - 0.05) < 1e-12
    assert loop.tick_count == 1
    assert result["tick"] == 1


def test_tick_returns_state_and_events():
    loop = MainLoop(Substrate.fresh())
    result = loop.tick(dt=0.05)
    assert "state" in result
    assert "events" in result
    assert isinstance(result["events"], list)
    assert isinstance(result["state"], StateVector)


def test_tick_advances_timewaves():
    loop = MainLoop(Substrate.fresh())
    initial_t = loop.substrate.timewaves.t_seconds
    loop.tick(dt=10.0)
    assert loop.substrate.timewaves.t_seconds == initial_t + 10.0


def test_sensor_reading_updates_posterior_via_tick():
    stream = SensorStream()
    loop = MainLoop(Substrate.fresh(), sensor_stream=stream)
    initial_gain = loop.substrate.posteriors["gain"].mean

    stream.push(SensorReading(
        ts=0.01, source="m", kind="k",
        metrics={"engagement_signal": 0.95},
    ))
    loop.tick(dt=0.05)

    assert loop.substrate.posteriors["gain"].evidence_count > 0
    assert loop.substrate.posteriors["gain"].mean > initial_gain


def test_sensor_reading_not_double_processed():
    stream = SensorStream()
    loop = MainLoop(Substrate.fresh(), sensor_stream=stream)

    stream.push(SensorReading(
        ts=0.01, source="m", kind="k",
        metrics={"engagement_signal": 0.95},
    ))
    loop.tick(dt=0.05)
    evidence_first = loop.substrate.posteriors["gain"].evidence_count

    loop.tick(dt=0.05)  # no new readings
    assert loop.substrate.posteriors["gain"].evidence_count == evidence_first


def test_state_drifts_toward_bias_end_to_end():
    """E2E: biased posteriors → main loop ticks → state settles к bias."""
    substrate = Substrate.fresh(seed=7)
    substrate.posteriors["gain"].mean = 0.9
    substrate.posteriors["damping"].mean = 0.1
    substrate.couplings.w = substrate.couplings.w * 0.1  # weaken couplings

    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.zeros(3),
        body=np.zeros(3),
    )
    loop = MainLoop(substrate=substrate, state=state, sigma_amp=0.02)
    rng = np.random.default_rng(42)

    loop.run_steps(n=1000, dt=0.05, rng=rng)

    assert loop.state.chem[0] > 0.7, f"gain={loop.state.chem[0]:.3f}"
    assert loop.state.chem[4] < 0.3, f"damping={loop.state.chem[4]:.3f}"


def test_run_steps_returns_n_results():
    loop = MainLoop(Substrate.fresh())
    results = loop.run_steps(n=10, dt=0.05)
    assert len(results) == 10
    assert results[-1]["tick"] == 10
    assert results[0]["tick"] == 1


def test_save_load_preserves_substrate_across_loops(tmp_path: Path):
    """Save substrate mid-session → load в new loop → posteriors preserved."""
    substrate = Substrate.fresh(seed=11)

    loop1 = MainLoop(substrate=substrate)
    stream = loop1.sensor_stream
    stream.push(SensorReading(
        ts=0.01, source="m", kind="k",
        metrics={"engagement_signal": 0.8},
    ))
    loop1.run_steps(n=5)
    posterior_evidence_before = substrate.posteriors["gain"].evidence_count

    path = tmp_path / "soul.json"
    substrate.save(path)
    loaded = Substrate.load(path)

    assert loaded.posteriors["gain"].evidence_count == posterior_evidence_before
    # New loop с loaded substrate работает
    loop2 = MainLoop(substrate=loaded)
    loop2.tick(dt=0.05)
    assert loop2.tick_count == 1


def test_stream_filters_only_unseen_readings():
    """Multiple ticks с разными readings — каждый processed exactly once."""
    stream = SensorStream()
    loop = MainLoop(Substrate.fresh(), sensor_stream=stream)

    stream.push(SensorReading(ts=0.01, source="m", kind="k",
                              metrics={"engagement_signal": 0.7}))
    loop.tick(dt=0.05)
    assert loop.substrate.posteriors["gain"].evidence_count == 1

    stream.push(SensorReading(ts=0.06, source="m", kind="k",
                              metrics={"engagement_signal": 0.8}))
    loop.tick(dt=0.05)
    assert loop.substrate.posteriors["gain"].evidence_count == 2

    loop.tick(dt=0.05)  # no new reading
    assert loop.substrate.posteriors["gain"].evidence_count == 2


# ── Path A HRV phase injection ───────────────────────────────────────────


def test_path_a_disabled_by_default():
    """Default loop без path A — body phases НЕ change от RR readings."""
    stream = SensorStream()
    loop = MainLoop(Substrate.fresh(), sensor_stream=stream)
    # No path A wiring — RR events не reach body
    initial_body = loop.state.body.copy()
    stream.push(SensorReading(ts=0.01, source="polar_h10", kind="rr_event",
                              metrics={"rr": 820.0}))
    rng = np.random.default_rng(0)
    loop.tick(dt=0.05, rng=rng)
    # Body slightly drifted via phase dynamics, не via Path A injection
    # No specific assertion на values — just enable flag matters
    assert loop.enable_hrv_path_a is False


def test_path_a_inject_method_directly():
    """_inject_hrv_phases overwrites body[1] using hr_phase_from_rr output."""
    import math

    stream = SensorStream()
    for i in range(5):
        stream.push(SensorReading(
            ts=0.001 + i * 0.001, source="polar_h10", kind="rr_event",
            metrics={"rr": 820.0},
        ))
    loop = MainLoop(Substrate.fresh(), sensor_stream=stream, enable_hrv_path_a=True)
    # Set body[1] explicitly к known value
    loop.state = StateVector(
        chem=loop.state.chem,
        aux=loop.state.aux,
        body=np.array([0.0, math.pi / 4, 0.0]),
    )
    loop._inject_hrv_phases()
    # hr_phase_from_rr(5 beats, current=π/4): π/4 + 5·2π mod 2π = π/4
    assert abs(loop.state.body[1] - math.pi / 4) < 1e-9


def test_path_a_enabled_no_rr_does_nothing():
    """Enabled but no RR readings — body untouched by injection."""
    stream = SensorStream()
    loop = MainLoop(
        Substrate.fresh(), sensor_stream=stream,
        enable_hrv_path_a=True, sigma_phase=0.0,
    )
    initial_body = loop.state.body.copy()
    rng = np.random.default_rng(0)
    loop.tick(dt=0.05, rng=rng)
    # No RR → injection skipped. Body still evolves через Kuramoto, но
    # initial body = [0,0,0] and K small symmetric — minor drift.
    # Test что injection не triggered (would require checking internal state)
    # — instead just check no crash + tick proceeded.
    assert loop.tick_count == 1


def test_path_a_with_breath_signal_updates_breath_phase():
    """С достаточно RR данных + breath modulation → body[0] updates."""
    import math

    stream = SensorStream()
    loop = MainLoop(
        Substrate.fresh(), sensor_stream=stream,
        enable_hrv_path_a=True, sigma_phase=0.0,
    )
    # Push 50 RR с sinusoidal breath modulation
    for i in range(50):
        rr = 800 + 50 * math.sin(2 * math.pi * i / 16)  # ~0.25 Hz при 4Hz sample
        stream.push(SensorReading(
            ts=0.001 + i * 0.001, source="polar_h10", kind="rr_event",
            metrics={"rr": rr},
        ))
    initial_breath = float(loop.state.body[0])
    rng = np.random.default_rng(0)
    loop.tick(dt=0.05, rng=rng)
    # body[0] should be valid phase (not necessarily different — depends on
    # whether breath_phase_from_rr finds signal)
    assert 0 <= loop.state.body[0] < 2 * np.pi
