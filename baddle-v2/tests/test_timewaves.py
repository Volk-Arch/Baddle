"""TimeWaves tests."""

import numpy as np

from core.timewaves import TimeWaves


def test_phases_shape():
    tw = TimeWaves(sync_to_now=False)
    p = tw.phases()
    assert p.shape == (3,)


def test_initial_phases_zero_when_not_sync():
    tw = TimeWaves(sync_to_now=False)
    p = tw.phases()
    assert np.all(p == 0.0)


def test_step_advances_circadian_phase():
    tw = TimeWaves(sync_to_now=False)
    tw.step(3600)  # 1h
    p = tw.phases()
    expected = 2 * np.pi * 3600 / 86400
    assert abs(p[0] - expected) < 1e-9


def test_step_advances_ultradian_faster():
    tw = TimeWaves(sync_to_now=False)
    tw.step(1)  # 1 sec
    p = tw.phases()
    # Ultradian period 5400s; phase advance = 2π/5400 ≈ 0.00116
    assert p[1] > p[0]  # ultradian advances faster чем circadian


def test_phases_wrap_modulo_2pi():
    tw = TimeWaves(sync_to_now=False)
    tw.step(24 * 3600 * 3)  # 3 full circadian periods
    p = tw.phases()
    assert 0 <= p[0] < 2 * np.pi


def test_save_load_roundtrip():
    tw = TimeWaves(sync_to_now=False)
    tw.step(12345)
    saved = tw.save_state()
    tw2 = TimeWaves(sync_to_now=False)
    tw2.load_state(saved)
    assert tw2.t_seconds == tw.t_seconds


def test_resync_no_op_when_not_sync_to_now():
    tw = TimeWaves(sync_to_now=False)
    tw.t_seconds = 12345.0
    tw.resync_to_wall_clock()
    assert tw.t_seconds == 12345.0
