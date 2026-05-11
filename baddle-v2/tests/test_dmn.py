"""DMN — idle detector + probe scheduler tests."""

from process.dmn import DMN


def test_init_no_user_activity_immediately_idle():
    """Без mark_user_activity, ts=0 — idle = 0 (initial)."""
    d = DMN(idle_threshold_seconds=60)
    # ts=0, last_user_event=0 → idle=0 → not yet exceeds 60s
    assert d.idle_seconds(0.0) == 0.0
    assert d.should_probe(0.0) is False


def test_idle_seconds_grows_with_ts():
    d = DMN()
    d.mark_user_activity(10.0)
    assert d.idle_seconds(70.0) == 60.0


def test_should_probe_false_before_threshold():
    d = DMN(idle_threshold_seconds=60, probe_cooldown_seconds=0)
    d.mark_user_activity(0.0)
    assert d.should_probe(30.0) is False  # 30 < 60


def test_should_probe_true_after_threshold():
    d = DMN(idle_threshold_seconds=60, probe_cooldown_seconds=0)
    d.mark_user_activity(0.0)
    assert d.should_probe(100.0) is True


def test_cooldown_blocks_after_probe():
    d = DMN(idle_threshold_seconds=60, probe_cooldown_seconds=120)
    d.mark_user_activity(0.0)
    assert d.should_probe(100.0) is True
    d.mark_probe_emitted(100.0)
    assert d.should_probe(150.0) is False  # within cooldown 120s
    assert d.should_probe(230.0) is True   # past 100+120


def test_user_activity_resets_idle():
    d = DMN(idle_threshold_seconds=60, probe_cooldown_seconds=0)
    d.mark_user_activity(0.0)
    assert d.should_probe(100.0) is True
    d.mark_user_activity(100.0)
    assert d.should_probe(150.0) is False  # only 50s since last activity


def test_probe_count_increments():
    d = DMN()
    assert d.probe_count == 0
    d.mark_probe_emitted(10.0)
    d.mark_probe_emitted(20.0)
    assert d.probe_count == 2


def test_to_dict_snapshot():
    d = DMN(idle_threshold_seconds=300, probe_cooldown_seconds=600)
    d.mark_user_activity(50.0)
    d.mark_probe_emitted(100.0)
    snap = d.to_dict()
    assert snap["idle_threshold_seconds"] == 300
    assert snap["probe_cooldown_seconds"] == 600
    assert snap["last_user_event_ts"] == 50.0
    assert snap["last_probe_ts"] == 100.0
    assert snap["probe_count"] == 1
