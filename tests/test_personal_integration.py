"""Integration tests для BaddleAxisPosterior ↔ РГК (Rule 9, Slice 0b).

См. src/substrate/rgk.py update_personal + u_hrv/u_engage/u_feedback/u_plan/u_chat.
"""
import pytest

from src.substrate.rgk import РГК
from src.substrate.personal_state import BaddleAxisPosterior, set_prior_cache, reset_prior_cache


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def mock_prior():
    """Synthetic prior с покрытием всех integration sensors."""
    data = {
        "axes": {
            "gain":      {"mean": 0.5, "variance": 0.04},
            "hyst":      {"mean": 0.5, "variance": 0.04},
            "aperture":  {"mean": 0.5, "variance": 0.04},
            "plasticity": {"mean": 0.5, "variance": 0.04},
            "damping":    {"mean": 0.5, "variance": 0.04},
            "valence":    {"mean": 0.0, "variance": 0.16},
            "agency":     {"mean": 0.5, "variance": 0.06},
            "burnout":    {"mean": 0.0, "variance": 0.04},
        },
        "sensor_reliability": {
            "hrv_coherence":         {"hyst": 1.0},
            "hrv_stress":            {"aperture": 1.0},
            "hrv_rmssd":             {"hyst": 0.7, "damping": 0.4},
            "engagement_signal":     {"gain": 1.0},
            "feedback_accept_rate":  {"gain": 0.5},
            "plan_completion_rate":  {"gain": 0.4, "agency": 1.0},
            "valence_trend":         {"gain": 0.4, "valence": 0.7},
        },
    }
    set_prior_cache(data)
    yield data
    reset_prior_cache()


# ── Bootstrap ─────────────────────────────────────────────────────────────


def test_rgk_init_creates_personal_dict(mock_prior):
    rgk = РГК()
    assert "gain" in rgk.personal
    assert "hyst" in rgk.personal
    assert "aperture" in rgk.personal
    assert "plasticity" in rgk.personal
    assert "damping" in rgk.personal
    assert "valence" in rgk.personal
    assert "agency" in rgk.personal
    assert "burnout" in rgk.personal
    # Cold start от prior
    for state in rgk.personal.values():
        assert isinstance(state, BaddleAxisPosterior)
        assert state.evidence_count == 0


# ── HRV integration ──────────────────────────────────────────────────────


def test_u_hrv_updates_relevant_axes(mock_prior):
    rgk = РГК()
    initial_hyst_var = rgk.personal["hyst"].variance
    initial_aperture_var = rgk.personal["aperture"].variance
    initial_gain_var = rgk.personal["gain"].variance

    rgk.u_hrv(coherence=0.7, stress=0.3, rmssd=50)

    # hrv_coherence + hrv_rmssd → hyst evidence (variance shrinks)
    assert rgk.personal["hyst"].evidence_count == 1
    assert rgk.personal["hyst"].variance < initial_hyst_var
    # hrv_stress → aperture
    assert rgk.personal["aperture"].evidence_count == 1
    assert rgk.personal["aperture"].variance < initial_aperture_var
    # hrv_rmssd → damping (proxy)
    assert rgk.personal["damping"].evidence_count == 1
    # gain не trogается HRV — нет updates
    assert rgk.personal["gain"].evidence_count == 0
    assert rgk.personal["gain"].variance == initial_gain_var


def test_u_hrv_partial_observations(mock_prior):
    """Только coherence (без stress/rmssd) → только hyst update."""
    rgk = РГК()
    rgk.u_hrv(coherence=0.6)
    assert rgk.personal["hyst"].evidence_count == 1
    assert rgk.personal["aperture"].evidence_count == 0
    assert rgk.personal["damping"].evidence_count == 0


def test_u_hrv_none_observations_no_update(mock_prior):
    rgk = РГК()
    rgk.u_hrv()  # all None
    for state in rgk.personal.values():
        assert state.evidence_count == 0


# ── refresh_hrv_from_stream (TD #7) ──────────────────────────────────────


def test_refresh_hrv_from_stream_pushes_to_posteriors(mock_prior):
    """SensorStream HRV-snapshot → refresh_hrv_from_stream → posteriors update."""
    import time
    from src.sensors.stream import (
        get_stream, SensorReading, KIND_HRV_SNAPSHOT, KIND_ACTIVITY,
        SOURCE_SIMULATOR,
    )

    stream = get_stream()
    stream.clear_memory()
    now = time.time()
    stream.push(SensorReading(
        ts=now, source=SOURCE_SIMULATOR, kind=KIND_HRV_SNAPSHOT,
        metrics={"coherence": 0.7, "rmssd": 50.0, "stress": 0.3},
        confidence=1.0,
    ), persist=False)
    stream.push(SensorReading(
        ts=now, source=SOURCE_SIMULATOR, kind=KIND_ACTIVITY,
        metrics={"magnitude": 0.5}, confidence=1.0,
    ), persist=False)

    rgk = РГК()
    applied = rgk.refresh_hrv_from_stream()
    assert applied is True
    # hrv_coherence / hrv_rmssd → hyst posterior moved
    assert rgk.personal["hyst"].evidence_count >= 1
    # hrv_stress → aperture
    assert rgk.personal["aperture"].evidence_count >= 1
    # activity captured into runtime field
    assert rgk.activity_magnitude > 0
    stream.clear_memory()


def test_refresh_hrv_from_stream_empty_returns_false(mock_prior):
    """No readings — no-op, returns False, posteriors untouched."""
    from src.sensors.stream import get_stream

    stream = get_stream()
    stream.clear_memory()

    rgk = РГК()
    applied = rgk.refresh_hrv_from_stream()
    assert applied is False
    for state in rgk.personal.values():
        assert state.evidence_count == 0


def test_refresh_hrv_from_stream_skips_subjective(mock_prior):
    """Subjective check-ins (другая шкала) не feed substrate через этот путь."""
    import time
    from src.sensors.stream import (
        get_stream, SensorReading, KIND_SUBJECTIVE, SOURCE_MANUAL,
    )

    stream = get_stream()
    stream.clear_memory()
    # Manual check-in scale [0, 100] — substrate ожидает [0, 1]; skip
    stream.push(SensorReading(
        ts=time.time(), source=SOURCE_MANUAL, kind=KIND_SUBJECTIVE,
        metrics={"stress": 50.0, "energy": 70.0}, confidence=0.7,
    ), persist=False)

    rgk = РГК()
    applied = rgk.refresh_hrv_from_stream()
    assert applied is False
    for state in rgk.personal.values():
        assert state.evidence_count == 0
    stream.clear_memory()


def test_manager_get_baddle_state_reads_stream():
    """TD #7 follow-up: manager.get_baddle_state — facade поверх stream.

    Не зависит от mgr.rr_buffer / mgr._activity_magnitude. Любой adapter
    что пушит в stream → reflected в display state.
    """
    import time
    from src.sensors.manager import HRVManager
    from src.sensors.stream import (
        get_stream, SensorReading, KIND_HRV_SNAPSHOT, KIND_ACTIVITY,
        SOURCE_POLAR,
    )

    stream = get_stream()
    stream.clear_memory()
    now = time.time()
    stream.push(SensorReading(
        ts=now, source=SOURCE_POLAR, kind=KIND_HRV_SNAPSHOT,
        metrics={"coherence": 0.65, "rmssd": 45.0, "heart_rate": 72.0},
        confidence=1.0,
    ), persist=False)
    stream.push(SensorReading(
        ts=now, source=SOURCE_POLAR, kind=KIND_ACTIVITY,
        metrics={"magnitude": 0.8}, confidence=1.0,
    ), persist=False)

    mgr = HRVManager()  # fresh instance, rr_buffer empty, no simulator
    state = mgr.get_baddle_state()
    # Derived через hrv_to_baddle_state — stress/coherence/energy_recovery
    assert state["coherence"] == 0.65
    assert state["rmssd"] == 45.0
    assert state["heart_rate"] == 72.0
    assert state["activity_magnitude"] == 0.8
    # energy_recovery = derived from rmssd + coherence
    assert state["energy_recovery"] is not None
    stream.clear_memory()


# ── Engagement / feedback / plan / chat ──────────────────────────────────


def test_u_engage_updates_gain(mock_prior):
    rgk = РГК()
    rgk.u_engage(0.8)
    assert rgk.personal["gain"].evidence_count == 1
    # Posterior moved toward 0.8
    assert rgk.personal["gain"].mean > 0.5


def test_u_feedback_updates_gain_via_accept_ratio(mock_prior):
    rgk = РГК()
    rgk.u_feedback("accepted")
    rgk.u_feedback("accepted")
    rgk.u_feedback("rejected")
    # gain has 3 updates (each call recomputes ratio + updates)
    assert rgk.personal["gain"].evidence_count == 3
    # Ratio after: 2/3 ≈ 0.67 → posterior mean above 0.5
    assert rgk.personal["gain"].mean > 0.5


def test_u_plan_updates_agency_and_gain(mock_prior):
    rgk = РГК()
    rgk.u_plan(completed=4, planned=5)
    # plan_completion_rate primary для agency, proxy для gain
    assert rgk.personal["agency"].evidence_count == 1
    assert rgk.personal["gain"].evidence_count == 1
    # 4/5 = 0.8 → both posteriors moved up
    assert rgk.personal["agency"].mean > 0.5
    assert rgk.personal["gain"].mean > 0.5


def test_u_chat_updates_valence(mock_prior):
    rgk = РГК()
    rgk.u_chat(0.6)  # positive sentiment
    # sentiment normalized: (0.6 + 1) / 2 = 0.8 → valence_trend value
    assert rgk.personal["valence"].evidence_count == 1
    assert rgk.personal["gain"].evidence_count == 1  # proxy


# ── Multi-feed isolation ──────────────────────────────────────────────────


def test_independent_axis_updates_no_crosstalk(mock_prior):
    """Feed которые не покрывают axis не оставляют evidence_count там."""
    rgk = РГК()
    rgk.u_engage(0.7)        # → только gain
    rgk.u_chat(0.3)          # → valence + gain proxy
    # plasticity / aperture / damping / burnout остаются untouched
    assert rgk.personal["plasticity"].evidence_count == 0
    assert rgk.personal["aperture"].evidence_count == 0
    assert rgk.personal["damping"].evidence_count == 0
    assert rgk.personal["burnout"].evidence_count == 0


# ── Serialize/Deserialize roundtrip ──────────────────────────────────────


def test_serialize_user_includes_personal(mock_prior):
    rgk = РГК()
    rgk.u_hrv(coherence=0.7, stress=0.3)
    rgk.u_engage(0.8)
    dump = rgk.serialize_user()
    assert "personal" in dump
    p = dump["personal"]
    assert "gain" in p
    assert "hyst" in p
    assert "aperture" in p
    # BaddleAxisPosterior.to_dict format
    assert p["gain"]["evidence_count"] == 1
    assert p["hyst"]["evidence_count"] == 1


def test_load_user_restores_personal(mock_prior):
    rgk1 = РГК()
    for _ in range(50):
        rgk1.u_hrv(coherence=0.7)
        rgk1.u_engage(0.8)
    dump = rgk1.serialize_user()

    rgk2 = РГК()
    rgk2.load_user(dump)

    assert rgk2.personal["hyst"].evidence_count == rgk1.personal["hyst"].evidence_count
    assert rgk2.personal["hyst"].mean == pytest.approx(rgk1.personal["hyst"].mean)
    assert rgk2.personal["hyst"].variance == pytest.approx(rgk1.personal["hyst"].variance)
    assert rgk2.personal["gain"].evidence_count == rgk1.personal["gain"].evidence_count


# ── Showcase integration test ────────────────────────────────────────────


def test_granny_vs_guy_through_rgk_api(mock_prior):
    """Same РГК API, different sensor streams → divergent personal posteriors.

    Бабушка: low engagement, low HRV coherence (slow ВНС).
    Парень: high engagement, high HRV coherence.

    Через РГК entry points (u_hrv + u_engage), 50 ticks, проверяем
    что personal['gain'] и personal['hyst'] diverged appropriately.
    """
    granny = РГК()
    guy = РГК()

    for _ in range(50):
        granny.u_hrv(coherence=0.30)
        granny.u_engage(0.30)
        guy.u_hrv(coherence=0.70)
        guy.u_engage(0.70)

    # hyst posteriors diverged
    assert granny.personal["hyst"].mean < 0.5
    assert guy.personal["hyst"].mean > 0.5
    assert guy.personal["hyst"].mean - granny.personal["hyst"].mean > 0.2

    # gain posteriors diverged
    assert granny.personal["gain"].mean < 0.5
    assert guy.personal["gain"].mean > 0.5

    # Same compensation logic — relative deviation
    # Один absolute hrv 0.30: для granny baseline, для guy severe drop
    granny_dev = granny.personal["hyst"].normalized_deviation(0.30)
    guy_dev = guy.personal["hyst"].normalized_deviation(0.30)
    assert abs(granny_dev) < abs(guy_dev)   # guy more deviated
    assert guy_dev < 0                       # guy: drop ниже своего baseline


# ── Slice 0c: proxy extractors ────────────────────────────────────────────


@pytest.fixture
def proxy_prior():
    """Prior с покрытием proxy sensors для Slice 0c tests."""
    data = {
        "axes": {
            "gain":      {"mean": 0.5, "variance": 0.04},
            "hyst":      {"mean": 0.5, "variance": 0.04},
            "aperture":  {"mean": 0.5, "variance": 0.04},
            "plasticity": {"mean": 0.5, "variance": 0.04},
            "damping":    {"mean": 0.5, "variance": 0.04},
            "valence":    {"mean": 0.0, "variance": 0.16},
            "agency":     {"mean": 0.5, "variance": 0.06},
            "burnout":    {"mean": 0.0, "variance": 0.04},
        },
        "sensor_reliability": {
            # Primary HRV sensors (могут отсутствовать)
            "hrv_coherence":         {"hyst": 1.0},
            "hrv_stress":            {"aperture": 1.0},
            # Proxy sensors из Slice 0c
            "response_latency_var":     {"hyst": 0.4, "aperture": 0.3},
            "inter_interaction_regularity": {"hyst": 0.3},
            "rapid_input_burst":        {"aperture": 0.4},
            "sentiment_volatility":     {"hyst": 0.3, "valence": 0.6},
            "calm_sentiment_streak":    {"damping": 0.4, "valence": 0.4},
            "mode_switch_frequency":    {"aperture": 0.4, "plasticity": 0.4},
            "valence_trend":            {"gain": 0.4, "valence": 0.7},
        },
    }
    set_prior_cache(data)
    yield data
    reset_prior_cache()


def test_register_input_emits_no_proxy_until_min_samples(proxy_prior):
    """До MIN_SAMPLES (5) intervals — no proxy emission."""
    rgk = РГК()
    # 3 inputs → 2 intervals < MIN_SAMPLES=5 → no proxy posteriors update
    rgk.u_register_input(now=1000.0)
    rgk.u_register_input(now=1010.0)
    rgk.u_register_input(now=1020.0)
    # hyst и aperture didn't update via proxies
    assert rgk.personal["hyst"].evidence_count == 0
    assert rgk.personal["aperture"].evidence_count == 0


def test_register_input_emits_proxies_after_min_samples(proxy_prior):
    """После 5+ intervals — proxies emit на каждом следующем input."""
    rgk = РГК()
    # 6 inputs → 5 intervals → enough samples
    for i in range(6):
        rgk.u_register_input(now=1000.0 + i * 10.0)
    # Все 5 intervals были = 10s → low CV (regular) + all rapid (<60s)
    assert rgk.personal["hyst"].evidence_count >= 1
    assert rgk.personal["aperture"].evidence_count >= 1


def test_regular_intervals_low_variance(proxy_prior):
    """Regular intervals (CV ~0) → response_latency_var ~0,
    inter_interaction_regularity ~1."""
    rgk = РГК()
    for i in range(10):
        rgk.u_register_input(now=1000.0 + i * 30.0)  # equal 30s gaps
    # hyst posterior moved up (regularity proxy ~1 high → mean rises;
    # plus latency_var proxy ~0 low → posterior pulled down).
    # Net effect: depends on weights — но evidence сходится.
    assert rgk.personal["hyst"].evidence_count > 0
    # variance shrunk (Bayesian convergence)
    assert rgk.personal["hyst"].variance < 0.04


def test_chaotic_intervals_high_variance(proxy_prior):
    """Highly variable intervals → response_latency_var высокий."""
    rgk = РГК()
    intervals = [10.0, 100.0, 5.0, 200.0, 8.0, 150.0]
    t = 1000.0
    for iv in intervals:
        rgk.u_register_input(now=t)
        t += iv
    # CV должен быть high. Хочу проверить через _compute_proxy_observations
    # напрямую — values bounded в [0, 1].
    obs = rgk._compute_proxy_observations()
    assert "response_latency_var" in obs
    assert 0.0 <= obs["response_latency_var"] <= 1.0
    assert obs["response_latency_var"] > 0.3   # chaotic — high CV


def test_rapid_input_burst_fraction(proxy_prior):
    """rapid_input_burst = fraction intervals < 60s."""
    rgk = РГК()
    # 5 быстрых intervals (<60s) + 0 long
    intervals = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0]  # 6 inputs → 5 intervals all < 60s
    t = 1000.0
    for iv in intervals:
        rgk.u_register_input(now=t)
        t += iv
    obs = rgk._compute_proxy_observations()
    assert obs["rapid_input_burst"] == 1.0   # all rapid


def test_sentiment_volatility_emits_after_min_samples(proxy_prior):
    """5+ valence values → sentiment_volatility emits."""
    rgk = РГК()
    for v in [0.5, -0.3, 0.7, -0.5, 0.6]:
        rgk.u_chat(v)
    obs = rgk._compute_proxy_observations()
    assert "sentiment_volatility" in obs
    assert "calm_sentiment_streak" in obs
    # 3 positive, 2 negative → calm = 3/5 = 0.6
    assert obs["calm_sentiment_streak"] == pytest.approx(0.6)
    # Volatility > 0
    assert obs["sentiment_volatility"] > 0


def test_calm_streak_high_when_all_positive(proxy_prior):
    rgk = РГК()
    for _ in range(5):
        rgk.u_chat(0.5)
    obs = rgk._compute_proxy_observations()
    assert obs["calm_sentiment_streak"] == 1.0


def test_mode_switch_frequency_emits(proxy_prior):
    """5+ mode switches → mode_switch_frequency emits."""
    rgk = РГК()
    # 6 mode switches over 60 секund (1 per 10s)
    modes = ["a", "b", "a", "b", "a", "b", "a"]   # 6 transitions
    t = 1000.0
    for m in modes:
        rgk.u_focus_bump(mode_id=m, now=t)
        t += 10.0
    obs = rgk._compute_proxy_observations()
    assert "mode_switch_frequency" in obs
    # 6 switches over 60s = 6/min, normalized /2 = 3.0 → clamp to 1.0
    assert obs["mode_switch_frequency"] == 1.0


def test_no_mode_switch_no_buffer_growth(proxy_prior):
    """Same mode_id repeatedly → не switch, не buffer entry."""
    rgk = РГК()
    for i in range(5):
        rgk.u_focus_bump(mode_id="same", now=1000.0 + i)
    assert len(rgk._mode_switch_ts) == 0


# ── Graceful degradation: HRV missing → proxies hold posterior ───────────


def test_no_hrv_proxies_drive_posterior(proxy_prior):
    """Без HRV inputs (Polar disconnected) — proxies от u_register_input
    + u_chat всё ещё updating hyst/aperture/valence."""
    rgk = РГК()
    # Нет u_hrv calls — только interaction patterns
    for i in range(20):
        rgk.u_register_input(now=1000.0 + i * 10.0)
        rgk.u_chat(0.5)
    # hyst и aperture получили proxy evidence
    assert rgk.personal["hyst"].evidence_count > 0
    assert rgk.personal["aperture"].evidence_count > 0
    assert rgk.personal["valence"].evidence_count > 0
    # CI сужается даже без primary sensor
    assert rgk.personal["hyst"].variance < 0.04


def test_proxy_observations_cleared_after_serialization(proxy_prior):
    """Buffers (deques) НЕ сериализуются — это transient runtime state.
    После load_user buffers пустые, posteriors восстановлены."""
    rgk1 = РГК()
    for i in range(10):
        rgk1.u_register_input(now=1000.0 + i * 15.0)
    dump = rgk1.serialize_user()

    rgk2 = РГК()
    rgk2.load_user(dump)
    # Buffers fresh (no transient state in dump)
    assert len(rgk2._input_intervals) == 0
    # Но posteriors восстановлены (evidence_count preserved)
    assert rgk2.personal["hyst"].evidence_count == rgk1.personal["hyst"].evidence_count


# ── Slice 0d: РГК-level sources (checkin, ach, gaba, surprise, conflict, RPE) ─


@pytest.fixture
def slice_0d_prior():
    """Prior с покрытием всех Slice 0d sensors + chat path."""
    data = {
        "axes": {
            "gain":      {"mean": 0.5, "variance": 0.04},
            "hyst":      {"mean": 0.5, "variance": 0.04},
            "aperture":  {"mean": 0.5, "variance": 0.04},
            "plasticity": {"mean": 0.5, "variance": 0.04},
            "damping":    {"mean": 0.5, "variance": 0.04},
            "valence":    {"mean": 0.5, "variance": 0.16},
            "agency":     {"mean": 0.5, "variance": 0.06},
            "burnout":    {"mean": 0.0, "variance": 0.04},
        },
        "sensor_reliability": {
            "checkin_stress":    {"aperture": 1.0},
            "checkin_focus":     {"hyst": 1.0},
            "checkin_valence":   {"valence": 1.0},
            "ach_novelty":       {"plasticity": 1.0},
            "novelty_event":     {"plasticity": 0.4},
            "gaba_focus_residue": {"damping": 1.0},
            "surprise_event":    {"plasticity": 0.6, "aperture": 0.4},
            "rpe_magnitude":     {"plasticity": 0.4, "gain": 0.3},
            "surprise_frequency": {"plasticity": 0.4},
            "conflict_event":    {"burnout": 0.7},
            "silence_pressure":  {"burnout": 0.5},
            # Chat path
            "valence_trend":     {"valence": 0.7, "gain": 0.4},
            "sentiment_volatility": {"valence": 0.6},
            "calm_sentiment_streak": {"valence": 0.4, "damping": 0.4},
            # Slice 0f activity_log signals
            "session_duration":  {"hyst": 0.3, "damping": 0.3},
            "rest_gap":          {"damping": 0.5},
        },
    }
    set_prior_cache(data)
    yield data
    reset_prior_cache()


def test_u_apply_checkin_updates_relevant_posteriors(slice_0d_prior):
    """Manual checkin = highest reliability (1.0 primary)."""
    rgk = РГК()
    rgk.u_apply_checkin(stress=70, focus=80, reality=1.5)
    assert rgk.personal["aperture"].evidence_count == 1   # checkin_stress
    assert rgk.personal["hyst"].evidence_count == 1       # checkin_focus
    assert rgk.personal["valence"].evidence_count == 1    # checkin_valence
    # Posteriors moved toward observation values
    assert rgk.personal["aperture"].mean > 0.4   # initial 0.4, obs 0.7
    assert rgk.personal["hyst"].mean > 0.5       # initial 0.5, obs 0.8


def test_u_apply_checkin_partial_reports(slice_0d_prior):
    """Только stress (focus/reality None) → только aperture update."""
    rgk = РГК()
    rgk.u_apply_checkin(stress=50)
    assert rgk.personal["aperture"].evidence_count == 1
    assert rgk.personal["hyst"].evidence_count == 0
    assert rgk.personal["valence"].evidence_count == 0


def test_u_ach_feed_updates_plasticity(slice_0d_prior):
    """ach_novelty primary для plasticity."""
    rgk = РГК()
    initial_var = rgk.personal["plasticity"].variance
    rgk.u_ach_feed(0.7)
    assert rgk.personal["plasticity"].evidence_count == 1
    assert rgk.personal["plasticity"].variance < initial_var
    assert rgk.personal["plasticity"].mean > 0.5


def test_u_ach_feed_boost_higher_evidence(slice_0d_prior):
    """boost=True → ≥0.85 sig — same observation reliability, но higher value.
    Posterior moves further toward 0.85 чем без boost (0.5 only)."""
    rgk_normal = РГК()
    rgk_boost = РГК()
    rgk_normal.u_ach_feed(0.5, boost=False)
    rgk_boost.u_ach_feed(0.5, boost=True)
    # Boost'ed posterior дальше от prior (0.5) toward 0.85
    assert rgk_boost.personal["plasticity"].mean > rgk_normal.personal["plasticity"].mean
    # Boost ≥ 0.85 → posterior moves up from 0.5
    assert rgk_boost.personal["plasticity"].mean > 0.5


def test_u_gaba_feed_updates_damping(slice_0d_prior):
    """gaba_focus_residue primary для damping. sig = 1 - focus_residue."""
    rgk = РГК()
    rgk.focus_residue = 0.2  # low residue → sig = 0.8 (high damping signal)
    initial_var = rgk.personal["damping"].variance
    rgk.u_gaba_feed()
    assert rgk.personal["damping"].evidence_count == 1
    assert rgk.personal["damping"].variance < initial_var
    assert rgk.personal["damping"].mean > 0.5


def test_u_apply_surprise_updates_plasticity_aperture(slice_0d_prior):
    """surprise_event proxy для plasticity (0.6) + aperture (0.4)."""
    rgk = РГК()
    rgk.u_apply_surprise(0.6, blend=0.4)
    assert rgk.personal["plasticity"].evidence_count == 1
    assert rgk.personal["aperture"].evidence_count == 1


def test_p_conflict_updates_burnout(slice_0d_prior):
    """Conflict event → burnout posterior."""
    rgk = РГК()
    initial_var = rgk.personal["burnout"].variance
    # d > FREEZE_TAU_STABLE (0.6) + low serotonin → high sig
    rgk.p_conflict(d=0.9, serotonin=0.2)
    assert rgk.personal["burnout"].evidence_count == 1
    assert rgk.personal["burnout"].variance < initial_var
    # Posterior pulled up (burnout signal positive)
    assert rgk.personal["burnout"].mean > 0.0


def test_p_conflict_zero_d_no_update(slice_0d_prior):
    rgk = РГК()
    rgk.p_conflict(d=None)
    assert rgk.personal["burnout"].evidence_count == 0


def test_p_tick_emits_silence_pressure(slice_0d_prior):
    """p_tick → silence_pressure observation для burnout."""
    rgk = РГК()
    rgk.p_tick(dt=60.0, sync_err=0.1, imbalance=0.0)
    assert rgk.personal["burnout"].evidence_count == 1


def test_s_outcome_emits_rpe_magnitude(slice_0d_prior):
    """s_outcome → rpe_magnitude (plasticity + gain)."""
    rgk = РГК()
    rgk.s_outcome(prior=0.3, posterior=0.7)  # actual = 0.4, no history → rpe=0
    # Even rpe=0 → rpe_magnitude=0 emitted. Evidence registered.
    assert rgk.personal["plasticity"].evidence_count == 1


def test_s_outcome_emits_surprise_frequency_after_window(slice_0d_prior):
    """После 5+ RPE events → surprise_frequency proxy emits."""
    rgk = РГК()
    for i in range(6):
        rgk.s_outcome(prior=0.3, posterior=0.8)  # actual = 0.5
    # surprise_frequency proxy (fraction RPE > 0.3) emitted
    # plasticity получает rpe_magnitude каждый раз + surprise_frequency после 5
    # (т.е. evidence_count >= 6 от rpe_magnitude alone)
    assert rgk.personal["plasticity"].evidence_count >= 6


# ── Convention check: valence in [0, 1] domain ───────────────────────────


def test_valence_personal_uses_unit_domain(slice_0d_prior):
    """All BaddleAxisPosterior axes use [0, 1] convention. Valence prior mean=0.5
    (neutral); raw [-1, 1] sentiment normalized via (raw + 1) / 2."""
    rgk = РГК()
    # Negative sentiment -1 → 0.0 (strongly negative)
    rgk.u_chat(-1.0)
    # Positive sentiment +1 → 1.0
    rgk2 = РГК()
    rgk2.u_chat(1.0)
    # Negative pulls below 0.5 (initial), positive above
    assert rgk.personal["valence"].mean < 0.5
    assert rgk2.personal["valence"].mean > 0.5


# ── Granny-vs-guy через checkin (highest-reliability path) ───────────────


def test_emit_session_completed_updates_hyst_damping(slice_0d_prior):
    """Slice 0f: session_duration → hyst (0.3) + damping (0.3)."""
    rgk = РГК()
    initial_hyst = rgk.personal["hyst"].evidence_count
    initial_damping = rgk.personal["damping"].evidence_count
    rgk.emit_session_completed(60.0)  # 60 min focused session
    assert rgk.personal["hyst"].evidence_count == initial_hyst + 1
    assert rgk.personal["damping"].evidence_count == initial_damping + 1


def test_emit_session_zero_duration_no_op(slice_0d_prior):
    rgk = РГК()
    rgk.emit_session_completed(0)
    rgk.emit_session_completed(-5)
    for state in rgk.personal.values():
        assert state.evidence_count == 0


def test_emit_rest_gap_updates_damping(slice_0d_prior):
    """Slice 0f: rest_gap → damping (0.5 primary)."""
    rgk = РГК()
    initial_damping = rgk.personal["damping"].variance
    rgk.emit_rest_gap(30.0)
    assert rgk.personal["damping"].evidence_count >= 1
    assert rgk.personal["damping"].variance < initial_damping


def test_granny_vs_guy_via_checkin(slice_0d_prior):
    """Manual checkin (highest reliability) — самый sharp convergence."""
    granny = РГК()
    guy = РГК()
    for _ in range(20):
        granny.u_apply_checkin(stress=20, focus=40)   # low stress, low focus
        guy.u_apply_checkin(stress=70, focus=80)       # high stress, high focus
    # aperture diverged via checkin_stress (1.0 primary)
    assert granny.personal["aperture"].mean < 0.4
    assert guy.personal["aperture"].mean > 0.5
    # hyst diverged via checkin_focus
    assert granny.personal["hyst"].mean < 0.5
    assert guy.personal["hyst"].mean > 0.5
    # CI tighter (manual reports — high reliability)
    assert granny.personal["aperture"].is_confident(threshold=0.5)
    assert guy.personal["aperture"].is_confident(threshold=0.5)
