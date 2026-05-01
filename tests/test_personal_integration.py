"""Integration tests для PersonalState ↔ РГК (Rule 9, Slice 0b).

См. src/substrate/rgk.py update_personal + u_hrv/u_engage/u_feedback/u_plan/u_chat.
"""
import pytest

from src.substrate.rgk import РГК
from src.substrate.personal_state import PersonalState, set_prior_cache, reset_prior_cache


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def mock_prior():
    """Synthetic prior с покрытием всех integration sensors."""
    data = {
        "axes": {
            "gain":      {"mean": 0.5, "variance": 0.04},
            "hyst":      {"mean": 0.5, "variance": 0.04},
            "aperture":  {"mean": 0.4, "variance": 0.04},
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
        assert isinstance(state, PersonalState)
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
    # PersonalState.to_dict format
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


def test_load_user_legacy_dump_keeps_priors(mock_prior):
    """Legacy dump без 'personal' key → personal остаётся cold-start prior."""
    rgk = РГК()
    legacy_dump = {
        "dopamine_gain": 0.6,
        "serotonin_hysteresis": 0.5,
        # no "personal" key
    }
    rgk.load_user(legacy_dump)
    # Все posteriors остались на prior — evidence_count=0
    for state in rgk.personal.values():
        assert state.evidence_count == 0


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
