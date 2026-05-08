"""TD #5 — adaptive RMSSD baseline тесты.

Verify что:
- rmssd_baseline EMA seeds на first observation, accumulates over time
- hrv_to_baddle_state использует personal baseline вместо hardcoded 80ms
- Athlete (60ms baseline) vs elderly (30ms): same RMSSD reading дает
  different stress/recovery interpretations
- serialize_user / load_user round-trip preserves baseline
- Old saves без поля fail loud (Rule 10: no backward compat)
"""
from __future__ import annotations

import pytest

from src.substrate.rgk import РГК
from src.sensors.metrics import hrv_to_baddle_state


@pytest.fixture
def rgk():
    return РГК()


# ── Baseline EMA basics ──────────────────────────────────────────────────────


def test_rmssd_baseline_unseeded_initially(rgk):
    """Fresh РГК — rmssd_baseline existing но _seeded=False."""
    assert hasattr(rgk, "rmssd_baseline")
    assert rgk.rmssd_baseline._seeded is False
    assert rgk.rmssd_baseline.value == 80.0  # init value


def test_rmssd_baseline_seeds_on_first_observation(rgk):
    """First u_hrv с rmssd → baseline._seeded=True, value=observation."""
    rgk.u_hrv(rmssd=45.0, coherence=0.6)
    assert rgk.rmssd_baseline._seeded is True
    # Seed на first → value становится observation (seed_on_first=True)
    assert rgk.rmssd_baseline.value == pytest.approx(45.0, abs=0.01)


def test_rmssd_baseline_drifts_toward_typical(rgk):
    """Многократные observations EMA-аверaging — baseline ~ mean."""
    # 50 observations среднее ~40ms (~elderly baseline)
    for _ in range(50):
        rgk.u_hrv(rmssd=40.0, coherence=0.5)
    # HRV_BASELINE decay 0.99 — slow accumulation, после 50 ticks
    # baseline должен сойтись близко к 40
    assert 38.0 < rgk.rmssd_baseline.value < 42.0


# ── Stress derivation использует adaptive baseline ──────────────────────────


def test_stress_with_default_baseline():
    """Без RGK context (baseline_ms=80 fallback) — stress = 1 - rmssd/80."""
    state = hrv_to_baddle_state({"rmssd": 40.0, "coherence": 0.5},
                                  baseline_ms=80.0)
    # 40/80 = 0.5 → stress = 0.5
    assert state["stress"] == pytest.approx(0.5, abs=0.01)
    assert state["baseline_ms"] == 80.0


def test_stress_athlete_vs_elderly_baseline():
    """Same RMSSD reading 30ms — для athlete (baseline 60) vs elderly (30):
    athlete reads stress = 0.5 (50% drop from norm); elderly reads stress = 0.0
    (at norm). Это и есть TD #5 motivation."""
    rmssd_observed = 30.0
    metrics = {"rmssd": rmssd_observed, "coherence": 0.5}

    athlete_state = hrv_to_baddle_state(metrics, baseline_ms=60.0)
    elderly_state = hrv_to_baddle_state(metrics, baseline_ms=30.0)

    # Athlete: 30/60 = 0.5 → stress 0.5 (norm drop)
    assert athlete_state["stress"] == pytest.approx(0.5, abs=0.01)
    # Elderly: 30/30 = 1.0 → stress 0.0 (at baseline)
    assert elderly_state["stress"] == pytest.approx(0.0, abs=0.01)


def test_energy_recovery_scales_with_baseline():
    """Recovery score scales relative к baseline. Same RMSSD interpreted
    differently across user populations."""
    rmssd = 40.0
    metrics = {"rmssd": rmssd, "coherence": 0.5}

    # Athlete baseline 60: 40 below personal norm → recovery moderate
    athlete = hrv_to_baddle_state(metrics, baseline_ms=60.0)
    # Elderly baseline 30: 40 above personal norm → recovery max
    elderly = hrv_to_baddle_state(metrics, baseline_ms=30.0)

    # Athlete recovery < Elderly recovery (тот же abs RMSSD relatively
    # different significance)
    assert athlete["energy_recovery"] < elderly["energy_recovery"]


# ── RGK lookup integration ──────────────────────────────────────────────────


def test_hrv_to_baddle_state_uses_rgk_baseline_when_seeded(monkeypatch):
    """Если RGK rmssd_baseline seeded — функция читает оттуда без явного
    baseline_ms param."""
    fake_rgk = РГК()
    fake_rgk.rmssd_baseline.feed(60.0)  # seed athlete-like baseline

    monkeypatch.setattr(
        "src.substrate.rgk.get_global_rgk", lambda: fake_rgk,
    )
    state = hrv_to_baddle_state({"rmssd": 30.0, "coherence": 0.5})
    # Should use baseline 60 from RGK → stress = 1 - 30/60 = 0.5
    assert state["baseline_ms"] == pytest.approx(60.0, abs=0.5)
    assert state["stress"] == pytest.approx(0.5, abs=0.05)


def test_hrv_to_baddle_state_falls_back_when_unseeded(monkeypatch):
    """Если RGK baseline ещё не seeded — fallback 80ms."""
    fresh_rgk = РГК()
    assert fresh_rgk.rmssd_baseline._seeded is False
    monkeypatch.setattr(
        "src.substrate.rgk.get_global_rgk", lambda: fresh_rgk,
    )
    state = hrv_to_baddle_state({"rmssd": 40.0, "coherence": 0.5})
    assert state["baseline_ms"] == 80.0


# ── Persistence ──────────────────────────────────────────────────────────────


def test_serialize_user_includes_rmssd_baseline(rgk):
    """serialize_user output exposes rmssd_baseline_ms field."""
    rgk.u_hrv(rmssd=45.0, coherence=0.5)
    snapshot = rgk.serialize_user()
    assert "rmssd_baseline_ms" in snapshot
    assert snapshot["rmssd_baseline_ms"] == pytest.approx(45.0, abs=0.5)


def test_serialize_user_baseline_none_when_unseeded(rgk):
    """Без observations — rmssd_baseline_ms == None в snapshot."""
    snapshot = rgk.serialize_user()
    assert snapshot["rmssd_baseline_ms"] is None


def test_load_user_restores_rmssd_baseline(rgk):
    """Round-trip: serialize → load preserves baseline EMA value + seeded."""
    rgk.u_hrv(rmssd=55.0, coherence=0.7)
    snapshot = rgk.serialize_user()

    rgk2 = РГК()
    rgk2.load_user(snapshot)
    assert rgk2.rmssd_baseline._seeded is True
    assert rgk2.rmssd_baseline.value == pytest.approx(55.0, abs=0.5)


def test_load_user_strict_break_on_missing_field(rgk):
    """Old state.json без rmssd_baseline_ms → KeyError (Rule 10 strict)."""
    snapshot = rgk.serialize_user()
    del snapshot["rmssd_baseline_ms"]
    rgk2 = РГК()
    with pytest.raises(KeyError):
        rgk2.load_user(snapshot)


# ── Substrate posterior consistency ──────────────────────────────────────────


def test_personal_aperture_uses_adaptive_baseline_for_obs(rgk):
    """obs['hrv_rmssd'] feed personal posterior использует личный baseline
    для нормализации, не fixed 80ms."""
    # Athlete: baseline 60ms, current reading 30ms = significant drop
    for _ in range(20):
        rgk.u_hrv(rmssd=60.0, coherence=0.7)  # build athlete baseline

    aperture_before = rgk.user.aperture.value
    # Single low reading
    rgk.u_hrv(rmssd=30.0, coherence=0.4)
    aperture_after = rgk.user.aperture.value
    # Aperture (NE / stress proxy) должен сдвинуться — drop relative
    # к personal baseline регистрируется как surprise
    assert aperture_before != aperture_after, (
        "Aperture не реагирует на personal-baseline drop — "
        "возможно ещё используется hardcoded 80ms"
    )
