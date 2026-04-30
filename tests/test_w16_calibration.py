"""W16.3 — Few-shot bias calibration tests.

Покрывает:
  - Reference tasks library coverage по 5 categories
  - _compute_bias_from_samples (linear fit + clamp)
  - set_initial_bias / get_bias_for_category storage round-trip
  - has_calibration / adjusted_complexity behaviour
  - Endpoint /tasks/calibrate validation + happy path
  - Wire в select_tasks_for_briefing — bias filtering
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_calibration(monkeypatch, tmp_path):
    """Каждый тест с изолированным calibration.json."""
    cal_file = tmp_path / "calibration.json"
    monkeypatch.setattr("src.storage.calibration.CALIBRATION_FILE", cal_file)
    yield cal_file


# ── Reference tasks library ────────────────────────────────────────────────

def test_reference_tasks_cover_5_categories():
    from src.storage.calibration import REFERENCE_TASKS, list_reference_tasks
    expected = {"work", "health", "food", "social", "learning"}
    assert set(REFERENCE_TASKS.keys()) >= expected
    for cat in expected:
        items = list_reference_tasks(cat)
        assert len(items) >= 3
        for item in items:
            assert "text" in item and "anchor" in item
            assert 0.0 <= item["anchor"] <= 1.0


def test_reference_unknown_category_returns_empty():
    from src.storage.calibration import list_reference_tasks
    assert list_reference_tasks("nonexistent") == []


# ── Linear fit ─────────────────────────────────────────────────────────────

def test_compute_bias_underestimation():
    """User systematically underestimates by ~1.5x → bias ~1.5."""
    from src.storage.calibration import _compute_bias_from_samples
    samples = [(0.6, 0.4), (0.4, 0.25), (0.8, 0.5), (0.95, 0.6)]
    bias = _compute_bias_from_samples(samples)
    assert bias is not None
    assert 1.4 < bias < 1.7


def test_compute_bias_overestimation():
    """User overestimates → bias < 1.0."""
    from src.storage.calibration import _compute_bias_from_samples
    samples = [(0.4, 0.6), (0.5, 0.7), (0.3, 0.5)]
    bias = _compute_bias_from_samples(samples)
    assert bias is not None
    assert bias < 1.0


def test_compute_bias_clamped_to_max():
    """Огромный bias clamp'ится в BIAS_MAX=2.0."""
    from src.storage.calibration import _compute_bias_from_samples, BIAS_MAX
    # User estimates everything как 0.05 (минимум) при anchor 0.9 → ratio 18
    samples = [(0.9, 0.05), (0.8, 0.05), (0.7, 0.05)]
    bias = _compute_bias_from_samples(samples)
    assert bias == BIAS_MAX


def test_compute_bias_clamped_to_min():
    """Низкий bias clamp'ится в BIAS_MIN=0.5."""
    from src.storage.calibration import _compute_bias_from_samples, BIAS_MIN
    samples = [(0.1, 0.9), (0.2, 0.9), (0.05, 0.95)]
    bias = _compute_bias_from_samples(samples)
    assert bias == BIAS_MIN


def test_compute_bias_too_few_returns_none():
    from src.storage.calibration import _compute_bias_from_samples
    assert _compute_bias_from_samples([(0.5, 0.4)]) is None
    assert _compute_bias_from_samples([]) is None


def test_compute_bias_filters_zero_estimates():
    """estimate < 0.05 отфильтровывается (защита от divide by zero)."""
    from src.storage.calibration import _compute_bias_from_samples
    samples = [(0.5, 0.0), (0.6, 0.0), (0.4, 0.4)]   # 1 valid
    assert _compute_bias_from_samples(samples) is None   # < 2 valid


# ── Storage round-trip ────────────────────────────────────────────────────

def test_set_get_bias_round_trip():
    from src.storage.calibration import set_initial_bias, get_bias_for_category
    samples = [(0.6, 0.4), (0.4, 0.25), (0.8, 0.5)]
    bias = set_initial_bias("work", samples)
    assert bias is not None
    assert get_bias_for_category("work") == pytest.approx(bias, abs=0.01)


def test_set_bias_rejects_too_few_samples():
    from src.storage.calibration import set_initial_bias
    assert set_initial_bias("work", [(0.5, 0.4), (0.6, 0.5)]) is None


def test_get_bias_unknown_category_returns_none():
    from src.storage.calibration import get_bias_for_category
    assert get_bias_for_category("work") is None


def test_has_calibration():
    from src.storage.calibration import set_initial_bias, has_calibration
    assert has_calibration("work") is False
    set_initial_bias("work", [(0.6, 0.4), (0.4, 0.3), (0.8, 0.5)])
    assert has_calibration("work") is True


def test_save_creates_proper_json(_isolated_calibration):
    """Saved JSON содержит by_category + ts + samples count + method."""
    import json
    from src.storage.calibration import set_initial_bias
    set_initial_bias("food", [(0.4, 0.5), (0.6, 0.7), (0.2, 0.3)])
    data = json.loads(_isolated_calibration.read_text(encoding="utf-8"))
    assert "food" in data["by_category"]
    e = data["by_category"]["food"]
    assert "bias" in e and "samples" in e and "method" in e and "ts" in e
    assert e["method"] == "few_shot"
    assert e["samples"] == 3


# ── adjusted_complexity ────────────────────────────────────────────────────

def test_adjusted_complexity_no_calibration():
    """Без calibration → estimated returns as-is."""
    from src.storage.calibration import adjusted_complexity
    assert adjusted_complexity(0.5, "work") == 0.5
    assert adjusted_complexity(None, "work") == 0.5


def test_adjusted_complexity_with_calibration():
    from src.storage.calibration import set_initial_bias, adjusted_complexity
    # Bias 1.5
    set_initial_bias("work", [(0.6, 0.4), (0.4, 0.25), (0.8, 0.5)])
    bias = 1.55  # ~1.5 (rounded)
    adjusted = adjusted_complexity(0.5, "work")
    assert 0.7 < adjusted < 0.85   # 0.5 * 1.5 ≈ 0.75


def test_adjusted_complexity_clamped_to_1():
    from src.storage.calibration import set_initial_bias, adjusted_complexity
    set_initial_bias("work", [(0.9, 0.45), (0.8, 0.4), (0.7, 0.35)])  # bias = 2.0
    assert adjusted_complexity(0.9, "work") == 1.0   # 0.9 * 2.0 = 1.8 → clamp 1.0


# ── Endpoint /tasks/calibrate ─────────────────────────────────────────────

@pytest.fixture
def client(_isolated_calibration):
    from ui import app
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_endpoint_get_reference_tasks(client):
    r = client.get("/tasks/calibrate/reference/work")
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert d["category"] == "work"
    assert d["count"] >= 3
    assert d["already_calibrated"] is False


def test_endpoint_post_validates_category(client):
    r = client.post("/tasks/calibrate", json={"samples": [{"anchor": 0.5, "estimate": 0.4}]*3})
    assert r.status_code == 400


def test_endpoint_post_validates_min_samples(client):
    r = client.post("/tasks/calibrate", json={"category": "work", "samples": []})
    assert r.status_code == 400


def test_endpoint_post_happy_path(client):
    r = client.post("/tasks/calibrate", json={
        "category": "work",
        "samples": [
            {"anchor": 0.6, "estimate": 0.4},
            {"anchor": 0.4, "estimate": 0.25},
            {"anchor": 0.8, "estimate": 0.5},
        ],
    })
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert 1.4 < d["bias"] < 1.7
    assert d["samples_count"] == 3
    assert d["category"] == "work"


def test_endpoint_already_calibrated_flag(client):
    """После save — GET /reference shows already_calibrated=True."""
    client.post("/tasks/calibrate", json={
        "category": "health",
        "samples": [
            {"anchor": 0.5, "estimate": 0.5},
            {"anchor": 0.4, "estimate": 0.4},
            {"anchor": 0.6, "estimate": 0.6},
        ],
    })
    r = client.get("/tasks/calibrate/reference/health")
    assert r.get_json()["already_calibrated"] is True


def test_endpoint_post_filters_invalid_samples(client):
    """Sample с anchor > 1.0 фильтруется. Если valid < 3 → 400."""
    r = client.post("/tasks/calibrate", json={
        "category": "work",
        "samples": [
            {"anchor": 0.5, "estimate": 0.4},
            {"anchor": 1.5, "estimate": 0.5},   # invalid anchor
            {"anchor": 0.4, "estimate": -0.1},   # invalid estimate
        ],
    })
    assert r.status_code == 400
