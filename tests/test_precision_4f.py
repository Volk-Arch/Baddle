"""4F stress response detection + precision_map anchors + policy variation.

Friston frame: misalignment precision weighting → 4F + syndrome signatures.
"""
import pytest

from src.substrate.precision_map import (
    ALL_ANCHORS,
    STRESS_RESPONSE_MAP,
    list_anchors,
    nearest_precision_label,
    precision_proximities,
)
from src.substrate.rgk import РГК


pytestmark = pytest.mark.usefixtures("temp_data_dir")


# ── precision_map anchors ───────────────────────────────────────────────


def test_anchors_count_4f_plus_signatures():
    anchors = list_anchors()
    f4 = [a for a in anchors if a["category"] == "4f"]
    sig = [a for a in anchors if a["category"] == "signature"]
    assert len(f4) == 4
    assert {a["key"] for a in f4} == {"fight", "flight", "freeze", "fawn"}
    sig_keys = {a["key"] for a in sig}
    # 4 базовых syndrome anchors + 2 новых (attention_fragmentation, novelty_alarm)
    assert "attention_fragmentation" in sig_keys
    assert "novelty_alarm" in sig_keys
    assert len(sig) >= 6


def test_attention_fragmentation_anchor_pulls_commitment_right():
    """High attention_fragmentation proximity → commitment scale shifts
    к 'Constant switching' (right)."""
    from src.substrate.precision_map import precision_scales
    prox = {"attention_fragmentation": 0.5, "freeze": 0.05, "sensory_lock": 0.05}
    scales = precision_scales(prox)
    commitment = next(s for s in scales if s["key"] == "commitment")
    assert commitment["position"] > 0.3
    assert commitment["dominant_side"] == "right"


def test_novelty_alarm_anchor_pulls_action_yield():
    """High novelty_alarm → action_under_stress shift к 'yield' (right).
    Reactive avoidance — а не push through."""
    from src.substrate.precision_map import precision_scales
    prox = {"novelty_alarm": 0.5, "fight": 0.05, "hyperarousal": 0.05}
    scales = precision_scales(prox)
    action = next(s for s in scales if s["key"] == "action_under_stress")
    assert action["position"] > 0.3
    assert action["dominant_side"] == "right"


def test_proximities_sum_to_one():
    p = precision_proximities(da=0.5, s=0.5, ne=0.5, ach=0.5, gaba=0.5)
    assert sum(p.values()) == pytest.approx(1.0, abs=0.01)


def test_nearest_label_returns_full_dict():
    n = nearest_precision_label(da=0.75, s=0.45, ne=0.55, ach=0.40, gaba=0.30)
    # Should match fight (DA high + low GABA pattern)
    assert n["key"] == "fight"
    assert "label" in n
    assert "advice" in n
    assert "distance" in n


def test_nearest_label_freeze_signature():
    """High GABA + low DA + low ACh → freeze."""
    n = nearest_precision_label(da=0.20, s=0.40, ne=0.30, ach=0.20, gaba=0.85)
    assert n["key"] == "freeze"


def test_nearest_label_flight_signature():
    """High NE + high ACh → flight."""
    n = nearest_precision_label(da=0.50, s=0.35, ne=0.85, ach=0.85, gaba=0.40)
    assert n["key"] == "flight"


def test_stress_response_map_complete_set():
    """All 4F labels reachable из action map."""
    labels = set(STRESS_RESPONSE_MAP.values())
    assert labels == {"fight", "flight", "freeze", "fawn"}


# ── RGK state + emit + posterior ────────────────────────────────────────


def test_rgk_emit_stress_response_accumulates():
    rgk = РГК()
    rgk.emit_stress_response("fight")
    rgk.emit_stress_response("fight")
    rgk.emit_stress_response("flight")
    assert rgk._stress_response_state == {"fight": 2, "flight": 1}


def test_rgk_emit_invalid_label_skipped():
    rgk = РГК()
    rgk.emit_stress_response("invalid")
    rgk.emit_stress_response("")
    assert rgk._stress_response_state == {}


def test_rgk_stress_response_profile_returns_prior_below_min():
    rgk = РГК()
    for _ in range(4):  # below MIN_SAMPLES=5
        rgk.emit_stress_response("fight")
    profile = rgk.stress_response_profile()
    # Prior uniform — fight not yet dominant from observation
    assert profile["fight"] == 0.25
    assert profile["flight"] == 0.25


def test_rgk_stress_response_profile_after_min():
    rgk = РГК()
    for _ in range(7):
        rgk.emit_stress_response("fight")
    rgk.emit_stress_response("flight")
    profile = rgk.stress_response_profile()
    assert profile["fight"] == pytest.approx(7 / 8)
    assert profile["flight"] == pytest.approx(1 / 8)
    assert profile["freeze"] == 0.0


def test_rgk_serialize_stress_response_roundtrip():
    rgk = РГК()
    rgk.emit_stress_response("fight")
    rgk.emit_stress_response("freeze")
    rgk.emit_stress_response("freeze")
    dump = rgk.serialize_user()
    rgk2 = РГК()
    rgk2.load_user(dump)
    assert rgk2._stress_response_state == {"fight": 1, "freeze": 2}


# ── RGK.project('precision_profile') ────────────────────────────────────


def test_project_precision_profile_shape():
    rgk = РГК()
    p = rgk.project("precision_profile")
    assert "nearest" in p
    assert "proximities" in p
    assert "precision" in p
    assert "4f_anchor_proximities" in p
    assert "4f_behavior" in p
    assert "4f_dominant" in p
    # 4F anchors sum to 1
    assert sum(p["4f_anchor_proximities"].values()) == pytest.approx(1.0, abs=0.01)


def test_project_precision_dominant_uses_behavior_after_min_samples():
    rgk = РГК()
    # Force chem state which would NOT match fight (low DA, high GABA)
    rgk.user.gain.value = 0.2
    rgk.user.damping.value = 0.9
    # But behavior accumulated as "fight"
    for _ in range(6):
        rgk.emit_stress_response("fight")
    p = rgk.project("precision_profile")
    # Behavior overrides anchor inference
    assert p["4f_dominant"] == "fight"
    assert p["behavior_samples"] >= 5


# ── Policy variation ────────────────────────────────────────────────────


def test_policy_r2_stress_base_no_rgk():
    from src.capacity.policy_router import get_policy
    p = get_policy("R2_Stress")
    assert p["tone"] == "gentle"
    assert p["suggest"] == "decompose"


def test_policy_r2_stress_variant_fight():
    from src.capacity.policy_router import get_policy
    rgk = РГК()
    for _ in range(7):
        rgk.emit_stress_response("fight")
    p = get_policy("R2_Stress", rgk=rgk)
    assert p["tone"] == "focused"
    assert p["suggest"] == "deep_work"
    # Filter / budget remain protective (base behavior)
    assert p["filter"] == "strict"
    assert p["budget_mode"] == "minimal"


def test_policy_r2_stress_variant_flight():
    from src.capacity.policy_router import get_policy
    rgk = РГК()
    for _ in range(7):
        rgk.emit_stress_response("flight")
    p = get_policy("R2_Stress", rgk=rgk)
    assert p["tone"] == "neutral"
    assert p["suggest"] == "motor"


def test_policy_r2_stress_below_min_samples_uses_base():
    """Below 3 samples — base policy returned, не variant."""
    from src.capacity.policy_router import get_policy
    rgk = РГК()
    rgk.emit_stress_response("fight")  # only 1
    p = get_policy("R2_Stress", rgk=rgk)
    # Base policy (no variant applied)
    assert p["suggest"] == "decompose"


def test_policy_other_loops_unaffected_by_rgk():
    from src.capacity.policy_router import get_policy
    rgk = РГК()
    for _ in range(10):
        rgk.emit_stress_response("fight")
    # R1_Flow / B1 / B3 — base policy regardless of 4F
    assert get_policy("R1_Flow", rgk=rgk)["suggest"] == "deep_work"
    assert get_policy("B1_Homeostasis", rgk=rgk)["suggest"] == "maintain"
    assert get_policy("B3_Recovery", rgk=rgk)["suggest"] == "motor"


# ── attribute_stress_response (storage hook helper) ─────────────────────


def test_attribute_stress_response_skips_when_not_r2_stress(monkeypatch):
    from src.process.task_state_match import attribute_stress_response
    rgk = РГК()
    # Force B1 dominant via patching activate_loops
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: False)
    label = attribute_stress_response(rgk, "complete")
    assert label is None
    assert rgk._stress_response_state == {}


def test_attribute_stress_response_emits_when_r2_active(monkeypatch):
    from src.process.task_state_match import attribute_stress_response
    rgk = РГК()
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: True)
    label = attribute_stress_response(rgk, "complete")
    assert label == "fight"
    assert rgk._stress_response_state == {"fight": 1}


def test_attribute_stress_response_unknown_action(monkeypatch):
    from src.process.task_state_match import attribute_stress_response
    rgk = РГК()
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: True)
    assert attribute_stress_response(rgk, "weird") is None


# ── Integration через storage hooks ─────────────────────────────────────


def test_complete_task_emits_fight_under_r2_stress(monkeypatch):
    from src.storage import tasks
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: True)

    tid = tasks.add_task("Push through", category="work")
    tasks.complete_task(tid)
    assert rgk._stress_response_state.get("fight", 0) == 1


def test_abandon_task_emits_flight_under_r2_stress(monkeypatch):
    from src.storage import tasks
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: True)

    tid = tasks.add_task("Hard task", category="work")
    tasks.abandon_task(tid)
    assert rgk._stress_response_state.get("flight", 0) == 1


def test_touch_task_repeated_emits_freeze_under_r2_stress(monkeypatch):
    from src.storage import tasks
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: True)

    tid = tasks.add_task("Stuck task", category="work")
    # First touch — task not yet touched_today, no freeze attribution
    tasks.touch_task(tid)
    assert rgk._stress_response_state.get("freeze", 0) == 0
    # Second touch — already touched, freeze pattern detected
    tasks.touch_task(tid)
    assert rgk._stress_response_state.get("freeze", 0) == 1


def test_goals_confirm_draft_emits_fawn_under_r2_stress(monkeypatch):
    """rapid_accept observation suggestion под R2_Stress = fawn."""
    from flask import Flask
    from src.io.routes import assistant_bp
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: True)

    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    client = app.test_client()
    resp = client.post("/goals/confirm-draft", json={
        "draft": {"kind": "new_recurring", "text": "test habit",
                   "schedule": {"times_per_day": 1}, "mode": "rhythm"},
        "source": "observation",
    })
    assert resp.status_code == 200
    assert rgk._stress_response_state.get("fawn", 0) == 1


def test_goals_confirm_draft_no_fawn_when_user_initiated(monkeypatch):
    """User-initiated draft (без source=observation) — НЕ fawn."""
    from flask import Flask
    from src.io.routes import assistant_bp
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: True)

    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    client = app.test_client()
    resp = client.post("/goals/confirm-draft", json={
        "draft": {"kind": "new_goal", "text": "user goal"},
    })
    assert resp.status_code == 200
    assert rgk._stress_response_state.get("fawn", 0) == 0


def test_precision_onboarding_seeds_label(monkeypatch):
    """User picks fight в onboarding → 5 samples сразу."""
    from flask import Flask
    from src.io.routes import assistant_bp
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    client = app.test_client()
    resp = client.post("/precision/onboarding", json={"label": "fight"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["seeded"] == 5
    assert rgk._stress_response_state["fight"] == 5
    # После seed — posterior сразу выходит из identity (5 ≥ MIN_SAMPLES)
    profile = rgk.stress_response_profile()
    assert profile["fight"] == 1.0


def test_precision_onboarding_invalid_label(monkeypatch):
    from flask import Flask
    from src.io.routes import assistant_bp
    from src.substrate import reset_global_rgk
    reset_global_rgk()
    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    client = app.test_client()
    resp = client.post("/precision/onboarding", json={"label": "weird"})
    assert resp.status_code == 400


def test_precision_onboarding_count_clamped(monkeypatch):
    """count clamps в [1, 20]."""
    from flask import Flask
    from src.io.routes import assistant_bp
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    client = app.test_client()
    client.post("/precision/onboarding", json={"label": "freeze", "count": 100})
    assert rgk._stress_response_state["freeze"] == 20  # capped


def test_precision_scales_balanced_when_no_proximities():
    """Empty proximities → all scales balanced (position=0)."""
    from src.substrate.precision_map import precision_scales
    scales = precision_scales({})
    assert len(scales) == 4
    for s in scales:
        assert s["position"] == 0.0
        assert s["balanced"] is True
        assert s["dominant_side"] == "balanced"


def test_precision_scales_truth_source_internal_shift():
    """High internal_dominance + fight → shift к internal pole (left).
    Advice — от left side (что делать чтобы balance вернуть)."""
    from src.substrate.precision_map import precision_scales
    prox = {"internal_dominance": 0.5, "fight": 0.3,
            "sensory_lock": 0.05, "flight": 0.05}
    scales = precision_scales(prox)
    truth = next(s for s in scales if s["key"] == "truth_source")
    assert truth["position"] < -0.3  # shifted left (negative)
    assert truth["dominant_side"] == "left"
    # Advice = left side advice (Reality-grounding text)
    assert "Reality-grounding" in truth["advice"]


def test_precision_scales_action_yield_shift():
    """High freeze + fawn → shift к yield pole (right)."""
    from src.substrate.precision_map import precision_scales
    prox = {"freeze": 0.4, "fawn": 0.3, "fight": 0.05, "hyperarousal": 0.05}
    scales = precision_scales(prox)
    action = next(s for s in scales if s["key"] == "action_under_stress")
    assert action["position"] > 0.3
    assert action["dominant_side"] == "right"


def test_precision_scales_balanced_within_threshold():
    """Equal weights both sides → balanced."""
    from src.substrate.precision_map import precision_scales
    prox = {"fight": 0.3, "flight": 0.3, "internal_dominance": 0.2,
            "sensory_lock": 0.2}
    scales = precision_scales(prox)
    truth = next(s for s in scales if s["key"] == "truth_source")
    assert truth["balanced"] is True


def test_rgk_project_includes_scales():
    rgk = РГК()
    profile = rgk.project("precision_profile")
    assert "scales" in profile
    assert len(profile["scales"]) == 4
    keys = {s["key"] for s in profile["scales"]}
    assert keys == {"truth_source", "action_under_stress",
                     "commitment", "agency"}


def test_precision_profile_endpoint_smoke():
    """/precision/profile returns full shape для UI consumption."""
    from flask import Flask
    from src.io.routes import assistant_bp
    from src.substrate import reset_global_rgk
    reset_global_rgk()
    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    client = app.test_client()
    resp = client.get("/precision/profile")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert "nearest" in data
    assert "4f_anchor_proximities" in data
    assert "4f_behavior" in data
    assert "anchors" in data
    assert len(data["anchors"]) == 10  # 4 4F + 6 syndrome (incl. att_frag + novelty_alarm)


def test_no_attribution_when_not_r2_stress(monkeypatch):
    """Если R2_Stress не dominant — никаких 4F observations."""
    from src.storage import tasks
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    import src.process.task_state_match as tsm
    monkeypatch.setattr(tsm, "_is_r2_stress_dominant", lambda r: False)

    tid1 = tasks.add_task("a")
    tasks.complete_task(tid1)
    tid2 = tasks.add_task("b")
    tasks.abandon_task(tid2)

    assert rgk._stress_response_state == {}
