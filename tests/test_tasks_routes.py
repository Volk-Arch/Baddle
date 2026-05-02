"""W12 part А Phase 2 — /tasks/* endpoint smoke tests."""
import pytest
from flask import Flask

from src.io.routes import assistant_bp
from src.storage import tasks


pytestmark = pytest.mark.usefixtures("temp_data_dir")


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    return app.test_client()


def test_add_endpoint_creates_task(client):
    resp = client.post("/tasks/add", json={
        "text": "buy bread",
        "category": "food",
        "estimated_complexity": 0.3,
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    tid = data["id"]
    assert tasks.get_task(tid)["text"] == "buy bread"


def test_add_endpoint_empty_text_400(client):
    resp = client.post("/tasks/add", json={"text": "  "})
    assert resp.status_code == 400


def test_schedule_endpoint(client):
    tid = tasks.add_task("a")
    resp = client.post(f"/tasks/{tid}/schedule",
                       json={"for_date": "2030-06-15"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["task"]["scheduled_for"] == "2030-06-15"


def test_schedule_unknown_id_404(client):
    resp = client.post("/tasks/nonexistent/schedule", json={})
    assert resp.status_code == 404


def test_start_endpoint_returns_activity_id(client):
    tid = tasks.add_task("a", category="work")
    resp = client.post(f"/tasks/{tid}/start", json={})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["activity_id"]
    assert data["task"]["status"] == tasks.STATUS_IN_PROGRESS


def test_start_done_task_409(client):
    tid = tasks.add_task("a")
    tasks.complete_task(tid)
    resp = client.post(f"/tasks/{tid}/start", json={})
    assert resp.status_code == 409


def test_done_endpoint(client):
    tid = tasks.add_task("a")
    resp = client.post(f"/tasks/{tid}/done", json={})
    assert resp.status_code == 200
    assert resp.get_json()["task"]["status"] == tasks.STATUS_DONE


def test_defer_endpoint_with_new_deadline(client):
    tid = tasks.add_task("a")
    resp = client.post(f"/tasks/{tid}/defer",
                       json={"new_deadline": 9999.9})
    assert resp.status_code == 200
    t = resp.get_json()["task"]
    assert t["status"] == tasks.STATUS_DEFERRED
    assert t["deadline"] == 9999.9


def test_abandon_endpoint_with_reason(client):
    tid = tasks.add_task("a")
    resp = client.post(f"/tasks/{tid}/abandon",
                       json={"reason": "out of scope"})
    assert resp.status_code == 200
    t = resp.get_json()["task"]
    assert t["status"] == tasks.STATUS_ABANDONED
    assert t["abandon_reason"] == "out of scope"


def test_list_endpoint_filters_by_status(client):
    tasks.add_task("a")
    tid_b = tasks.add_task("b")
    tasks.complete_task(tid_b)
    resp = client.get("/tasks?status=done")
    items = resp.get_json()["tasks"]
    assert len(items) == 1
    assert items[0]["text"] == "b"


def test_backlog_for_day_endpoint(client):
    tasks.add_task("alive")
    tid = tasks.add_task("done")
    tasks.complete_task(tid)
    resp = client.get("/tasks/backlog-for-day")
    data = resp.get_json()
    assert data["ok"] is True
    texts = {t["text"] for t in data["tasks"]}
    assert "alive" in texts
    assert "done" not in texts


# ── /tasks/<id>/complexity endpoint ─────────────────────────────────────


def test_complexity_endpoint(client):
    tid = tasks.add_task("a")
    resp = client.post(f"/tasks/{tid}/complexity", json={"value": 0.7})
    assert resp.status_code == 200
    assert resp.get_json()["task"]["estimated_complexity"] == 0.7


def test_complexity_missing_value_400(client):
    tid = tasks.add_task("a")
    resp = client.post(f"/tasks/{tid}/complexity", json={})
    assert resp.status_code == 400


def test_complexity_unknown_id_404(client):
    resp = client.post("/tasks/nope/complexity", json={"value": 0.5})
    assert resp.status_code == 404


# ── Power inputs (V/U/interest/contours) endpoints — 2026-05-01 ──────────


def test_add_endpoint_with_power_inputs(client):
    resp = client.post("/tasks/add", json={
        "text": "deep work",
        "category": "work",
        "volume": 0.7,
        "uncertainty": 0.5,
        "interest": 0.8,
        "contours": {"phys": 0.05, "affect": 0.15, "cogload": 0.8},
    })
    assert resp.status_code == 200
    tid = resp.get_json()["id"]
    t = tasks.get_task(tid)
    assert t["volume"] == 0.7
    assert t["uncertainty"] == 0.5
    assert t["interest"] == 0.8
    assert t["contours"] == {"phys": 0.05, "affect": 0.15, "cogload": 0.8}


def test_estimates_endpoint_partial_update(client):
    tid = tasks.add_task("a", volume=0.3)
    resp = client.post(f"/tasks/{tid}/estimates", json={
        "uncertainty": 0.6, "interest": 0.7,
    })
    assert resp.status_code == 200
    t = resp.get_json()["task"]
    assert t["volume"] == 0.3   # untouched
    assert t["uncertainty"] == 0.6
    assert t["interest"] == 0.7


def test_estimates_endpoint_no_valid_fields_400(client):
    tid = tasks.add_task("a")
    resp = client.post(f"/tasks/{tid}/estimates", json={})
    assert resp.status_code == 400


def test_estimates_endpoint_unknown_id_404(client):
    resp = client.post("/tasks/nope/estimates", json={"volume": 0.5})
    assert resp.status_code == 404


def test_estimates_endpoint_invalid_contours_no_op(client):
    """Только contours, и они invalid → 400 (никаких fields не применилось)."""
    tid = tasks.add_task("a")
    resp = client.post(f"/tasks/{tid}/estimates", json={
        "contours": {"phys": 0.5, "cogload": 0.5},  # missing affect
    })
    assert resp.status_code == 400


# ── /tasks/suggest-power — Power inputs auto-inference endpoint ──────────


def test_suggest_power_no_text_400(client):
    resp = client.post("/tasks/suggest-power", json={"text": "  "})
    assert resp.status_code == 400


def test_suggest_power_llm_offline_returns_substrate(client, monkeypatch):
    """LLM unavailable → no V/U но interest+contours из substrate."""
    monkeypatch.setattr("src.llm.task_power.classify_power_inputs",
                        lambda text, category=None, goals=None: None)
    resp = client.post("/tasks/suggest-power",
                        json={"text": "buy bread", "category": "food"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["llm_ok"] is False
    assert "V" not in data and "U" not in data
    assert 0.0 <= data["interest"] <= 1.0
    # contours fallback от _DEFAULT_CONTOURS_PER_CATEGORY['food']
    assert data["contours"] is not None
    assert sum(data["contours"].values()) == pytest.approx(1.0, abs=0.01)


def test_suggest_power_llm_ok_returns_vu(client, monkeypatch):
    """LLM ok → V/U в response + reason."""
    monkeypatch.setattr(
        "src.llm.task_power.classify_power_inputs",
        lambda text, category=None, goals=None: {"V": 0.7, "U": 0.4, "reason": "deep work"},
    )
    resp = client.post("/tasks/suggest-power",
                        json={"text": "rewrite scheduler", "category": "work"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["llm_ok"] is True
    assert data["V"] == 0.7
    assert data["U"] == 0.4
    assert data["reason"] == "deep work"


def test_suggest_power_interest_from_substrate(client, monkeypatch):
    """interest приходит из rgk.category_interest_estimate после accumulation."""
    monkeypatch.setattr("src.llm.task_power.classify_power_inputs",
                        lambda text, category=None, goals=None: None)
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    for _ in range(3):
        rgk.emit_task_outcome("work", "complete")
    rgk.emit_task_outcome("work", "abandon")
    resp = client.post("/tasks/suggest-power",
                        json={"text": "task", "category": "work"})
    data = resp.get_json()
    # 3 / 4 = 0.75
    assert data["interest"] == pytest.approx(0.75)


def test_classify_power_inputs_extracts_json_from_fenced():
    """LLM может обернуть JSON в ``` fences или return text вокруг — extract."""
    from src.llm.task_power import _extract_json
    raw = 'Some preamble\n```json\n{"V": 0.6, "U": 0.4, "reason": "test"}\n```'
    parsed = _extract_json(raw)
    assert parsed == {"V": 0.6, "U": 0.4, "reason": "test"}


def test_add_endpoint_multi_goal(client):
    resp = client.post("/tasks/add", json={
        "text": "приготовить ужин",
        "category": "food",
        "parent_goal_ids": ["goal-eat-3x", "goal-healthy-food"],
    })
    assert resp.status_code == 200
    tid = resp.get_json()["id"]
    assert tasks.get_task(tid)["parent_goal_ids"] == ["goal-eat-3x", "goal-healthy-food"]


def test_set_goals_endpoint_replaces(client):
    tid = tasks.add_task("x", parent_goal_ids=["g1", "g2"])
    resp = client.post(f"/tasks/{tid}/goals",
                        json={"goal_ids": ["g3", "g4", "g5"]})
    assert resp.status_code == 200
    assert resp.get_json()["task"]["parent_goal_ids"] == ["g3", "g4", "g5"]


def test_set_goals_endpoint_unlink_all(client):
    tid = tasks.add_task("x", parent_goal_ids=["g1"])
    resp = client.post(f"/tasks/{tid}/goals", json={"goal_ids": []})
    assert resp.status_code == 200
    assert resp.get_json()["task"]["parent_goal_ids"] == []


def test_set_goals_endpoint_unknown_id(client):
    resp = client.post("/tasks/nope/goals", json={"goal_ids": ["g1"]})
    assert resp.status_code == 404


def test_classify_power_inputs_clamps_out_of_range(monkeypatch):
    """LLM может вернуть V=1.5; clamp до [0, 1]."""
    from src.llm import task_power
    def fake_call(messages, max_tokens, temperature, top_k):
        return ('{"V": 1.5, "U": -0.2, "reason": "bad"}',
                0, 0, [], [])
    monkeypatch.setattr(task_power, "api_chat_completion", fake_call,
                        raising=False)
    # Wrap import: classify_power_inputs imports api_chat_completion внутри функции.
    monkeypatch.setattr("src.llm.api_backend.api_chat_completion", fake_call)
    out = task_power.classify_power_inputs("test")
    assert out is not None
    assert out["V"] == 1.0
    assert out["U"] == 0.0


# ── LLM goal coverage classification ──────────────────────────────────────


def test_classify_power_inputs_with_goals_returns_covers_violates(monkeypatch):
    from src.llm import task_power
    def fake_call(messages, max_tokens, temperature, top_k):
        return ('{"V": 0.3, "U": 0.1, "reason": "lunch", '
                '"covers": ["g-eat-3x"], "violates": ["g-healthy"]}',
                0, 0, [], [])
    monkeypatch.setattr("src.llm.api_backend.api_chat_completion", fake_call)
    goals = [
        {"id": "g-eat-3x", "text": "кушать 3 раза в день", "kind": "recurring"},
        {"id": "g-healthy", "text": "здоровое питание", "kind": "constraint"},
    ]
    out = task_power.classify_power_inputs("поужинал роллами", goals=goals)
    assert out["covers"] == ["g-eat-3x"]
    assert out["violates"] == ["g-healthy"]
    assert out["reason"] == "lunch"


def test_classify_power_inputs_drops_hallucinated_goal_ids(monkeypatch):
    """LLM может вернуть id которого нет в provided goals — фильтруем."""
    from src.llm import task_power
    def fake_call(messages, max_tokens, temperature, top_k):
        return ('{"V": 0.5, "U": 0.5, "reason": "ok", '
                '"covers": ["real-id", "phantom-id"], "violates": ["another-phantom"]}',
                0, 0, [], [])
    monkeypatch.setattr("src.llm.api_backend.api_chat_completion", fake_call)
    out = task_power.classify_power_inputs(
        "task", goals=[{"id": "real-id", "text": "x", "kind": "recurring"}],
    )
    assert out["covers"] == ["real-id"]
    assert out["violates"] == []


def test_classify_power_inputs_no_goals_omits_covers_violates(monkeypatch):
    """goals=None → response без covers/violates."""
    from src.llm import task_power
    def fake_call(messages, max_tokens, temperature, top_k):
        return ('{"V": 0.4, "U": 0.2, "reason": "x"}', 0, 0, [], [])
    monkeypatch.setattr("src.llm.api_backend.api_chat_completion", fake_call)
    out = task_power.classify_power_inputs("task")
    assert "covers" not in out
    assert "violates" not in out


def test_classify_power_inputs_invalid_covers_type(monkeypatch):
    """LLM вернул covers как string вместо list — fall back на []."""
    from src.llm import task_power
    def fake_call(messages, max_tokens, temperature, top_k):
        return ('{"V": 0.5, "U": 0.5, "reason": "x", '
                '"covers": "not-a-list", "violates": null}',
                0, 0, [], [])
    monkeypatch.setattr("src.llm.api_backend.api_chat_completion", fake_call)
    out = task_power.classify_power_inputs(
        "task", goals=[{"id": "g1", "text": "x", "kind": "recurring"}],
    )
    assert out["covers"] == []
    assert out["violates"] == []


def test_suggest_power_endpoint_returns_covers_violates(client, monkeypatch):
    """Endpoint passes open goals в classifier, returns covers/violates."""
    from src.storage import goals_store
    g1 = goals_store.add_goal("кушать 3 раза в день", kind="recurring")
    g2 = goals_store.add_goal("здоровое питание", kind="constraint")

    def fake_classify(text, category=None, goals=None):
        # Verify endpoint actually passed goals
        assert goals is not None
        ids = [g["id"] for g in goals]
        assert g1 in ids and g2 in ids
        return {"V": 0.3, "U": 0.1, "reason": "ok",
                "covers": [g1], "violates": [g2]}

    monkeypatch.setattr("src.llm.task_power.classify_power_inputs",
                        fake_classify)
    resp = client.post("/tasks/suggest-power",
                        json={"text": "поужинал роллами", "category": "food"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["covers"] == [g1]
    assert data["violates"] == [g2]
    assert data["llm_ok"] is True


def test_format_goals_block_groups_by_kind():
    from src.llm.task_power import _format_goals_block
    goals = [
        {"id": "r1", "text": "recurring 1", "kind": "recurring"},
        {"id": "c1", "text": "constraint 1", "kind": "constraint"},
        {"id": "o1", "text": "oneshot 1", "kind": "oneshot"},
    ]
    block = _format_goals_block(goals, "ru")
    assert "[recurring" in block
    assert "[oneshot" in block
    assert "[constraint" in block
    assert "id=r1" in block
    assert "id=c1" in block
