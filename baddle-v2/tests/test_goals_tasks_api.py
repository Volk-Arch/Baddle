"""P7 chunk 2 — API endpoints for goals/tasks/activity + substrate hook."""

import pytest

from api.app import app
import api.app as api_app


@pytest.fixture
def client():
    api_app._runtime = None  # fresh runtime per test
    with app.test_client() as c:
        yield c
    api_app._runtime = None


# ── Goals ─────────────────────────────────────────────────────────────


def test_goals_add_returns_goal_id(client):
    r = client.post("/api/goals", json={"text": "ship release"})
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert isinstance(d["goal_id"], int)


def test_goals_add_empty_text_returns_error(client):
    r = client.post("/api/goals", json={"text": ""})
    assert r.status_code == 400


def test_goals_add_invalid_kind_returns_error(client):
    r = client.post("/api/goals", json={"text": "x", "kind": "bogus"})
    assert r.status_code == 400


def test_goals_add_recurring(client):
    r = client.post("/api/goals", json={
        "text": "drink water", "kind": "recurring",
        "schedule": {"times_per_day": 6},
    })
    assert r.status_code == 200


def test_goals_add_constraint_needs_polarity(client):
    r = client.post("/api/goals", json={"text": "x", "kind": "constraint"})
    assert r.status_code == 400


def test_goals_list_filters_by_status(client):
    client.post("/api/goals", json={"text": "a"})
    r = client.post("/api/goals", json={"text": "b"})
    gid_b = r.get_json()["goal_id"]
    client.post(f"/api/goals/{gid_b}/complete", json={"reason": "done"})

    r = client.get("/api/goals?status=open")
    assert len(r.get_json()["goals"]) == 1
    r = client.get("/api/goals?status=done")
    assert len(r.get_json()["goals"]) == 1


def test_goals_complete_changes_status(client):
    gid = client.post("/api/goals", json={"text": "x"}).get_json()["goal_id"]
    r = client.post(f"/api/goals/{gid}/complete", json={"reason": "shipped"})
    assert r.get_json()["ok"] is True
    listed = client.get(f"/api/goals?status=done").get_json()["goals"]
    assert any(g["id"] == gid for g in listed)


def test_goals_abandon(client):
    gid = client.post("/api/goals", json={"text": "x"}).get_json()["goal_id"]
    client.post(f"/api/goals/{gid}/abandon", json={"reason": "scope creep"})
    listed = client.get("/api/goals?status=abandoned").get_json()["goals"]
    assert any(g["id"] == gid for g in listed)


def test_goals_instance_recurring(client):
    gid = client.post("/api/goals", json={
        "text": "stretch", "kind": "recurring",
    }).get_json()["goal_id"]
    r = client.post(f"/api/goals/{gid}/instance", json={"note": "morning"})
    assert r.get_json()["ok"] is True


def test_goals_stats(client):
    client.post("/api/goals", json={"text": "a", "category": "work"})
    client.post("/api/goals", json={"text": "b", "kind": "recurring"})
    r = client.get("/api/goals/stats")
    s = r.get_json()
    assert s["total"] == 2
    assert "by_kind" in s


def test_goals_patch_updates_fields(client):
    gid = client.post("/api/goals", json={"text": "x"}).get_json()["goal_id"]
    r = client.patch(f"/api/goals/{gid}", json={
        "text": "x updated", "priority": 0.9, "category": "life",
    })
    assert r.get_json()["ok"] is True
    listed = client.get("/api/goals").get_json()["goals"]
    g = next(g for g in listed if g["id"] == gid)
    assert g["text"] == "x updated"
    assert g["priority"] == 0.9
    assert g["category"] == "life"


# ── Tasks ─────────────────────────────────────────────────────────────


def test_tasks_add(client):
    r = client.post("/api/tasks", json={"text": "write report"})
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert isinstance(d["task_id"], int)


def test_tasks_add_with_parent_goals(client):
    gid = client.post("/api/goals", json={"text": "ship"}).get_json()["goal_id"]
    tid = client.post("/api/tasks", json={
        "text": "draft", "parent_goal_ids": [gid],
    }).get_json()["task_id"]
    listed = client.get("/api/tasks").get_json()["tasks"]
    t = next(t for t in listed if t["id"] == tid)
    assert t["parent_goal_ids"] == [gid]


def test_tasks_schedule(client):
    tid = client.post("/api/tasks", json={"text": "x"}).get_json()["task_id"]
    r = client.post(f"/api/tasks/{tid}/schedule", json={})
    assert r.get_json()["ok"] is True
    listed = client.get("/api/tasks?status=scheduled").get_json()["tasks"]
    assert any(t["id"] == tid for t in listed)


def test_tasks_complete_with_substrate_hook(client):
    """Task completion должно nudge agency posterior upward."""
    tid = client.post("/api/tasks", json={"text": "x"}).get_json()["task_id"]
    rt = api_app.get_runtime()
    agency_before = rt.substrate.posteriors["agency"].mean
    r = client.post(f"/api/tasks/{tid}/complete", json={})
    assert r.get_json()["ok"] is True
    agency_after = rt.substrate.posteriors["agency"].mean
    assert agency_after > agency_before


def test_tasks_complete_evidence_count_increments(client):
    tid = client.post("/api/tasks", json={"text": "x"}).get_json()["task_id"]
    rt = api_app.get_runtime()
    before = rt.substrate.posteriors["agency"].evidence_count
    client.post(f"/api/tasks/{tid}/complete", json={})
    after = rt.substrate.posteriors["agency"].evidence_count
    assert after == before + 1


def test_tasks_defer_and_abandon(client):
    a_id = client.post("/api/tasks", json={"text": "a"}).get_json()["task_id"]
    b_id = client.post("/api/tasks", json={"text": "b"}).get_json()["task_id"]
    client.post(f"/api/tasks/{a_id}/defer", json={})
    client.post(f"/api/tasks/{b_id}/abandon", json={"reason": "scope"})
    deferred = client.get("/api/tasks?status=deferred").get_json()["tasks"]
    abandoned = client.get("/api/tasks?status=abandoned").get_json()["tasks"]
    assert any(t["id"] == a_id for t in deferred)
    assert any(t["id"] == b_id for t in abandoned)


def test_tasks_touch(client):
    tid = client.post("/api/tasks", json={"text": "x"}).get_json()["task_id"]
    r = client.post(f"/api/tasks/{tid}/touch", json={})
    assert r.get_json()["ok"] is True


def test_tasks_set_parent_goals(client):
    g1 = client.post("/api/goals", json={"text": "g1"}).get_json()["goal_id"]
    g2 = client.post("/api/goals", json={"text": "g2"}).get_json()["goal_id"]
    tid = client.post("/api/tasks", json={"text": "t"}).get_json()["task_id"]
    r = client.post(f"/api/tasks/{tid}/parent-goals", json={"goal_ids": [g1, g2]})
    assert r.get_json()["ok"] is True


def test_tasks_filter_by_deadline_before(client):
    client.post("/api/tasks", json={"text": "near", "deadline": 100.0})
    client.post("/api/tasks", json={"text": "far", "deadline": 1000.0})
    r = client.get("/api/tasks?deadline_before=500")
    tasks = r.get_json()["tasks"]
    assert len(tasks) == 1
    assert tasks[0]["text"] == "near"


def test_tasks_next_picks_eligible(client):
    tid = client.post("/api/tasks", json={"text": "x"}).get_json()["task_id"]
    client.post(f"/api/tasks/{tid}/schedule", json={})
    r = client.get("/api/tasks/next")
    assert r.get_json()["next"]["id"] == tid


def test_tasks_next_empty_returns_null(client):
    r = client.get("/api/tasks/next")
    assert r.get_json()["next"] is None


# ── Activity / TaskTracker ────────────────────────────────────────────


def test_activity_start_creates_session(client):
    tid = client.post("/api/tasks", json={"text": "x"}).get_json()["task_id"]
    r = client.post("/api/activity/start", json={"task_id": tid})
    assert r.get_json()["ok"] is True
    assert isinstance(r.get_json()["activity_id"], int)


def test_activity_start_invalid_task_returns_error(client):
    r = client.post("/api/activity/start", json={"task_id": 999})
    assert r.status_code == 400


def test_activity_current_after_start(client):
    tid = client.post("/api/tasks", json={"text": "x"}).get_json()["task_id"]
    client.post("/api/activity/start", json={"task_id": tid})
    r = client.get("/api/activity/current")
    cur = r.get_json()["current"]
    assert cur is not None
    assert cur["task_id"] == tid


def test_activity_end(client):
    tid = client.post("/api/tasks", json={"text": "x"}).get_json()["task_id"]
    aid = client.post(
        "/api/activity/start", json={"task_id": tid},
    ).get_json()["activity_id"]
    r = client.post(f"/api/activity/{aid}/end", json={"reason": "paused"})
    assert r.get_json()["ok"] is True
    cur = client.get("/api/activity/current").get_json()["current"]
    assert cur is None


def test_activity_advance_with_next_available(client):
    t1 = client.post("/api/tasks", json={"text": "first"}).get_json()["task_id"]
    t2 = client.post("/api/tasks", json={"text": "second"}).get_json()["task_id"]
    client.post(f"/api/tasks/{t2}/schedule", json={})
    a1 = client.post(
        "/api/activity/start", json={"task_id": t1},
    ).get_json()["activity_id"]
    r = client.post(f"/api/activity/{a1}/advance", json={})
    d = r.get_json()
    assert d["ok"] is True
    assert d["next_activity_id"] is not None


def test_activity_advance_no_next_returns_null(client):
    t = client.post("/api/tasks", json={"text": "only"}).get_json()["task_id"]
    a = client.post(
        "/api/activity/start", json={"task_id": t},
    ).get_json()["activity_id"]
    r = client.post(f"/api/activity/{a}/advance", json={})
    d = r.get_json()
    assert d["ok"] is True
    assert d["next_activity_id"] is None
