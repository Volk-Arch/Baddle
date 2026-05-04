"""W12 part А — /activity/start auto-link + auto-create интеграция."""
import pytest
from flask import Flask

from src.io.routes import assistant_bp
from src.storage import tasks, activity_log


pytestmark = pytest.mark.usefixtures("temp_data_dir")


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    return app.test_client()


def test_activity_start_auto_links_to_existing_task(client):
    """Exact name match → activity получает task_id, task → in_progress."""
    tid = tasks.add_task("write report", category="work")
    resp = client.post("/activity/start", json={"name": "write report"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data.get("matched_task_id") == tid
    # Active activity linked
    act = activity_log.get_active()
    assert act["task_id"] == tid
    # Task transitioned
    assert tasks.get_task(tid)["status"] == tasks.STATUS_IN_PROGRESS


def test_activity_start_case_insensitive_match(client):
    tid = tasks.add_task("Buy Bread")
    resp = client.post("/activity/start", json={"name": "buy bread"})
    assert resp.get_json().get("matched_task_id") == tid


def test_activity_start_no_match_with_explicit_opt_out(client):
    """Без match + auto_create_task=false → activity без linkage."""
    tasks.add_task("apple")
    resp = client.post("/activity/start", json={
        "name": "different thing", "auto_create_task": False,
    })
    data = resp.get_json()
    assert data["ok"] is True
    assert data.get("matched_task_id") is None
    assert data.get("auto_created_task_id") is None
    act = activity_log.get_active()
    assert act["task_id"] is None


def test_activity_start_auto_create_task_on_no_match(client):
    """auto_create_task=true + no match → новая task в backlog + linked."""
    resp = client.post("/activity/start", json={
        "name": "fresh activity",
        "category": "work",
        "auto_create_task": True,
    })
    data = resp.get_json()
    assert data["ok"] is True
    new_tid = data.get("auto_created_task_id")
    assert new_tid is not None
    # Task создан и в in_progress
    t = tasks.get_task(new_tid)
    assert t is not None
    assert t["text"] == "fresh activity"
    assert t["category"] == "work"
    assert t["status"] == tasks.STATUS_IN_PROGRESS
    # Activity linked
    act = activity_log.get_active()
    assert act["task_id"] == new_tid


def test_activity_start_auto_create_skipped_when_match_found(client):
    """auto_create_task=true НЕ создаёт нового если match нашёлся —
    вместо этого linked existing."""
    tid = tasks.add_task("existing task")
    resp = client.post("/activity/start", json={
        "name": "existing task",
        "auto_create_task": True,
    })
    data = resp.get_json()
    assert data.get("matched_task_id") == tid
    assert data.get("auto_created_task_id") is None
    # Только одна task в системе, не две
    backlog = tasks.list_tasks()
    assert len(backlog) == 1


def test_activity_start_auto_create_default_true(client):
    """todo-20: default flipped — без явного flag и без match → auto-create."""
    resp = client.post("/activity/start", json={"name": "ad-hoc activity"})
    data = resp.get_json()
    assert data.get("matched_task_id") is None
    new_tid = data.get("auto_created_task_id")
    assert new_tid is not None
    assert tasks.get_task(new_tid)["text"] == "ad-hoc activity"


def test_activity_start_explicit_opt_out_no_task(client):
    """auto_create_task=false explicit → no task created."""
    resp = client.post("/activity/start", json={
        "name": "quick log thing",
        "auto_create_task": False,
    })
    data = resp.get_json()
    assert data.get("auto_created_task_id") is None
    assert len(tasks.list_tasks()) == 0


def test_activity_start_break_skips_auto_create(client):
    """Break-keyword activity (пауза, кофе) → no task создаётся by default."""
    for break_name in ("пауза 5 мин", "кофе пить", "перерыв на отдых"):
        resp = client.post("/activity/start", json={"name": break_name})
        data = resp.get_json()
        assert data.get("auto_created_task_id") is None, (
            f"break activity «{break_name}» не должна создавать task"
        )
    assert len(tasks.list_tasks()) == 0


def test_activity_start_fuzzy_links_close_text(client):
    """Exact miss + fuzzy hit → linked to existing task без auto-create."""
    tid = tasks.add_task("ужин с семьёй", category="food")
    resp = client.post("/activity/start",
                        json={"name": "приготовил ужин с семьёй сегодня"})
    data = resp.get_json()
    # Fuzzy match сработал → linked, не auto-created
    assert data.get("matched_task_id") == tid
    assert data.get("auto_created_task_id") is None
