"""Yesterday stats aggregator tests.

Builds synthetic events за yesterday window, verifies aggregation correctly
buckets activity hours / task closures / goal events.
"""
import time
from datetime import datetime, timedelta

import pytest
from flask import Flask

from src.io.routes import assistant_bp
from src.process.yesterday_stats import (
    collect_yesterday_stats, has_meaningful_data,
)
from src.storage import tasks, activity_log, goals_store


pytestmark = pytest.mark.usefixtures("temp_data_dir")


def _yesterday_mid_ts() -> float:
    today_start = datetime.combine(datetime.now().date(), datetime.min.time())
    yesterday_start = today_start - timedelta(days=1)
    return (yesterday_start + timedelta(hours=12)).timestamp()


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    return app.test_client()


def test_collect_empty_no_data():
    stats = collect_yesterday_stats()
    assert has_meaningful_data(stats) is False


def test_task_done_yesterday_counted():
    # Task created любое время, completed_at backdated to yesterday
    tid = tasks.add_task("Test task", category="work")
    yday_ts = _yesterday_mid_ts()
    # Inject manual update event с backdated ts
    tasks._store.append({
        "action": "done", "id": tid, "ts": yday_ts,
    })
    stats = collect_yesterday_stats()
    done = stats["tasks"]["done"]
    assert any(t["id"] == tid for t in done), \
        f"Expected task in done list: {done}"
    assert has_meaningful_data(stats) is True


def test_task_abandoned_yesterday_counted():
    tid = tasks.add_task("Abandoned task")
    yday_ts = _yesterday_mid_ts()
    tasks._store.append({
        "action": "abandon", "id": tid, "ts": yday_ts, "reason": "test",
    })
    stats = collect_yesterday_stats()
    aban = stats["tasks"]["abandoned"]
    assert any(t["id"] == tid for t in aban)


def test_today_done_not_counted_as_yesterday():
    """Tasks closed сегодня — не попадают в yesterday."""
    tid = tasks.add_task("Today's task")
    tasks.complete_task(tid)
    stats = collect_yesterday_stats()
    done_ids = {t["id"] for t in stats["tasks"]["done"]}
    assert tid not in done_ids


def test_goal_instances_counted():
    gid = goals_store.add_goal("кушать 3 раза", kind="recurring",
                                  schedule={"times_per_day": 3})
    yday_ts = _yesterday_mid_ts()
    # Inject 3 instance events backdated
    for i in range(3):
        goals_store._store.append({
            "action": "instance", "id": gid,
            "note": f"meal {i+1}", "ts": yday_ts + i * 600,
        })
    stats = collect_yesterday_stats()
    assert stats["goals"]["recurring_instances"][gid] == 3
    details = stats["goals"]["details"]
    assert any(d["goal_id"] == gid and d["count"] == 3 and d["role"] == "covered"
                for d in details)


def test_goal_violations_counted():
    gid = goals_store.add_goal("не пить пиво", kind="constraint",
                                  polarity="avoid")
    yday_ts = _yesterday_mid_ts()
    goals_store._store.append({
        "action": "violation", "id": gid,
        "note": "test", "detected": "auto", "ts": yday_ts,
    })
    stats = collect_yesterday_stats()
    assert stats["goals"]["violations"][gid] == 1


def test_endpoint_returns_stats(client):
    tid = tasks.add_task("x")
    yday_ts = _yesterday_mid_ts()
    tasks._store.append({"action": "done", "id": tid, "ts": yday_ts})
    resp = client.get("/briefings/yesterday")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["has_data"] is True
    assert any(t["id"] == tid for t in data["stats"]["tasks"]["done"])


def test_endpoint_no_data(client):
    resp = client.get("/briefings/yesterday")
    data = resp.get_json()
    assert data["has_data"] is False


def test_summary_endpoint_no_data_no_llm_call(client, monkeypatch):
    """LLM не вызывается если нет данных — fast-path для empty days."""
    called = {"count": 0}
    def fake_gen(stats, lang="ru"):
        called["count"] += 1
        return "should not be called"
    monkeypatch.setattr("src.llm.yesterday_summary.generate_yesterday_summary",
                        fake_gen)
    resp = client.post("/briefings/yesterday-summary",
                        json={"lang": "ru"})
    data = resp.get_json()
    assert data["has_data"] is False
    assert data["llm_ok"] is False
    assert called["count"] == 0


def test_summary_endpoint_calls_llm_with_data(client, monkeypatch):
    tid = tasks.add_task("Big work")
    yday_ts = _yesterday_mid_ts()
    tasks._store.append({"action": "done", "id": tid, "ts": yday_ts})

    monkeypatch.setattr("src.llm.yesterday_summary.generate_yesterday_summary",
                        lambda stats, lang="ru": "Вчера закрыл одну задачу.")
    resp = client.post("/briefings/yesterday-summary",
                        json={"lang": "ru"})
    data = resp.get_json()
    assert data["has_data"] is True
    assert data["llm_ok"] is True
    assert data["summary"] == "Вчера закрыл одну задачу."


def test_format_stats_block_empty():
    from src.llm.yesterday_summary import _format_stats_block
    assert _format_stats_block({}, "ru") == "Нет данных."
    assert _format_stats_block({}, "en") == "No data."


def test_briefing_yesterday_returns_items_list():
    """_briefing_yesterday строит items[] с kind/emoji/label per task/goal."""
    from src.process.briefings import _briefing_yesterday
    yday_ts = _yesterday_mid_ts()
    # 1 done + 1 abandoned task + 1 recurring instance + 1 violation
    tid_done = tasks.add_task("сделать вёрстку", category="work")
    tid_aban = tasks.add_task("позвонить врачу", category="health")
    tasks._store.append({"action": "done", "id": tid_done, "ts": yday_ts})
    tasks._store.append({"action": "abandon", "id": tid_aban,
                          "ts": yday_ts, "reason": "test"})
    gid_rec = goals_store.add_goal("кушать 3 раза", kind="recurring",
                                      schedule={"times_per_day": 3})
    gid_con = goals_store.add_goal("здоровое питание", kind="constraint",
                                      polarity="avoid")
    goals_store._store.append({"action": "instance", "id": gid_rec,
                                "note": "x", "ts": yday_ts})
    goals_store._store.append({"action": "instance", "id": gid_rec,
                                "note": "x", "ts": yday_ts + 60})
    goals_store._store.append({"action": "violation", "id": gid_con,
                                "note": "x", "detected": "auto",
                                "ts": yday_ts})

    section = _briefing_yesterday(loop=None)
    assert section is not None
    items = section.get("items") or []
    kinds = [it["kind"] for it in items]
    # Violation ставится first (priority order)
    assert kinds[0] == "violation"
    assert "done" in kinds
    assert "abandoned" in kinds
    assert "covered" in kinds
    # Recurring x2 — multiplicity в label
    cov_item = next(it for it in items if it["kind"] == "covered")
    assert "×2" in cov_item["label"]
    # Action button preserved
    assert any(a.get("action") == "yesterday_summary"
                for a in section.get("actions") or [])


def test_briefing_yesterday_short_label_truncation():
    """Длинные task names обрезаются до ~28 chars + ellipsis."""
    from src.process.briefings import _briefing_yesterday
    yday_ts = _yesterday_mid_ts()
    long_text = "это очень длинное название задачи которое нужно обрезать"
    tid = tasks.add_task(long_text)
    tasks._store.append({"action": "done", "id": tid, "ts": yday_ts})
    section = _briefing_yesterday(loop=None)
    item = next(it for it in section["items"] if it["kind"] == "done")
    assert len(item["label"]) <= 30
    assert item["label"].endswith("…")


def test_format_stats_block_includes_done_tasks():
    from src.llm.yesterday_summary import _format_stats_block
    stats = {
        "activity": {"total_h": 4.5, "switches": 12, "by_category_h": {"work": 3.5}, "top_names": []},
        "tasks": {"done": [{"text": "Big task"}], "abandoned": [], "deferred": []},
        "goals": {"recurring_instances": {}, "violations": {}, "details": []},
    }
    block = _format_stats_block(stats, "ru")
    assert "4.5" in block
    assert "Big task" in block
    assert "Закрыл задач" in block
