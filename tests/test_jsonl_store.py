"""W12 part Б — JsonlStore primitive tests."""
import json

import pytest

from src.storage.jsonl_store import JsonlStore


@pytest.fixture
def store(tmp_path):
    """Свежий JsonlStore с tmp-файлом."""
    return JsonlStore(tmp_path / "test.jsonl", log_prefix="test")


def test_read_all_empty_file_returns_empty_list(store):
    assert store.read_all() == []


def test_append_creates_file_and_writes_entry(store):
    store.append({"action": "create", "id": "x"})
    assert store.path.exists()
    content = store.path.read_text(encoding="utf-8")
    line = content.strip()
    parsed = json.loads(line)
    assert parsed["action"] == "create"
    assert parsed["id"] == "x"
    assert "ts" in parsed   # default_ts=True


def test_append_multiple_entries_preserves_order(store):
    store.append({"i": 0})
    store.append({"i": 1})
    store.append({"i": 2})
    out = store.read_all()
    assert [e["i"] for e in out] == [0, 1, 2]


def test_append_default_ts_false_skips_timestamp(store):
    store.append({"explicit": True}, default_ts=False)
    out = store.read_all()
    assert "ts" not in out[0]


def test_append_respects_existing_ts(store):
    store.append({"id": "x", "ts": 12345.0})
    out = store.read_all()
    assert out[0]["ts"] == 12345.0


def test_read_all_skips_invalid_json_lines(store):
    # Вручную добавить mix valid + broken
    store.append({"id": "ok1"})
    with store.path.open("a", encoding="utf-8") as f:
        f.write("not-json-garbage\n")
        f.write("\n")  # пустая строка — игнор
    store.append({"id": "ok2"})
    out = store.read_all()
    assert [e["id"] for e in out] == ["ok1", "ok2"]


def test_replay_empty_returns_empty_state(store):
    state = store.replay(lambda s, e: s.update({"unused": True}))
    assert state == {}


def test_replay_folds_events_into_state(store):
    # Mini events: create + delete
    store.append({"action": "create", "id": "a", "value": 1})
    store.append({"action": "create", "id": "b", "value": 2})
    store.append({"action": "delete", "id": "a"})

    def fold(state, e):
        eid = e.get("id")
        if e.get("action") == "create":
            state[eid] = {"id": eid, "value": e.get("value")}
        elif e.get("action") == "delete":
            state.pop(eid, None)

    state = store.replay(fold)
    assert "a" not in state
    assert state["b"]["value"] == 2


def test_replay_swallows_fold_exceptions(store):
    store.append({"id": "ok", "n": 5})
    store.append({"id": "boom", "n": "not-int"})  # каст int() сломает
    store.append({"id": "ok2", "n": 10})

    def fold(state, e):
        # Бросит на "boom" entry
        state[e["id"]] = int(e["n"])

    state = store.replay(fold)
    assert state["ok"] == 5
    assert state["ok2"] == 10
    assert "boom" not in state


def test_replay_uses_state_factory(store):
    store.append({"add": 5})
    store.append({"add": 3})

    def fold(state, e):
        state["sum"] += e.get("add", 0)

    state = store.replay(fold, state_factory=lambda: {"sum": 0})
    assert state["sum"] == 8


def test_log_prefix_used_in_warnings(tmp_path, caplog):
    """log_prefix отображается в warning при IO failure."""
    # Невалидный путь (директория не существует)
    bad_path = tmp_path / "nope" / "deep.jsonl"
    s = JsonlStore(bad_path, log_prefix="my_module")
    import logging
    with caplog.at_level(logging.WARNING):
        s.append({"x": 1})
    assert any("my_module" in r.message for r in caplog.records)
