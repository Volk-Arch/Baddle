"""Presence gate — _user_present() pauses the DMN's autonomous LLM while the
user is actively interacting (so the single LLM worker serves the chat)."""
import time

from api.runtime import Runtime


def test_user_present_within_window():
    rt = Runtime(auto_load=False)
    rt._user_present_window_seconds = 90.0
    rt._last_user_activity_ts = time.time()
    assert rt._user_present() is True


def test_user_absent_after_window():
    rt = Runtime(auto_load=False)
    rt._user_present_window_seconds = 90.0
    rt._last_user_activity_ts = time.time() - 1000.0
    assert rt._user_present() is False


def test_window_zero_disables_gate():
    rt = Runtime(auto_load=False)
    rt._user_present_window_seconds = 0.0
    rt._last_user_activity_ts = time.time()
    assert rt._user_present() is False  # 0 → DMN always free to run
