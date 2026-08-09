"""Background daemons — auto-save + auto-tick (extracted 2026-05-15).

Per logic audit (2026-05-15) finding G — threading plumbing
moved off the Runtime class. Daemons are pure orchestration around
`rt.save()` / `rt.tick(1)`; the lifecycle handles live as functions
taking runtime as arg. Runtime still owns the `_save_thread`,
`_tick_thread`, stop-event, paused-flag fields (state ownership stays
there); daemons module touches them через rt reference.

Both start_* functions idempotent (no-op если thread already alive).
Daemon threads — process exit terminates without explicit stop. Tests
typically skip (explicit `.save()` / `.tick()` calls in roundtrip).
"""

from __future__ import annotations

import threading
import time as _time
from typing import TYPE_CHECKING
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# ── Auto-save daemon ─────────────────────────────────────────────────────


def start_auto_save(rt: "Runtime", interval_seconds: float = 300.0) -> None:
    """Spawn daemon thread saving substrate каждые N seconds.

    Idempotent — no-op если уже running. Default 5 min. Call от run.py;
    tests typically skip (explicit .save() в roundtrip suites).
    """
    if rt._save_thread is not None and rt._save_thread.is_alive():
        return
    rt.auto_save_interval_seconds = float(max(10.0, interval_seconds))
    rt._save_stop_event = threading.Event()

    def _loop() -> None:
        # Initial delay so first save isn't competing с startup ticks
        rt._save_stop_event.wait(timeout=rt.auto_save_interval_seconds)
        while not rt._save_stop_event.is_set():
            try:
                rt.save()
            except Exception:
                swallowed()  # don't kill the thread on single failure
            rt._save_stop_event.wait(
                timeout=rt.auto_save_interval_seconds,
            )

    rt._save_thread = threading.Thread(
        target=_loop, daemon=True, name="baddle-auto-save",
    )
    rt._save_thread.start()


def stop_auto_save(rt: "Runtime") -> None:
    """Signal background save thread to exit. Daemon — process exit also kills."""
    if rt._save_stop_event is not None:
        rt._save_stop_event.set()
    rt._save_thread = None


# ── Auto-tick daemon ─────────────────────────────────────────────────────


def start_auto_tick(rt: "Runtime", interval_seconds: float = 0.2) -> None:
    """Spawn daemon thread that calls tick(1) каждые interval_seconds.

    Called explicitly от run.py для production — tests don't trigger.
    Idempotent: no-op если thread уже running. Pauses via `pause_tick` /
    `resume_tick` для debugging.
    """
    if rt._tick_thread is not None and rt._tick_thread.is_alive():
        return  # already running
    rt.tick_interval_seconds = interval_seconds
    rt._tick_stop_event = threading.Event()
    rt._tick_paused = False

    def _loop() -> None:
        while not rt._tick_stop_event.is_set():
            if not rt._tick_paused:
                try:
                    rt.tick(1)
                except Exception:
                    swallowed()  # never break thread на single tick failure
            _time.sleep(rt.tick_interval_seconds)

    rt._tick_thread = threading.Thread(
        target=_loop, daemon=True, name="baddle-auto-tick",
    )
    rt._tick_thread.start()


def stop_auto_tick(rt: "Runtime") -> None:
    """Signal background thread to exit. Daemon so process exit kills anyway."""
    if rt._tick_stop_event is not None:
        rt._tick_stop_event.set()
    rt._tick_thread = None


def pause_tick(rt: "Runtime") -> None:
    rt._tick_paused = True


def resume_tick(rt: "Runtime") -> None:
    rt._tick_paused = False


def auto_tick_status(rt: "Runtime") -> dict:
    return {
        "running": (
            rt._tick_thread is not None and rt._tick_thread.is_alive()
        ),
        "paused": rt._tick_paused,
        "interval_seconds": rt.tick_interval_seconds,
    }
