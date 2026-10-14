"""Фоновые потоки-демоны дома: автосохранение и часы стенки; `start_*` идемпотентны. Потоки держат только время и
сохранение — состояние принадлежит рантайму."""

from __future__ import annotations

import threading
import time as _time
from typing import TYPE_CHECKING
from house.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from house.runtime import Runtime


# ── Auto-save daemon ──


def start_auto_save(rt: "Runtime", interval_seconds: float = 300.0) -> None:
    if rt._save_thread is not None and rt._save_thread.is_alive():
        return
    rt.auto_save_interval_seconds = float(max(10.0, interval_seconds))
    rt._save_stop_event = threading.Event()

    def _loop() -> None:
        rt._save_stop_event.wait(timeout=rt.auto_save_interval_seconds)
        while not rt._save_stop_event.is_set():
            try:
                rt.save()
            except Exception:
                swallowed()
            rt._save_stop_event.wait(
                timeout=rt.auto_save_interval_seconds,
            )

    rt._save_thread = threading.Thread(
        target=_loop, daemon=True, name="baddle-auto-save",
    )
    rt._save_thread.start()


def stop_auto_save(rt: "Runtime") -> None:
    if rt._save_stop_event is not None:
        rt._save_stop_event.set()
    rt._save_thread = None


# ── Часы стенки ──


def start_wall_clock(rt: "Runtime") -> None:
    """Часы, когда мира нет; мир с кадрами держит часы сам — у времени один источник."""
    if rt._clock_thread is not None and rt._clock_thread.is_alive():
        return
    rt._clock_stop = threading.Event()

    def _loop() -> None:
        last = _time.monotonic()
        while not rt._clock_stop.is_set():
            now = _time.monotonic()
            owner = rt.clock_owner
            wait = rt.MOMENT_S                     # мир держит часы — стенка лишь смотрит, не кончился ли он
            if owner is None or not owner.is_alive():
                try:
                    wait = rt.live(now - last)
                except Exception:
                    swallowed()
            last = now
            rt._clock_stop.wait(max(0.0, wait))

    rt._clock_thread = threading.Thread(target=_loop, daemon=True, name="baddle-wall-clock")
    rt._clock_thread.start()


def stop_wall_clock(rt: "Runtime") -> None:
    if rt._clock_stop is not None:
        rt._clock_stop.set()
    rt._clock_thread = None
