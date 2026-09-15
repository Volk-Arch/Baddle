"""Фоновые потоки дома — автосохранение и ЧАСЫ СТЕНКИ.

Потоки держат только время и сохранение; состояние (поля потоков и их стоп-события) принадлежит рантайму.
Оба `start_*` идемпотентны; потоки — демоны, выход процесса их гасит.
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


# ── Часы стенки ──────────────────────────────────────────────────────────


def start_wall_clock(rt: "Runtime") -> None:
    """СТЕНКА — ЧАСЫ СУБСТРАТА, КОГДА МИРА НЕТ (09-15): прожитое время отдаётся полям (`Runtime.live`), и поток спит до их
    следующего мига. Мир с кадрами (руль, запись, камера — `rt._drive_run`) держит часы сам, временем своих кадров, и
    стенка тогда молчит: у времени один источник. ⊗ Прежде — такт 5 Гц: `tick(1)` и сон 0.2 с после него, какова бы ни
    была цена такта, и тот же такт шёл поверх мира со своим временем."""
    if rt._clock_thread is not None and rt._clock_thread.is_alive():
        return
    rt._clock_stop = threading.Event()

    def _loop() -> None:
        last = _time.monotonic()
        while not rt._clock_stop.is_set():
            now = _time.monotonic()
            run = rt._drive_run
            wait = rt.MOMENT_S                     # мир держит часы — стенка лишь смотрит, не кончился ли он
            if run is None or not run.running:
                try:
                    wait = rt.live(now - last)
                except Exception:
                    swallowed()                    # сбой мига виден прибору (`utils.swallow`); время идёт дальше
            last = now
            rt._clock_stop.wait(max(0.0, wait))

    rt._clock_thread = threading.Thread(target=_loop, daemon=True, name="baddle-wall-clock")
    rt._clock_thread.start()


def stop_wall_clock(rt: "Runtime") -> None:
    """Остановить часы стенки. Поток — демон: выход процесса гасит его и так."""
    if rt._clock_stop is not None:
        rt._clock_stop.set()
    rt._clock_thread = None
