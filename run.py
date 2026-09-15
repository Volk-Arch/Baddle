"""Launcher для V2 Flask UI.

Run: `python run.py` from repo root. V2 lives directly at repo root
(moved 2026-05-15); `from api.app import app` works without sys.path
manipulation since repo root is automatically on PYTHONPATH when
launched от there.

Часы стенки стартуют сами: пока мира с кадрами нет, субстрат живёт временем стенки (`api/daemons.start_wall_clock`);
прогон руля, запись или камера держат часы своими кадрами.
"""

import os
import sys

# Ensure repo root on sys.path (safety belt — works regardless of CWD)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from api.app import app, get_runtime  # noqa: E402


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--save-interval", type=float, default=60.0,
        help="Auto-save interval (seconds). Default 60 = 1 минута. Explicit "
             "saves fire after book ingest / chat too. 0 disables.",
    )
    args = parser.parse_args()

    # Eagerly create runtime + start the wall clock before Flask serves.
    # get_runtime() passes auto_load=True so previous session bundle hydrates
    # automatically — friend-opens-2nd-time continuity.
    rt = get_runtime()
    rt.start_wall_clock()
    if args.save_interval > 0:
        rt.start_auto_save(interval_seconds=args.save_interval)

    try:
        app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    finally:
        rt.stop_wall_clock()
        rt.stop_auto_save()
        # Final save on shutdown — best effort; failures non-fatal
        try:
            rt.save()
        except Exception:
            pass
