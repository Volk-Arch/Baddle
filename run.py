"""Launcher for the Flask UI: `python run.py` from the repo root.

Часы стенки стартуют сами: пока мира с кадрами нет, субстрат живёт временем стенки (`house/clocks.start_wall_clock`);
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
        help="Auto-save interval, s (default 60; 0 — off). The bundle is written only by the autosave, the exit save "
             "and /api/save.",
    )
    args = parser.parse_args()

    # Create the runtime (it auto-loads the previous session's bundle) and start the wall clock before Flask serves.
    rt = get_runtime()
    rt.start_wall_clock()
    if args.save_interval > 0:
        rt.start_auto_save(interval_seconds=args.save_interval)

    try:
        app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    finally:
        rt.stop_wall_clock()
        rt.stop_auto_save()
        r = rt.save()                              # exit save; `save` never raises
        if not r["ok"]:
            print(f"[baddle] exit save failed: {r['error']}", file=sys.stderr)
