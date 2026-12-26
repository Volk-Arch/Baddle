"""Launcher for the Flask UI: `python run.py` from the repo root.

Часы стенки стартуют сами: пока мира с кадрами нет, субстрат живёт временем стенки (`Runtime.start_wall_clock`);
прогон руля, запись или камера держат часы своими кадрами.
"""

import os
import sys

from api._core import get_runtime
from api.app import app


if __name__ == "__main__":
    import argparse
    from world.room_link import SITES

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--room", action="store_true", help="Start at the table in a new scene.")
    parser.add_argument("--online", action="store_true", help="Enable public HTTPS at the library keyboards.")
    parser.add_argument("--feed", action="store_true", help="With --online, begin a public information programme at the terminal.")
    parser.add_argument("--wander", action="store_true", help="Allow longer motor trials during sensory repetition.")
    parser.add_argument("--world", nargs="?", const="continue", choices=("continue", *SITES),
                        help="Start Baddle World. Resume saved physics by default.")
    parser.add_argument(
        "--save-interval", type=float, default=60.0,
        help="Auto-save interval, s (default 60; 0 — off). The bundle is written only by the autosave, the exit save "
             "and /api/save.",
    )
    args = parser.parse_args()
    if args.online:
        os.environ["BADDLE_WORLD_WEB"] = "1"
    if args.feed:
        if os.environ.get("BADDLE_WORLD_WEB")!="1":
            parser.error("--feed requires --online")
        os.environ["BADDLE_WORLD_FEED"]="1"
    if args.wander:
        os.environ["BADDLE_WANDER"] = "1"

    # Create the runtime (it auto-loads the previous session's bundle) and start the wall clock before Flask serves.
    rt = get_runtime()
    if args.room or args.world:
        from world.room import RoomRun
        RoomRun(rt, spawn=args.world or "home").start()
    rt.start_wall_clock()
    if args.save_interval > 0:
        rt.start_auto_save(interval_seconds=args.save_interval)

    try:
        app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    finally:
        rt.stop_wall_clock()
        rt.stop_auto_save()
        if rt.drive_run is not None and rt.drive_run.is_alive():
            rt.drive_run.stop()
        r = rt.save()                              # exit save; `save` never raises
        if not r["ok"]:
            print(f"[baddle] exit save failed: {r['error']}", file=sys.stderr)
