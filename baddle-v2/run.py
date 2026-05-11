"""Launcher для baddle-v2 Flask UI.

Run: `python baddle-v2/run.py` from repo root, OR `python run.py` from baddle-v2/.

Background auto-tick (5 Hz) starts automatically — substrate continuously
settles regardless of UI activity, like V1.
"""

import os
import sys

# Ensure baddle-v2/ on sys.path (так чтобы `from api.app import app` работало)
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
        "--tick-hz", type=float, default=5.0,
        help="Background tick rate (Hz). Default 5 = 200ms интервал.",
    )
    args = parser.parse_args()

    # Eagerly create runtime + start background tick before Flask serves
    rt = get_runtime()
    rt.start_auto_tick(interval_seconds=1.0 / max(0.1, args.tick_hz))

    try:
        app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    finally:
        rt.stop_auto_tick()
