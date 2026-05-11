"""Launcher для baddle-v2 Flask UI.

Run: `python baddle-v2/run.py` from repo root, OR `python run.py` from baddle-v2/.
"""

import os
import sys

# Ensure baddle-v2/ on sys.path (так чтобы `from api.app import app` работало)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from api.app import app  # noqa: E402


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
