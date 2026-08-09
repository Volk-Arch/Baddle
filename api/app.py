"""Flask app для V2 UI — thin shell.

Creates the Flask app + audio websocket, then registers the domain route
blueprints in api/routes/*. Handlers live there; the shared Runtime singleton
lives in api/_core.py (`get_runtime`, re-exported here for run.py).

Run: `python run.py` from repo root.
"""

from __future__ import annotations

from flask import Flask, render_template
from flask_sock import Sock

from ._core import get_runtime  # noqa: F401  — re-export: run.py imports it от here

app = Flask(__name__)
# DEV: never cache static assets. Igor edits JS/CSS live; a stale cached sim_drive.js once showed the OLD
# curvature sign long after the fix landed on disk. 0 → the browser revalidates every load (304 if unchanged),
# so a plain reload always picks up the latest file — no more «всё ещё показывает старое» from cache.
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
sock = Sock(app)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@sock.route("/ws/audio")
def ws_audio(ws):
    """WebSocket — continuous mic stream. Frontend sends Float32 samples
    binary каждые ~100ms. Backend feeds к cortical_audio_adapter slot [11,19)
    + body blend per chunk. Replaces /api/sensor/audio POST loop с persistent
    streaming connection — substrate hears spectral evolution real-time.

    Wire protocol:
      Client → server: binary Float32Array buffer (256-512 samples typical).
      Server → client: optional JSON {ok, slot_phases} after encode (skip
                       для bandwidth, client doesn't need feedback).
    """
    import numpy as _np
    rt = get_runtime()
    try:
        while True:
            msg = ws.receive()
            if msg is None:
                break
            if isinstance(msg, (bytes, bytearray)):
                try:
                    samples = _np.frombuffer(msg, dtype=_np.float32)
                    if samples.size > 0:
                        # streaming=True → frames accrue into sound events and a
                        # whole heard sound is stored on its offset (VAD); the live
                        # mic now remembers. See process/sound_memory (SoundMemory).
                        rt.feed_audio(samples, streaming=True)
                except Exception:
                    swallowed()
            # Text messages ignored (could carry control commands later)
    except Exception:
        swallowed()


# Mount every domain blueprint. Imported after `app` exists; route handlers
# only need get_runtime (от _core), so there is no import cycle.
from .routes import (  # noqa: E402
    chat, config, think, wave, sensors, memory, persist,
    goals, tasks, history, planning, insights, tools, voxel,
)
from utils.swallow import swallowed

for _bp_mod in (chat, config, think, wave, sensors, memory, persist,
                goals, tasks, history, planning, insights, tools, voxel):
    app.register_blueprint(_bp_mod.bp)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
