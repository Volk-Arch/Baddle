"""Standalone two-camera player. No network, server, session data or external assets."""
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from world.rewind import PCM_RATE, Rewind
from world.assembly import evidence
from world.room_link import DT

ROOT = Path(__file__).resolve().parent


def export_html(frames, *, caption="", single=False, dt=DT, eye=False):
    # Send incrementally so downloading a minute of footage does not triple memory use.
    yield b"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';img-src data:;script-src 'unsafe-inline';style-src 'unsafe-inline'">
<title>Baddle World / REWIND</title>
<style>
body{margin:24px auto;padding:0 10px;max-width:960px;background:#0a0a0f;font-family:system-ui,sans-serif;
--text:#e4e4e7;--text-muted:#b1b2ba;--border:#34343a;--font-mono:monospace}
"""
    yield (ROOT / "static/rewind.css").read_bytes()
    yield b"</style><body>"
    yield (ROOT / "templates/rewind.html").read_bytes()
    yield b'<script type="application/json" id="rw-record">'
    meta = dict(first=frames[0].seq, dt=dt, single=single, width=Rewind.WIDTH, height=Rewind.HEIGHT,
                service=evidence(frames), caption=caption)
    if eye:
        meta["eye"] = True
    if not single and any(f.pcm for f in frames):
        meta["audioRate"] = PCM_RATE
    yield json.dumps(meta).replace("<", "\\u003c").encode("ascii")[:-1] + b',"frames":['
    for i, f in enumerate(frames):
        if i:
            yield b","
        frame = dict(views=[None if single and j==0 else b64encode(jpg).decode("ascii") for j,jpg in enumerate(f.views)],
                     changes=[[] if single and j==0 else np.flatnonzero(mask).tolist()
                              for j,mask in enumerate(f.changes)], telemetry=None if single else f.telemetry)
        if not single and f.pcm:
            frame["pcm"] = b64encode(f.pcm).decode("ascii")
            if f.audio_channels == 2:
                frame["audioChannels"] = 2
        yield json.dumps(frame, allow_nan=False).replace("<", "\\u003c").encode("ascii")
    yield b"]}</script><script>"
    yield (ROOT / "static/rewind.js").read_bytes()
    yield b"</script></body></html>"
