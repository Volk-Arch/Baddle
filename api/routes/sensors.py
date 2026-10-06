"""Sensor routes: event stream, voice, radio, drive session, book feed."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from .._core import get_runtime
from house.swallow import swallowed

bp = Blueprint("sensors", __name__)

@bp.route("/api/stream/events")
def api_stream_events():
    """SSE: substrate events → frontend eventBus; heartbeat 15 s."""
    import json as _json
    import queue as _queue
    rt = get_runtime()
    q: _queue.Queue = _queue.Queue(maxsize=200)
    rt._event_subscribers.append(q)

    def stream():
        try:
            yield "retry: 3000\n\n"
            yield ": connected\n\n"
            while True:
                try:
                    evt = q.get(timeout=15.0)
                except _queue.Empty:
                    yield ": ping\n\n"
                    continue
                yield f"data: {_json.dumps(evt, ensure_ascii=False)}\n\n"
        finally:
            try:
                rt._event_subscribers.remove(q)
            except ValueError:
                swallowed()

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@bp.route("/api/voice/say", methods=["POST"])
def api_voice_say():
    """{"text"} → piper WAV (16-bit mono, the mouth's rate); prosody from state (arousal → tempo, valence → f0)."""
    import io as _io
    from scipy.io import wavfile as _wavfile
    from speech.mouth import substrate_voice_params
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    rt = get_runtime()
    vp = substrate_voice_params(rt.loop.state)
    import numpy as _np
    f0 = float(vp["f0"]); rate = float(vp["rate"])
    from speech import mouth as piper_voice
    if not piper_voice.available():
        return jsonify({"ok": False, "error": "рта нет: piper не установлен (speech/mouth)"}), 503
    try:
        sr_out, wave = piper_voice.synthesize(text, f0=f0, rate=rate)
    except Exception as e:
        return jsonify({"ok": False, "error": f"synthesis failed: {e}"}), 500
    wave = _np.asarray(wave)
    if wave.size == 0:
        return jsonify({"ok": False, "error": "empty waveform"}), 500
    # echo gate: the ear is deaf for the playback + tail
    try:
        rt.ear._mark_speaking(wave.size / float(sr_out))
        rt.ear._note_own_voice(wave)
    except Exception:
        swallowed()
    peak = float(_np.max(_np.abs(wave))) or 1.0
    pcm = (wave / peak * 0.85 * 32767).astype(_np.int16)
    buf = _io.BytesIO()
    _wavfile.write(buf, sr_out, pcm)
    buf.seek(0)
    return Response(buf.read(), mimetype="audio/wav")


def _radio_dir():
    """Project-root `radio/`, created on demand."""
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "radio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _radio_files():
    return sorted(p.name for p in _radio_dir().iterdir()
                  if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a"))


def _radio_state(rt):
    feed = rt.ear._radio_feed
    running = feed is not None and feed.running
    return {
        "files": _radio_files(),
        "running": bool(running),
        "playing": (feed.label if running else None),
    }


@bp.route("/api/sensor/radio", methods=["GET", "POST"])
def api_sensor_radio():
    """GET → {files, running, playing}; POST {"action": "play", "name"} | {"action": "stop"}."""
    rt = get_runtime()
    if request.method == "GET":
        return jsonify({"ok": True, **_radio_state(rt)})
    data = request.get_json(silent=True) or {}
    action = str(data.get("action") or "").lower()
    if action == "stop":
        rt.ear.stop_radio()
        return jsonify({"ok": True, **_radio_state(rt)})
    if action == "play":
        name = str(data.get("name") or "").strip()
        if not name or name not in _radio_files():
            return jsonify({"ok": False, "error": "unknown file"}), 400
        feed = rt.ear.tune_radio(str(_radio_dir() / name), loop=bool(data.get("loop", True)))
        if feed is None:
            return jsonify({"ok": False, "error": rt.ear._radio_error}), 400
        feed.label = name
        return jsonify({"ok": True, **_radio_state(rt)})
    return jsonify({"ok": False, "error": "action must be play / stop"}), 400


@bp.route("/api/sensor/radio/upload", methods=["POST"])
def api_sensor_radio_upload():
    """Multipart `file` → radio library."""
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"ok": False, "error": "no file"}), 400
    from werkzeug.utils import secure_filename
    name = secure_filename(f.filename)
    if not name:
        return jsonify({"ok": False, "error": "bad filename"}), 400
    from pathlib import Path
    if Path(name).suffix.lower() not in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
        return jsonify({"ok": False, "error": "audio files only (wav/mp3/flac/ogg/m4a)"}), 400
    try:
        f.save(str(_radio_dir() / name))
    except Exception as e:
        return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 400
    return jsonify({"ok": True, "name": name, **_radio_state(get_runtime())})


# ── drive: live world, record or stereo camera — one route
@bp.route("/api/sim/drive/start", methods=["POST"])
def api_sim_drive_start():
    """Body: {source: "camera" (index) | "record" (record, n, loop) | none — the live world (duration_s, fps, spawn,
    carla_port); restart}; one session at a time, each source at its own pace."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    existing = rt._drive_run
    if existing is not None and existing.running:
        if not data.get("restart"):
            return jsonify({"ok": True, "already_running": True})
        existing.stop()
    # органу не дано знать, откуда пара
    if data.get("source") == "camera":
        from world.sources import StereoCamRun
        try:
            run = StereoCamRun(rt, index=data.get("index"))
        except (RuntimeError, ValueError) as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        rt._drive_run = run
        run.start()
        return jsonify({"ok": True, "mode": "stereo_cam",
                        "fov_deg": run.law["fov_deg"], "baseline": run.law["baseline"]})
    if data.get("source") == "record":
        from world.sources import ReplayRun
        try:
            run = ReplayRun(rt, name=data.get("record"),
                            loop=bool(data.get("loop", True)),
                            n=data.get("n"))
        except (FileNotFoundError, ValueError) as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        rt._drive_run = run
        run.start()
        return jsonify({"ok": True, "mode": "replay", "record": run.name, "n": run.rec.n})
    from world.sources import FreeRun
    run = FreeRun(
        rt,
        duration_s=data.get("duration_s"),
        world_kw={"spawn": data.get("spawn"), "carla_port": data.get("carla_port")},
        # 20 fps holds in sync mode, 30 does not
        fps=float(data.get("fps") or 20.0))
    rt._drive_run = run
    run.start()
    return jsonify({"ok": True, "mode": "free_run", "duration_s": run.duration_s})


@bp.route("/api/sim/drive/stop", methods=["POST"])
def api_sim_drive_stop():
    """→ the final state."""
    rt = get_runtime()
    run = rt._drive_run
    if run is None:
        return jsonify({"ok": True, "was_running": False})
    was = run.running
    run.stop()
    return jsonify({"ok": True, "was_running": was, **run.state()})


@bp.route("/api/sim/drive/frame.jpg")
def api_sim_drive_frame():
    """Latest POV JPEG (UI chains via <img>.onload — MJPEG would hold a worker thread)."""
    import time as _time
    rt = get_runtime()
    run = rt._drive_run
    if run is None:
        return Response(b"", status=404)
    ring = run.ring
    if ring is not None:                                   # the host encodes
        ring.set_view_wanted()
        jpg = ring.read_jpeg()
        if jpg is None:
            return Response(b"", status=404)               # JS retries
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
    run._jpeg_wanted = _time.time()
    jpg = run._last_jpeg                                   # no encode in the request path
    if jpg is None:
        jpg = run.jpeg_frame()                            # until the sidecar primes it
    if jpg is None:
        return Response(b"", status=404)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/sim/drive/state")
def api_sim_drive_state():
    """running · error · paired (`_RunBase.state`)."""
    rt = get_runtime()
    run = rt._drive_run
    if run is None:
        return jsonify({"ok": True, "running": False})
    st = run.state()
    return jsonify({"ok": True, **st})


@bp.route("/api/book/feed", methods=["POST"])
def api_book_feed():
    """{text, source?, max_sentences?} → the ear → {ok, count, source}."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    source = str(data.get("source", "book"))
    max_sentences = max(1, min(2000, int(data.get("max_sentences", 500))))
    rt = get_runtime()
    count = rt.ear.ingest_book(text, source=source, max_sentences=max_sentences)
    try:
        rt.save()
    except Exception:
        swallowed()
    return jsonify({"ok": True, "count": count, "source": source})
