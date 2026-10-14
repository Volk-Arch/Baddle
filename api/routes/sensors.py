"""Sensor routes: event stream, voice, drive session, book feed."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from .._core import get_runtime

bp = Blueprint("sensors", __name__)

@bp.route("/api/stream/events")
def api_stream_events():
    """SSE: substrate events → frontend eventBus; heartbeat 15 s."""
    import json as _json
    import queue as _queue
    rt = get_runtime()
    q: _queue.Queue = _queue.Queue(maxsize=200)
    rt.subscribe(q)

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
            rt.unsubscribe(q)                              # снимает лишь своего: не бросает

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
    """{"text"} → piper WAV (16-bit mono, the mouth's rate), neutral voice."""
    import io as _io
    from scipy.io import wavfile as _wavfile
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    import numpy as _np
    from speech import mouth as piper_voice
    if not piper_voice.available():
        return jsonify({"ok": False, "error": "рта нет: piper не установлен (speech/mouth)"}), 503
    try:
        sr_out, wave = piper_voice.synthesize(text)
    except Exception as e:
        return jsonify({"ok": False, "error": f"synthesis failed: {e}"}), 500
    wave = _np.asarray(wave)
    if wave.size == 0:
        return jsonify({"ok": False, "error": "empty waveform"}), 500
    peak = float(_np.max(_np.abs(wave))) or 1.0
    pcm = (wave / peak * 0.85 * 32767).astype(_np.int16)
    buf = _io.BytesIO()
    _wavfile.write(buf, sr_out, pcm)
    buf.seek(0)
    return Response(buf.read(), mimetype="audio/wav")


# ── drive: live world, record or stereo camera — one route
@bp.route("/api/sim/drive/start", methods=["POST"])
def api_sim_drive_start():
    """Body: {source: "camera" (index) | "record" (record — required, n, loop) | none — the live world (duration_s, fps,
    spawn, carla_port); restart}; one session at a time, each source at its own pace; a run declares itself on start."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    existing = rt.drive_run
    if existing is not None and existing.is_alive():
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
        run.start()
        return jsonify({"ok": True, "mode": "stereo_cam",
                        "fov_deg": run.law["fov_deg"], "baseline": run.law["baseline"]})
    if data.get("source") == "record":
        from world.sources import ReplayRun
        if not data.get("record"):
            return jsonify({"ok": False, "error": "record required"}), 400
        try:
            run = ReplayRun(rt, name=data["record"],
                            loop=bool(data.get("loop", True)),
                            n=data.get("n"))
        except (FileNotFoundError, ValueError) as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        run.start()
        return jsonify({"ok": True, "mode": "replay", "record": run.name, "n": run.rec.n})
    from world.sources import FreeRun
    run = FreeRun(rt, duration_s=data.get("duration_s"),
                  fps=float(data.get("fps") or 20.0),                 # 20 fps holds in sync mode, 30 does not
                  spawn=data.get("spawn"), carla_port=data.get("carla_port"))
    run.start()
    return jsonify({"ok": True, "mode": "free_run", "duration_s": run.duration_s})


@bp.route("/api/sim/drive/stop", methods=["POST"])
def api_sim_drive_stop():
    """→ the final state."""
    rt = get_runtime()
    run = rt.drive_run
    if run is None:
        return jsonify({"ok": True, "was_running": False})
    was = run.is_alive()
    run.stop()
    return jsonify({"ok": True, "was_running": was, **run.state()})


@bp.route("/api/sim/drive/frame.jpg")
def api_sim_drive_frame():
    """Latest POV JPEG (UI chains via <img>.onload — MJPEG would hold a worker thread); the live host encodes, a record or
    the camera encode on request, once per new frame."""
    rt = get_runtime()
    run = rt.drive_run
    if run is None:
        return Response(b"", status=404)
    ring = run.ring
    if ring is not None:                                   # the host encodes
        ring.set_view_wanted()
        jpg = ring.read_jpeg()
        if jpg is None:
            return Response(b"", status=404)               # JS retries
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
    jpg = run.jpeg_frame()
    if jpg is None:
        return Response(b"", status=404)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/sim/drive/state")
def api_sim_drive_state():
    """running · error · paired (`_RunBase.state`)."""
    rt = get_runtime()
    run = rt.drive_run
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
    if source in ("user_message", "settled_thought"):              # голос эпизода — его провенанс у рта
        return jsonify({"ok": False, "error": "голос собеседника и свой — не книга"}), 400
    max_sentences = max(1, min(2000, int(data.get("max_sentences", 500))))
    rt = get_runtime()
    count = int(rt.hear(text, source=source, max_sentences=max_sentences)["sentences"])   # звучит в часах мира; связку пишет автосейв
    return jsonify({"ok": True, "count": count, "source": source})
