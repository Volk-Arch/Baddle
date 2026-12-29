"""Sensor routes for Baddle-Zero: SSE, raw wave audio, radio, 10D crystal/V1, Baddle World & REWIND."""
from __future__ import annotations

from base64 import b64encode
import io
import json
import queue

from flask import Blueprint, Response, jsonify, request
import numpy as np
from scipy.io import wavfile

from speech.mouth import wav_bytes
from world.branches import branches, checkpoint, restore, session_lock
from .._core import get_runtime

bp = Blueprint("sensors", __name__)


@bp.route("/api/stream/events")
def api_stream_events():
    rt = get_runtime()
    q: queue.Queue = queue.Queue(maxsize=200)
    rt.subscribe(q)

    def stream():
        try:
            yield "retry: 3000\n\n: connected\n\n"
            while True:
                try:
                    evt = q.get(timeout=15.0)
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
        finally:
            rt.unsubscribe(q)

    return Response(stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@bp.route("/api/voice/wave_audio", methods=["POST"])
def api_voice_wave_audio():
    rt = get_runtime()
    sr_out, wave = rt.hear_wave_thought()
    wave = np.asarray(wave, dtype=np.float32)
    if wave.size == 0:
        return jsonify({"ok": False, "error": "empty wave audio"}), 404
    return Response(wav_bytes(sr_out, wave), mimetype="audio/wav")


@bp.route("/api/audio/feed", methods=["POST"])
def api_audio_feed():
    rt = get_runtime()
    raw = request.files["file"].read() if "file" in request.files else request.get_data()
    if not raw:
        return jsonify({"ok": False, "error": "empty audio payload"}), 400
    try:
        sr_in, x = wavfile.read(io.BytesIO(raw))
    except Exception as e:
        return jsonify({"ok": False, "error": f"bad wav: {e}"}), 400
    if not x.size or not np.isfinite(x).all():
        return jsonify({"ok": False, "error": "invalid audio samples"}), 400
    if x.dtype.kind in "iu":
        scale = 2.0 ** (np.iinfo(x.dtype).bits - 1)
        x = (x.astype(np.float64) - (scale if x.dtype.kind == "u" else 0.0)) / scale
    source = str(request.args.get("source", "microphone"))
    res = rt.hear_audio(x, sr=int(sr_in), source=source)
    return jsonify({"ok": True, **res})


@bp.route("/api/radio/start", methods=["POST"])
def api_radio_start():
    from world.radio import RadioFeed

    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    source = str(data.get("source") or "").strip()
    if not source:
        return jsonify({"ok": False, "error": "source required"}), 400
    if rt.radio_feed is not None and rt.radio_feed.is_alive():
        rt.radio_feed.stop()
    feed = RadioFeed(rt, source=source, chunk_s=float(data.get("chunk_s", 0.12)),
                     realtime=bool(data.get("realtime", True)), loop=bool(data.get("loop", False)))
    rt.radio_feed = feed
    feed.start()
    return jsonify({"ok": True, **feed.state()})


@bp.route("/api/radio/stop", methods=["POST"])
def api_radio_stop():
    rt = get_runtime()
    if rt.radio_feed is None:
        return jsonify({"ok": True, "running": False})
    rt.radio_feed.stop()
    return jsonify({"ok": True, **rt.radio_feed.state()})


@bp.route("/api/radio/state")
def api_radio_state():
    rt = get_runtime()
    return jsonify({"ok": True, "running": False} if rt.radio_feed is None else {"ok": True, **rt.radio_feed.state()})


@bp.route("/api/mind/crystal.jpg")
def api_mind_crystal():
    return Response(get_runtime().crystal_jpeg(size=240), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/mind/imagery.jpg")
def api_mind_imagery():
    return Response(get_runtime().imagine_jpeg(out_size=192), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.get("/api/mind/expectation")
def api_mind_expectation():
    rt = get_runtime()
    with rt._core:
        zc = rt.core
        wave = zc.mismatch
        jpeg = rt.imagery.imagine_jpeg(wave, out_size=192)
        rms = float(wave.norm().item()) * zc.x_min
    return jsonify(image="data:image/jpeg;base64," + b64encode(jpeg).decode("ascii"),
                   rms=rms, heat=0.0, confirmed_energy=0.0), 200, {"Cache-Control": "no-store"}


@bp.route("/api/mind/state")
def api_mind_state():
    rt = get_runtime()
    with rt._core:
        zc = rt.core
        return jsonify({
            "ok": True,
            "steps": int(zc.steps),
            "lived_to": round(float(zc.lived_to), 2),
            "w_mass": round(float(zc.mass()), 5),
            "h_rms": round(float(zc.H.norm().item()) * zc.x_min, 4),
            "mismatch_rms": round(float(zc.mismatch.norm().item()) * zc.x_min, 4),
            "audio_traces": int(rt.cortex.traces),
            "visual_traces": len(rt.imagery._seen_keys),
            "sleep_pressure": round(float(rt.night.pressure(zc.mass())), 2),
        })


@bp.route("/api/sim/drive/start", methods=["POST"])
def api_sim_drive_start():
    with session_lock:
        return _start()


def _start():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict) or data.get("source") not in ("room", "world", "camera"):
        return jsonify(ok=False, error="Поддерживаются источники: room | world | camera"), 400
    is_world = data.get("source") in ("room", "world")
    if is_world:
        from world.room_link import PHYSICS_HZ, SITES
        spawn = data.get("spawn", "continue")
        if spawn not in ("continue", *SITES):
            return jsonify(ok=False, error="Нет такой стартовой точки"), 400
        pace = data.get("pace", "realtime")
        if not isinstance(pace, str) or pace not in ("realtime", "adaptive", "lockstep"):
            return jsonify(ok=False, error="Для pace укажите realtime, adaptive или lockstep"), 400
    rt = get_runtime()
    existing = rt.drive_run
    if existing is not None and existing.is_alive():
        if not data.get("restart"):
            return jsonify({"ok": True, "already_running": True})
        existing.stop()
        if existing.is_alive():
            return jsonify({"ok": False, "error": "Предыдущий источник ещё останавливается"}), 409
    if data.get("source") == "camera":
        from world.sources import StereoCamRun
        try:
            run = StereoCamRun(rt, index=data.get("index"))
        except (RuntimeError, ValueError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        run.start()
        return jsonify({"ok": True, "mode": "stereo_cam"})

    from world.room import RoomRun
    try:
        run = RoomRun(rt, spawn=spawn, fork=data.get("fork") is True,
                      continuous=pace != "lockstep", wall_hz=None if pace == "adaptive" else PHYSICS_HZ)
    except (OSError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    run.start()
    return jsonify({"ok": True, "mode": "room", "pace": pace})


@bp.route("/api/sim/drive/stop", methods=["POST"])
def api_sim_drive_stop():
    with session_lock:
        rt = get_runtime()
        run = rt.drive_run
        if run is None:
            return jsonify({"ok": True, "was_running": False})
        was = run.is_alive()
        run.stop()
        return jsonify({"ok": True, "was_running": was, **_drive_state(run)})


def _drive_state(run):
    st = run.state()
    if st.get("mode") == "room" and run.rewind is not None:
        st["has_audio"] = run.rewind.has_audio()
    return st


@bp.route("/api/sim/drive/frame.jpg")
def api_sim_drive_frame():
    run = get_runtime().drive_run
    jpg = None if run is None else run.jpeg_frame()
    if jpg is None:
        return Response(b"", status=404)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/sim/drive/state")
def api_sim_drive_state():
    run = get_runtime().drive_run
    if run is None:
        return jsonify({"ok": True, "running": False})
    return jsonify({"ok": True, **_drive_state(run)})


def _room_archive():
    run = get_runtime().drive_run
    return None if run is None else run.rewind


@bp.get("/api/sim/rewind/archive")
def api_rewind_download():
    from api.rewind_export import export_html
    archive = _room_archive()
    frames = archive.snapshot() if archive is not None else ()
    if not frames:
        return Response(status=404)
    return Response(export_html(frames), mimetype="text/html", headers={
        "Content-Disposition": 'attachment; filename="Baddle-REWIND.html"', "Cache-Control": "no-store"})


@bp.get("/api/sim/rewind/audio/<int:first>/<int:last>")
def api_rewind_audio(first, last):
    from world.rewind import PCM_RATE
    if first > last:
        return jsonify(ok=False), 400
    archive = _room_archive()
    frames = () if archive is None else archive.snapshot()
    clip = [f for f in frames if first <= f.seq <= last]
    if len(clip) != last - first + 1 or not any(f.pcm for f in clip):
        return jsonify(ok=False), 404
    reply = jsonify(audioRate=PCM_RATE, audioChannels=[f.audio_channels for f in clip],
                    pcm=[b64encode(f.pcm).decode("ascii") if f.pcm else None for f in clip])
    reply.headers["Cache-Control"] = "no-store"
    return reply


@bp.get("/api/sim/rewind/assembly")
def api_rewind_assembly():
    from world.assembly import evidence
    archive = _room_archive()
    return jsonify(ok=True, service=evidence(archive.snapshot()) if archive else None)


@bp.get("/api/sim/rewind/<int:camera>/<int:seq>.jpg")
def api_rewind_frame(camera, seq):
    archive = _room_archive()
    jpg = archive.jpeg(camera, seq) if archive is not None and camera in (0, 1) else None
    if jpg is None:
        return Response(status=404)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.get("/api/sim/rewind/body/<int:seq>")
def api_rewind_body(seq):
    archive = _room_archive()
    frame = archive.exposure(seq) if archive is not None else None
    if frame is None:
        return jsonify(ok=False), 404
    return jsonify(ok=True, telemetry=frame.telemetry)


@bp.get("/api/sim/rewind/<int:camera>/history")
def api_rewind_history(camera):
    archive = _room_archive()
    if archive is None or camera not in (0, 1):
        return jsonify(ok=False), 404
    x, y = [request.args.get(k, -1.0, type=float) for k in ("x", "y")]
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return jsonify(ok=False, error="x, y ∈ [0, 1]"), 400
    return jsonify(ok=True, changes=archive.history(camera, x, y, request.args.get("seq", type=int)))


@bp.get("/api/sim/world/branches")
def api_world_branches():
    rt = get_runtime()
    return jsonify(ok=True, names=branches(rt), saved=rt.world_state is not None)


@bp.post("/api/sim/world/branches")
def api_world_checkpoint():
    rt = get_runtime()
    with session_lock:
        if not rt.world_state:
            return jsonify(ok=False, error="Сначала запустите Baddle World и дождитесь первого кадра"), 409
        try:
            return jsonify(ok=True, name=checkpoint(rt))
        except OSError as exc:
            return jsonify(ok=False, error=str(exc)), 500


@bp.post("/api/sim/world/restore")
def api_world_restore():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(ok=False, error="Нужно имя сохранения"), 400
    rt = get_runtime()
    with session_lock:
        try:
            backup = restore(rt, data.get("name"))
        except ValueError as exc:
            return jsonify(ok=False, error=str(exc)), 404
        except RuntimeError as exc:
            return jsonify(ok=False, error=str(exc)), 409
        except OSError as exc:
            return jsonify(ok=False, error=str(exc)), 500
        return jsonify(ok=True, backup=backup, saved=rt.world_state is not None)
