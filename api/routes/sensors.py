"""Sensor routes: event stream, voice, radio, drive session, book feed."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("sensors", __name__)

@bp.route("/api/stream/events")
def api_stream_events():
    """SSE: push substrate events to the client (the frontend eventBus) as they fire.

    Heartbeat 15 s; the client reconnects via the retry hint.
    """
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
    """The substrate's own voice: text → piper WAV, prosody from the current state (`substrate_voice_params`:
    arousal sets tempo, felt valence the fundamental). The same mouth teaches the ear the sound of the words it
    reads (`process/hearing`). The `X-Baddle-Voice` header exposes the params.

    Body: {"text": "..."}. Returns audio/wav (16-bit mono at the mouth's rate, `piper_voice.SR`).
    """
    import io as _io
    from scipy.io import wavfile as _wavfile
    from core.projections import substrate_voice_params
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    rt = get_runtime()
    vp = substrate_voice_params(rt.loop.state)
    import numpy as _np
    f0 = float(vp["f0"]); rate = float(vp["rate"])
    from process import piper_voice
    if not piper_voice.available():
        return jsonify({"ok": False, "error": "рта нет: piper не установлен (process/piper_voice)"}), 503
    try:
        sr_out, wave = piper_voice.synthesize(text, f0=f0, rate=rate)
    except Exception as e:
        return jsonify({"ok": False, "error": f"synthesis failed: {e}"}), 500
    engine = piper_voice.voice_name()
    wave = _np.asarray(wave)
    if wave.size == 0:
        return jsonify({"ok": False, "error": "empty waveform"}), 500
    # gate the mic for the playback (+ reverb tail) so baddle doesn't hear its own voice — backend half of the echo gate
    try:
        rt._mark_speaking(wave.size / float(sr_out))
        rt._note_own_voice(wave)            # build the self-voice portrait from Piper output
    except Exception:
        swallowed()
    peak = float(_np.max(_np.abs(wave))) or 1.0
    pcm = (wave / peak * 0.85 * 32767).astype(_np.int16)
    buf = _io.BytesIO()
    _wavfile.write(buf, sr_out, pcm)
    buf.seek(0)
    resp = Response(buf.read(), mimetype="audio/wav")
    resp.headers["X-Baddle-Voice"] = f"engine={engine};f0={vp.get('f0')};rate={vp.get('rate')}"
    return resp


@bp.route("/api/voice/listen", methods=["POST"])
def api_voice_listen():
    """Spoken turn → words → grounded reply. The voice gives the speaker identity (timbre); `rt.hearing` settles
    the words onto its own word attractors and calls the vosk teacher (`process/listen_words`) only for what it
    cannot hear yet — `maturity` reports that share. The transcript takes the same grounded path as typed text
    (`rt.chat`).

    Body: {"waveform": [float…], "sr": int} (mic audio at the device rate) or {"text": "…"} to bypass hearing.
    Returns {heard, reply, voice_identity, hearing}; a voice without words → note «звук без слов»."""
    import numpy as _np
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    heard = (data.get("text") or "").strip()
    voice_identity = None
    hearing_info = None
    wf = data.get("waveform")
    if wf:
        try:
            x = _np.asarray(wf, dtype=float).reshape(-1)
            sr = int(data.get("sr", 22050))
            cochlea_sr = int(rt._cochlear_adapter.sr)
            if sr != cochlea_sr and x.size > 1:    # one resample, at the door: the voice organ, the ear
                from scipy.signal import resample  # and its teacher all live at the cochlea's rate
                x = resample(x, int(round(x.size * cochlea_sr / sr)))
            rt._hear_voice(x)                      # whose voice (gated to voiced) → sets _active_profile
            voice_identity = rt._last_voice_identity
            if not heard:
                # who ⊥ what: the identity organ named the speaker; the ear normalises the words to that talker
                res = rt.hearing.listen(x, speaker=rt._active_profile)  # its own ears first
                heard = res["text"]
                hearing_info = {"source": res["source"], "maturity": res["maturity"]}
        except Exception:
            swallowed()
    if not heard:
        # a voice without words — the timbre path still ran
        return jsonify({"ok": True, "heard": "", "reply": None,
                        "voice_identity": voice_identity, "hearing": hearing_info,
                        "note": "звук без слов"})
    # grounded reply — the same path typed text takes
    try:
        response, state, response_id, resonance = rt.chat(heard)
    except RuntimeError as e:
        return jsonify({"ok": False, "error": str(e)}), 503
    try:
        rt.save()
    except Exception:
        swallowed()
    return jsonify({"ok": True, "heard": heard, "reply": response,
                    "response_id": response_id, "voice_identity": voice_identity,
                    "hearing": hearing_info,          # who heard it — the substrate or its teacher
                    "wave_resonance": resonance})


def _radio_dir():
    """The library folder for uploaded stations — project-root `radio/`, created on demand; drop
    files in by hand or upload from the UI."""
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "radio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _radio_files():
    return sorted(p.name for p in _radio_dir().iterdir()
                  if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a"))


def _radio_state(rt):
    feed = rt._radio_feed
    running = feed is not None and feed.running
    return {
        "files": _radio_files(),
        "running": bool(running),
        "playing": (feed.label if running else None),
    }


@bp.route("/api/sensor/radio", methods=["GET", "POST"])
def api_sensor_radio():
    """Radio — a live sound source into the ear, paced in real time.
      GET  → {files, running, playing} — the library and what's on now.
      POST {"action": "play", "name": <file>}    — play a library file now.
           {"action": "stop"}                     — silence the radio.
    Perception is `process/sound_memory`."""
    rt = get_runtime()
    if request.method == "GET":
        return jsonify({"ok": True, **_radio_state(rt)})
    data = request.get_json(silent=True) or {}
    action = str(data.get("action") or "").lower()
    if action == "stop":
        rt.stop_radio()
        return jsonify({"ok": True, **_radio_state(rt)})
    if action == "play":
        name = str(data.get("name") or "").strip()
        if not name or name not in _radio_files():
            return jsonify({"ok": False, "error": "unknown file"}), 400
        feed = rt.tune_radio(str(_radio_dir() / name), loop=bool(data.get("loop", True)))
        if feed is None:
            return jsonify({"ok": False, "error": rt._radio_error}), 400
        feed.label = name                             # so «playing» reads the file, not the default
        return jsonify({"ok": True, **_radio_state(rt)})
    return jsonify({"ok": False, "error": "action must be play / stop"}), 400


@bp.route("/api/sensor/radio/upload", methods=["POST"])
def api_sensor_radio_upload():
    """Add a file to the radio library (multipart form field `file`). WAV plays out of the box;
    mp3/flac/ogg/m4a need `soundfile` (libsndfile) installed. Returns the refreshed library."""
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


# ── Server-side drive. FreeRun: the live world (CARLA) in its own process (a shared-memory ring, ZOH
# motor); the substrate samples at its own cadence, so viewer FPS and decision rate are decoupled. A record
# or the stereo camera enter by the same route as sources.
@bp.route("/api/sim/drive/start", methods=["POST"])
def api_sim_drive_start():
    """Start the drive session. Body (all optional): {source: "camera"|"record", duration_s: float,
    fps: float=20 (the live world), spawn, carla_port, restart: bool}; each source runs at its own pace (the
    camera's frames, the record's step, the live world's ticks). The live world is CARLA (CarlaUnreal.exe on its
    port): the body's two eyes, its IMU and contact — no depth and no labels from the world. One session at a
    time; restart=true replaces a running one. Stop the browser's own video stream first — both feed one stream."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    existing = rt._drive_run
    if existing is not None and existing.running:
        if not data.get("restart"):
            return jsonify({"ok": True, "already_running": True})
        existing.stop()
    # запись и камера — источники того же маршрута, что и живой мир (органу не дано знать, откуда пришла пара);
    # источник без правого кадра отказывает громко — причина уходит наружу текстом
    if data.get("source") == "camera":
        from process.drive_runner import StereoCamRun
        try:
            run = StereoCamRun(rt, index=data.get("index"))     # темп — кадры самой камеры
        except (RuntimeError, ValueError) as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        rt._drive_run = run
        run.start()
        return jsonify({"ok": True, "mode": "stereo_cam",
                        "fov_deg": run.law["fov_deg"], "baseline": run.law["baseline"]})
    if data.get("source") == "record":
        from process.drive_runner import ReplayRun
        try:
            run = ReplayRun(rt, name=data.get("record"),
                            loop=bool(data.get("loop", True)),
                            n=data.get("n"))
        except (FileNotFoundError, ValueError) as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        rt._drive_run = run
        run.start()
        return jsonify({"ok": True, "mode": "replay", "record": run.name, "n": run.rec.n})
    from process.drive_runner import FreeRun
    run = FreeRun(
        rt,
        duration_s=data.get("duration_s"),
        # spawn omitted → the host picks the longest pre-junction runway by the map's own waypoint walk
        # (point 0 is a pedestrian courtyard)
        world_kw={"spawn": data.get("spawn"), "carla_port": data.get("carla_port")},
        # CARLA is CPU-bound in sync mode (tick + sensor encode, plus the UE5 viewport when open): 20 fps holds,
        # 30 does not
        fps=float(data.get("fps") or 20.0))
    rt._drive_run = run
    run.start()
    return jsonify({"ok": True, "mode": "free_run", "duration_s": run.duration_s})


@bp.route("/api/sim/drive/stop", methods=["POST"])
def api_sim_drive_stop():
    """Stop the drive loop; returns the final state."""
    rt = get_runtime()
    run = rt._drive_run
    if run is None:
        return jsonify({"ok": True, "was_running": False})
    was = run.running
    run.stop()
    return jsonify({"ok": True, "was_running": was, **run.state()})


@bp.route("/api/sim/drive/frame.jpg")
def api_sim_drive_frame():
    """The latest POV as one JPEG (waves + fovea baked in). The UI chains these via <img>.onload: a long-lived
    MJPEG stream would hold a worker thread and starve the Flask dev server (SSE and pollers already use threads).
    FreeRun: the host paints and encodes, ready bytes come straight from the shm ring (no PIL under the server's
    GIL); a record or the camera: the sidecar thread."""
    import time as _time
    rt = get_runtime()
    run = rt._drive_run
    if run is None:
        return Response(b"", status=404)
    ring = run.ring
    if ring is not None:                                   # FreeRun — the host is the painter
        ring.set_view_wanted()
        jpg = ring.read_jpeg()
        if jpg is None:
            return Response(b"", status=404)               # first frames still cooking — JS retries
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
    run._jpeg_wanted = _time.time()                       # ask the loop to keep pre-encoding (throttled there)
    jpg = run._last_jpeg                                   # ready bytes only — no encode in the request path
    if jpg is None:                                        # (a thick vision tick would block it, starving the
        jpg = run.jpeg_frame()                            # drive); encode once here only until the loop primes it
    if jpg is None:
        return Response(b"", status=404)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/sim/drive/field.jpg")
def api_sim_drive_field():
    """Картинка поля: кадр · глаз · ждало · необъяснённое (`Runtime.field_picture` — сопряжённый глаза).
    ~0.3 с на кадр: клиент тянет её раз в секунду, пока открыт вид «о чём думает»."""
    import io as _io
    from PIL import Image as _Image
    pic = get_runtime().field_picture()
    if pic is None:
        return Response(b"", status=404)
    buf = _io.BytesIO()
    _Image.fromarray(pic).save(buf, format="JPEG", quality=80)
    return Response(buf.getvalue(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/sim/drive/state")
def api_sim_drive_state():
    """Live readout the browser-viewer polls: fovea + motor + wall_hz."""
    rt = get_runtime()
    run = rt._drive_run
    if run is None:
        return jsonify({"ok": True, "running": False})
    st = run.state()
    return jsonify({"ok": True, **st})


@bp.route("/api/book/feed", methods=["POST"])
def api_book_feed():
    """Ingest long-form text → substrate. Body: {text, source?, max_sentences?}.
    Returns {ok, count, source}."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    source = str(data.get("source", "book"))
    max_sentences = max(1, min(2000, int(data.get("max_sentences", 500))))
    rt = get_runtime()
    count = rt.ingest_book(text, source=source, max_sentences=max_sentences)
    try:
        rt.save()
    except Exception:
        swallowed()
    return jsonify({"ok": True, "count": count, "source": source})


