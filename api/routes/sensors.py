"""sensors routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("sensors", __name__)

@bp.route("/api/stream/events")
def api_stream_events():
    """SSE — push substrate events к client as they fire. Used by frontend
    eventBus к surface spontaneous emissions + wave events + interventions
    в real time (replaces polling).

    Heartbeat 15s. Auto-reconnects via retry hint.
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
    """Substrate's own voice — text → piper WAV, prosody from STATE.

    Symmetry: the same mouth (piper) teaches the ear the sound of every word it reads
    (process/hearing), and speaks the reply aloud here.

    Prosody: `substrate_voice_params` maps the CURRENT state into the voice —
    arousal (NE) sets tempo, felt valence sets the fundamental («как ты
    звучишь — из состояния», the substrate_llm_params principle made audible).
    The same reply in a different mood is a different utterance, so the voice
    is LIVED, not a fixed render. Headers expose the params for debugging.

    Body: {"text": "..."}  — typically substrate's reply / a one-shot phrase.
    Returns: audio/wav stream (16-bit mono, 22050 Hz — the mouth's rate, `piper_voice.SR`).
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
    # baddle is about to speak — gate the mic for the playback duration (+ reverb
    # tail) so it doesn't hear its own voice (echo). Backend half of the echo gate.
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
    """Spoken turn → words → grounded reply (the voice half of «learned hearing»).

    The substrate hears the VOICE (timbre → identity) and now the WORDS: `rt.hearing`
    settles each segment of the turn onto its own word attractors, and vosk — the
    teacher (process/listen_words) — is called only for what it cannot yet hear itself.
    As the vocabulary matures the teacher falls silent; `maturity` reports that share,
    so «вес смещается к S1» is a measurement, not a claim.

    The honest boundary: the transcript enters the SAME grounded path typed text takes
    (`rt.chat` — read into the field, felt, wave-grounded) — «voice = keyboard», baddle
    answers as ITSELF, not a raw LLM Q&A.

    Body: {"waveform": [float…], "sr": int}  (mic audio at the device rate) — or {"text": "…"}
    to bypass hearing entirely (testing). Returns {heard, reply, voice_identity, hearing}.
    Heard a voice but no words → honest «звук без слов» (the timbre path still ran)."""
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
            cochlea_sr = int(rt._cortical_audio_adapter.sr)
            if sr != cochlea_sr and x.size > 1:    # ONE resample, at the door: the voice organ, the ear
                from scipy.signal import resample  # and its teacher all live at the cochlea's rate
                x = resample(x, int(round(x.size * cochlea_sr / sr)))
            rt._hear_voice(x)                      # whose voice (gated to voiced) → sets _active_profile
            voice_identity = rt._last_voice_identity
            if not heard:
                # WHO ⊥ WHAT: the identity organ just named the speaker; the ear talker-normalises
                # the words to THAT person, never guessing «my person» itself.
                res = rt.hearing.listen(x, speaker=rt._active_profile)  # ITS OWN ears first
                heard = res["text"]
                hearing_info = {"source": res["source"], "maturity": res["maturity"]}
        except Exception:
            swallowed()
    if not heard:
        # Heard a voice but not the words — honest (the timbre/resonance path still ran).
        return jsonify({"ok": True, "heard": "", "reply": None,
                        "voice_identity": voice_identity, "hearing": hearing_info,
                        "note": "звук без слов"})
    # Grounded reply — the SAME path typed text takes (voice = keyboard).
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
    """Radio — a LIVE sound source into the ear, real-time paced (the substrate hears a clean digital
    stream without a human playing it aloud).
      GET  → {files, running, playing} — the library + what's on now.
      POST {"action": "play", "name": <file>}    — play a library file NOW.
           {"action": "stop"}                     — silence the radio.
    Perception is the existing sound_memory organ (segment → remember → recognise → Pavlovian felt)."""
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


# ⊗ МАРШРУТ `/api/vision/teach` СНЕСЁН 08-27 вместе с лицевым этажом вещи (грани читались из масок Ψ).

# ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛИ ДЕСЯТЬ МАРШРУТОВ ЧТЕНИЯ И РИСОВАНИЯ (`teach_reading` · `learn_alphabet` ·
#   `read_aloud` · `teach_form` · `recognise` · `read_word` · `think_read` · `teach_word` ·
#   `teach_pointing` · `draw`). Все они звали `VideoStream`, то есть этаж букв, снесённый 08-28:
#   чтение есть ПОВЕДЕНИЕ, а не орган зрения, и переделается от обычного зрения (Игорь).





















# ── Server-side drive. FreeRun: the live world (CARLA) in its OWN process (a shared-memory ring, ZOH
# motor), the substrate samples at its own cadence — viewer FPS and decision rate decoupled. A record or
# the physical stereo camera enter by the same route as sources. ⊗ The lockstep DriveRun over MetaDrive
# is gone with MetaDrive (09-10).
@bp.route("/api/sim/drive/start", methods=["POST"])
def api_sim_drive_start():
    """Start the drive session. Body (all optional): {source: "camera"|"record", duration_s: float,
    frame_dt: float=0.18 (the camera's pace; a record runs at its own step, the live world's parvo has none), thin_dt: float=0.06,
    fps: float=20 (the live world), spawn,
    carla_port, restart: bool}. The live world is CARLA (needs CarlaUnreal.exe on its port): the body's two
    eyes, its IMU and contact — no depth and no labels from the world. One session at a time; restart=true
    replaces a running one. NOTE: stop the browser's own video stream first — both feed the SAME stream."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    existing = rt._drive_run
    if existing is not None and existing.running:
        if not data.get("restart"):
            return jsonify({"ok": True, "already_running": True})
        existing.stop()
    # ⊙⊙ ЗАПИСЬ — ТАКОЙ ЖЕ ИСТОЧНИК, КАК СИМУЛЯТОР, И ВХОДИТ ТЕМ ЖЕ МАРШРУТОМ. Органу не дано
    #    знать, откуда пришла пара, поэтому и здесь это не отдельный маршрут, а ИСТОЧНИК: тот же
    #    старт, тот же стоп, тот же `state`. Запись без правого кадра отказывает ГРОМКО — причина
    #    уходит наружу текстом, а не превращается в тихо покалеченный тракт.
    if data.get("source") == "camera":
        from process.drive_runner import StereoCamRun
        try:
            run = StereoCamRun(rt, index=data.get("index"),
                               frame_dt=float(data.get("frame_dt", 0.18) or 0.18))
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
    _thin = data.get("thin_dt", 0.06)          # fast-thin steering cadence; 0/null → single-cadence
    from process.drive_runner import FreeRun
    run = FreeRun(
        rt,
        thin_dt=float(_thin or 0.06),
        duration_s=data.get("duration_s"),
        # spawn omitted → the host's CURRICULUM pick: the longest pre-junction runway by the map's own
        # waypoint walk (point 0 was a pedestrian courtyard)
        world_kw={"spawn": data.get("spawn"), "carla_port": data.get("carla_port")},
        # the CARLA world is CPU-bound in sync mode (tick + sensor encode) and the UE5 viewport adds its own
        # load when the window is open — 20fps is the probed-solid pace (30 crawled to 7 world-fps, 07-09)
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
    """The latest POV as a single JPEG (waves + fovea baked in). The UI chains these via <img>.onload
    for a smooth stream WITHOUT holding a worker thread — a long-lived MJPEG stream starves the Flask
    dev server (SSE + pollers already use threads), so short one-shot requests are the right shape.
    FreeRun: the HOST paints and encodes at the world's ~30fps — ready bytes straight from the shm
    ring, zero PIL under the server's GIL. A record or the camera: the sidecar thread."""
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
    jpg = run._last_jpeg                                   # ready bytes only — NO encode in the request path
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
    # SENSORY RELAY live readout — wake (circadian ∨ arousal tone) and whether the eye is mid-scan.
    # ⊗ 09-09: зрительного слота в коре нет, значит нет и его точности — зрение входит осевшим.
    try:
        st["relay"] = {
            "wake": round(float(rt._relay_wake), 3),
            "saccading": bool(getattr(rt, "_saccading", False)),
        }
    except Exception:
        swallowed()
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


