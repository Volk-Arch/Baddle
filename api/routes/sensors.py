"""sensors routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("sensors", __name__)

@bp.route("/api/input/live", methods=["POST"])
def api_input_live():
    """Continuous input — the current (uncommitted) chat buffer colours the
    cortical text slot live via the char encoder. TRANSIENT (no phase_memory) — the
    text is committed to memory only on send, so it never self-surfaces in RAG.
    Body: {buffer: str}. См. Runtime.feed_live_text."""
    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    return jsonify(rt.feed_live_text(str(data.get("buffer", ""))))


@bp.route("/api/sensor/keystroke", methods=["POST"])
def api_sensor_keystroke():
    """Push batched keystroke events → body[2] typing_rate phase.

    Body: {"events": [{"char": "a"}, ...]} OR {"n": 5, "chars": "hello"}

    Each request stored as one SensorReading(kind="keystroke") с aggregated
    `n` + concatenated `chars`. typing_phase adapter reads `n` from recent
    readings; future char-level encoder reads `chars`. Reading.ts stamped
    с current runtime time (frontend clock skew avoided).
    """
    from sensors.stream import SensorReading

    data = request.get_json(silent=True) or {}
    rt = get_runtime()

    events = data.get("events")
    if isinstance(events, list) and events:
        chars = "".join(
            str(e.get("char", ""))[:1] for e in events if isinstance(e, dict)
        )
        n = len(events)
    else:
        chars = str(data.get("chars", ""))
        n = int(data.get("n", len(chars) or 0))

    if n <= 0:
        return jsonify({"ok": False, "reason": "no_events"}), 400

    reading = SensorReading(
        ts=rt.loop.ts,
        source="user_keystroke",
        kind="keystroke",
        metrics={"n": n, "chars": chars},
        confidence=1.0,
    )
    rt.sensor_stream.push(reading)
    return jsonify({"ok": True, "n": n, "stream_size": len(rt.sensor_stream)})


# ── Polar H10 — real HR/HRV → the same sensor_stream the simulator feeds.
# The user's heart wave influences the substrate ORGANICALLY (no formula): Path A
# (RR → body[0]/body[1] breath/hr phase → Kuramoto + coherence) + Path B (HRV →
# posteriors → chem). The adapter runs its own asyncio loop in a daemon thread;
# BLE deps (bleak/bleakheart) are the adapter's lazy import. См. adapters/polar.py.
@bp.route("/api/sensor/polar/connect", methods=["POST"])
def api_polar_connect():
    """Start the Polar H10 BLE adapter (scan + connect + stream) in the background."""
    import asyncio
    import threading
    import sys
    rt = get_runtime()
    existing = getattr(rt, "_polar_adapter", None)
    if existing is not None and existing.is_connected:
        return jsonify({"ok": True, "already_connected": True,
                        "battery": existing.battery_level})
    # Stop any stale adapter/thread before starting a fresh one.
    if existing is not None:
        prev_loop = getattr(rt, "_polar_loop", None)
        try:
            if prev_loop is not None:
                prev_loop.call_soon_threadsafe(existing.request_stop)
            else:
                existing.request_stop()
        except Exception:
            swallowed()
    try:
        from adapters.polar import PolarH10Adapter
    except Exception as e:
        return jsonify({"ok": False, "error": f"polar import failed: {e}"}), 500
    adapter = PolarH10Adapter(rt.sensor_stream)
    rt._polar_adapter = adapter

    def _runner():
        # bleak's BLE backend on Windows needs the Proactor loop (V1 HRVManager
        # did the same) — without it the connect silently fails on Windows.
        if sys.platform.startswith("win") and hasattr(asyncio, "ProactorEventLoop"):
            loop = asyncio.ProactorEventLoop()
        else:
            loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        rt._polar_loop = loop
        try:
            if loop.run_until_complete(adapter.connect()):
                loop.run_until_complete(adapter.run())
        except Exception:
            swallowed()
        finally:
            try:
                loop.run_until_complete(adapter.disconnect())
            except Exception:
                swallowed()
            loop.close()
            rt._polar_loop = None

    t = threading.Thread(target=_runner, name="polar-h10", daemon=True)
    rt._polar_thread = t
    t.start()
    # connect() scans up to ~10s asynchronously — return now; client polls /status.
    return jsonify({"ok": True, "connecting": True})


@bp.route("/api/sensor/polar/disconnect", methods=["POST"])
def api_polar_disconnect():
    """Signal the Polar adapter to stop (thread-safe) + BLE disconnect."""
    rt = get_runtime()
    adapter = getattr(rt, "_polar_adapter", None)
    loop = getattr(rt, "_polar_loop", None)
    if adapter is not None:
        if loop is not None:
            loop.call_soon_threadsafe(adapter.request_stop)
        else:
            adapter.request_stop()
    return jsonify({"ok": True})


@bp.route("/api/sensor/polar/status", methods=["GET"])
def api_polar_status():
    """Polar connection + live HR / coherence (UI status + entrainment readout)."""
    rt = get_runtime()
    adapter = getattr(rt, "_polar_adapter", None)
    hrv = rt._latest_hrv()
    return jsonify({
        "connected": bool(adapter is not None and adapter.is_connected),
        "battery": getattr(adapter, "battery_level", None) if adapter else None,
        "rr_buffer": len(adapter.rr_buffer) if adapter is not None else 0,
        "hr": hrv.get("heart_rate"),
        "coherence": hrv.get("hrv_coherence"),
        "rmssd": hrv.get("hrv_rmssd"),
    })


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
    """Substrate's own voice — text → formant-synthesised WAV, prosody from STATE.

    Symmetry: substrate hears AND speaks through the same phoneme path.
    Microphone audio → CochlearPhaseAdapter → cortex; cortex's textual
    output → phoneme_synthesizer.text_to_audio → audible waveform → user's
    ears. Same function in both directions.

    Prosody: `substrate_voice_params` maps the CURRENT state into the voice —
    arousal (NE) sets tempo, felt valence sets the fundamental («как ты
    звучишь — из состояния», the substrate_llm_params principle made audible).
    The same reply in a different mood is a different utterance, so the voice
    is LIVED, not a fixed render. Headers expose the params for debugging.

    Body: {"text": "..."}  — typically substrate's reply / a one-shot phrase.
    Returns: audio/wav stream (16-bit mono, 22050 Hz).

    NOT TTS quality — it's a perceptual stand-in: substrate's actual
    formant synthesis, not a neural voice model. Same coarse robot-cousin
    sound the cochlear path hears.
    """
    import io as _io
    from scipy.io import wavfile as _wavfile
    from core.phoneme_synthesizer import text_to_audio, SR, VOICE_BRIGHT
    from core.projections import substrate_voice_params
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    rt = get_runtime()
    try:
        vp = substrate_voice_params(rt.loop.state)
    except Exception:
        vp = {}
    import numpy as _np
    f0 = float(vp.get("f0", 120.0)); rate = float(vp.get("rate", 1.0))
    voice = str(getattr(rt, "voice", "ruslan"))
    # Piper (intelligible) carries the substrate's prosody when the chosen voice is
    # installed; otherwise the formant synth — the perceptual cousin the cochlea
    # hears (process/piper_voice docstring). Both take f0/rate from substrate state.
    sr_out, wave, engine = SR, None, "formant"
    try:
        from process import piper_voice
        if piper_voice.available(voice):
            sr_out, wave = piper_voice.synthesize(text, f0=f0, rate=rate, voice=voice)
            engine = voice
    except Exception:
        wave = None
    if wave is None:
        try:
            wave = text_to_audio(text, f0=f0, rate=rate, bright=VOICE_BRIGHT)
            sr_out = SR
        except Exception as e:
            return jsonify({"ok": False, "error": f"synthesis failed: {e}"}), 500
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

    The honest boundary (planning/learned-hearing.md): the transcript enters the SAME
    grounded path typed text takes (`rt.chat` — anchored, felt, wave/RAG-grounded) —
    «voice = keyboard», baddle answers as ITSELF, not a raw LLM Q&A.

    Body: {"waveform": [float…], "sr": int}  (mic/sim audio) — or {"text": "…"} to
    bypass hearing entirely (testing). Returns {heard, reply, voice_identity, hearing}.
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
            x = _np.asarray(wf, dtype=float)
            sr = int(data.get("sr", 22050))
            rt._hear_voice(x)                      # whose voice (gated to voiced) → sets _active_profile
            voice_identity = rt._last_voice_identity
            if not heard:
                # WHO ⊥ WHAT: the identity organ just named the speaker; the ear talker-normalises
                # the words to THAT person, never guessing «my person» itself.
                res = rt.hearing.listen(x, sr, speaker=rt._active_profile)  # ITS OWN ears first
                heard = res.get("text") or ""
                hearing_info = {"source": res.get("source"),
                                "maturity": res.get("maturity")}
        except Exception:
            swallowed()
    if not heard:
        # Heard a voice but not the words — honest (the timbre/resonance path still ran).
        return jsonify({"ok": True, "heard": "", "reply": None,
                        "voice_identity": voice_identity, "hearing": hearing_info,
                        "note": "звук без слов"})
    # Grounded reply — the SAME path typed text takes (voice = keyboard). prefer_chat:
    # «just talk», never surprise-run a think cycle on a spoken turn.
    try:
        response, state, response_id, resonance, _items = rt.chat(heard, prefer_chat=True)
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


@bp.route("/api/sensor/audio", methods=["POST"])
def api_sensor_audio():
    """Push audio waveform → cortical resonator slot [0, 21) (phonemic input).

    Body: {"waveform": [float, ...]}  — typically 256-2048 samples от
    getUserMedia + AnalyserNode downsampled.

    Returns: {ok, slot_start, slot_end, phases: 21 values}. Substrate hears
    audio prosody on next tick через CochlearPhaseAdapter (same function
    text takes — text/audio share one path).
    """
    import numpy as _np

    data = request.get_json(silent=True) or {}
    waveform = data.get("waveform")
    if waveform is None or not isinstance(waveform, list) or len(waveform) == 0:
        return jsonify({"ok": False, "error": "waveform array required"}), 400
    try:
        wf = _np.asarray(waveform, dtype=float)
    except Exception as e:
        return jsonify({"ok": False, "error": f"invalid waveform: {e}"}), 400
    store_memory = bool(data.get("store_memory", False))
    rt = get_runtime()
    result = rt.feed_audio(wf, store_memory=store_memory)
    return jsonify({"ok": True, **result})


@bp.route("/api/sensor/image", methods=["POST"])
def api_sensor_image():
    """Push an image → the visual cortical slot [92, 108) (Gabor retina).

    Body: {"image": [[float, ...], ...]}  — a 2-D luminance array (rows × cols), or
    {"pixels": [...], "width": W, "height": H} flat row-major. Typically a small
    downscaled grayscale frame от a canvas / camera.

    Returns: {ok, seen, surprise, evoked_valence, slot_start, slot_end}. The substrate
    SEES it on the next tick через the Gabor retina — MOTION (frame-to-frame phase change)
    drives NE/ACh, and a felt-bound visual episode is laid (lived-vs-seen). Same appraisal
    engine as text/audio — vision is one more modality, not a separate pipeline.
    """
    import numpy as _np

    data = request.get_json(silent=True) or {}
    image = data.get("image")
    if image is None:
        pixels, w, h = data.get("pixels"), data.get("width"), data.get("height")
        if pixels is not None and w and h:
            try:
                image = _np.asarray(pixels, dtype=float).reshape(int(h), int(w))
            except Exception as e:
                return jsonify({"ok": False, "error": f"invalid pixels: {e}"}), 400
    if image is None:
        return jsonify(
            {"ok": False, "error": "image (2-D array) or pixels+width+height required"}), 400
    try:
        img = _np.asarray(image, dtype=float)
    except Exception as e:
        return jsonify({"ok": False, "error": f"invalid image: {e}"}), 400
    if img.ndim not in (2, 3) or img.size == 0:
        return jsonify({"ok": False, "error": "image must be a non-empty 2-D (or HxWx3) array"}), 400
    label = data.get("label")   # optional teacher word («это кошка») — grounds the shape, no VLM
    rt = get_runtime()
    result = rt.feed_image(img, label=label)
    return jsonify({"ok": True, **result})


@bp.route("/api/sensor/video", methods=["POST"])
def api_sensor_video():
    """Push a video FRAME → the STREAMING visual path (VideoStream): segment the moving object by
    its own motion, track it through view-changes as a riding attractor, build the scene>object>parts
    container hierarchy. STATEFUL — holds the frame window + tracker across calls (unlike one-shot
    /api/sensor/image). Body: {pixels, width, height, channels?} row-major RGB (HxWx3, channels=3) or
    grayscale (HxW), or {image} nested array. Returns the per-frame trace {object_id, object_new,
    n_objects, looming, magno_startle, ...} + the live `hierarchy` tree the UI renders."""
    import numpy as _np
    data = request.get_json(silent=True) or {}
    image = data.get("image")
    if image is None:
        pixels, w, h = data.get("pixels"), data.get("width"), data.get("height")
        ch = int(data.get("channels", 3))
        if pixels is not None and w and h:
            try:
                shape = (int(h), int(w), ch) if ch > 1 else (int(h), int(w))
                image = _np.asarray(pixels, dtype=float).reshape(shape)
            except Exception as e:
                return jsonify({"ok": False, "error": f"invalid pixels: {e}"}), 400
    if image is None:
        return jsonify(
            {"ok": False, "error": "pixels+width+height (+channels) or image required"}), 400
    try:
        img = _np.asarray(image, dtype=float)
    except Exception as e:
        return jsonify({"ok": False, "error": f"invalid image: {e}"}), 400
    if img.ndim not in (2, 3) or img.size == 0:
        return jsonify({"ok": False, "error": "image must be HxW or HxWx3"}), 400
    rt = get_runtime()
    focus = data.get("focus")          # [x, y] norm — a click promoting an object to focus, or null/absent
    # optional RIGHT-eye frame → stereo depth (same body shape, *_right keys); absent → mono, unchanged
    img_right = data.get("image_right")
    if img_right is None:
        rpx, rw, rh = data.get("pixels_right"), data.get("width"), data.get("height")
        rch = int(data.get("channels", 3))
        if rpx is not None and rw and rh:
            try:
                rshape = (int(rh), int(rw), rch) if rch > 1 else (int(rh), int(rw))
                img_right = _np.asarray(rpx, dtype=float).reshape(rshape)
            except Exception:
                img_right = None
    if img_right is not None:
        try:
            img_right = _np.asarray(img_right, dtype=float)
        except Exception:
            img_right = None
    result = rt.feed_video_frame(img, focus=focus, frame_right=img_right, crashed=bool(data.get("crashed", False)),
                                 crash_speed=float(data.get("crash_speed", 0.0) or 0.0),
                                 crash_kinds=int(data.get("crash_kinds", 0) or 0),   # bitmask: 1 off-road · 2 red · 4 oncoming
                                 skip_recall=bool(data.get("skip_recall", False)),
                                 dt=float(data.get("dt", 0.18) or 0.18),   # real seconds since the previous frame
                                 ui=True,   # ⊙ на этом конце ЕСТЬ зритель — виды нужны
                                 # ⊙ а ЧТО он хочет видеть — его галочка, и она доходит СЮДА, а не
                                 # гаснет в браузере: смысл выключателя в том, чтобы НЕ СЧИТАТЬ.
                                 objects=bool(data.get("show_objects", True)))

    return jsonify({"ok": True, **result})


def _radio_dir():
    """The library folder for uploaded stations — project-root `radio/`, created on demand. The
    substrate's autonomous station points here too; drop files in by hand or upload from the UI."""
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "radio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _radio_files():
    return sorted(p.name for p in _radio_dir().iterdir()
                  if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a"))


def _radio_state(rt):
    feed = getattr(rt, "_radio_feed", None)
    running = feed is not None and feed.running
    from pathlib import Path
    station = getattr(rt, "radio_station", None)
    return {
        "files": _radio_files(),
        "running": bool(running),
        "playing": (feed.label if running else None),
        "station": (Path(station).name if station else None),   # the autonomous «хочу послушать» station
    }


@bp.route("/api/sensor/radio", methods=["GET", "POST"])
def api_sensor_radio():
    """Radio — a LIVE sound source into the ear, real-time paced (the substrate hears a clean digital
    stream without a human playing it aloud, and can tune in ITSELF when bored + alone).
      GET  → {files, running, playing, station} — the library + what's on now.
      POST {"action": "play", "name": <file>}    — play a library file NOW.
           {"action": "stop"}                     — silence the radio.
           {"action": "station", "name": <file>}  — set the autonomous station (empty name → clear it,
                                                     the «хочу послушать» self-goal goes dormant).
    Perception is the existing sound_memory organ (segment → remember → recognise → Pavlovian felt)."""
    rt = get_runtime()
    if request.method == "GET":
        return jsonify({"ok": True, **_radio_state(rt)})
    data = request.get_json(silent=True) or {}
    action = str(data.get("action") or "").lower()
    if action == "stop":
        rt.stop_radio()
        return jsonify({"ok": True, **_radio_state(rt)})
    if action == "station":
        name = str(data.get("name") or "").strip()
        rt.radio_station = str(_radio_dir() / name) if name else None
        return jsonify({"ok": True, **_radio_state(rt)})
    if action == "play":
        name = str(data.get("name") or "").strip()
        if not name or name not in _radio_files():
            return jsonify({"ok": False, "error": "unknown file"}), 400
        feed = rt.tune_radio(str(_radio_dir() / name), loop=bool(data.get("loop", True)))
        if feed is None:
            return jsonify({"ok": False, "error": getattr(rt, "_radio_error", "could not tune")}), 400
        feed.label = name                             # so «playing» reads the file, not the default
        return jsonify({"ok": True, **_radio_state(rt)})
    return jsonify({"ok": False, "error": "action must be play / stop / station"}), 400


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


@bp.route("/api/vision/teach", methods=["POST"])
def api_vision_teach():
    """Teach the FOVEAL object its name and properties by click-and-describe — the UI click focuses the
    object (POST /api/sensor/video with `focus`), then this grounds the words to their facets: category→
    fuse, colour→opponent, surface→texture (each the same VisionConcepts.learn, a teacher that decays).
    Body: {category?, colour?, texture?} (any subset). Returns what actually grounded + the fresh describe."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    if vs is None:
        return jsonify({"ok": False, "error": "no live vision stream — start the camera first"}), 400
    try:
        got = vs.learn_object_properties(category=data.get("category"),
                                         colour=data.get("colour"), texture=data.get("texture"))
        return jsonify({"ok": True, "learned": got, "describe": vs.describe_object()})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@bp.route("/api/vision/teach_reading", methods=["POST"])
def api_vision_teach_reading():
    """Teach the reading eye a named line («это SUP») — grounds the CURRENT scan's fixations to the letters
    of `text` (the teacher that decays). Body: {text}. Returns glyphs fed + the freshly-read line."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    if vs is None:
        return jsonify({"ok": False, "error": "no live vision stream — start the camera / video first"}), 400
    try:
        fed = vs.teach_reading(str(data.get("text", "")))
        return jsonify({"ok": True, "fed": fed, "line": vs.read_line(),
                        "teacher_w": round(float(getattr(vs, "_read_teacher_w", 1.0)), 2)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@bp.route("/api/vision/learn_alphabet", methods=["POST"])
def api_vision_learn_alphabet():
    """Learn to read — the whole glyph set at once, as a child learns from flashcards. UPPERCASE from the
    real scanned deck (media/abc, split from abc.pdf), DIGITS from media/nums (nums.pdf), and LOWERCASE
    RENDERED from a font: scale-invariance already carries most case pairs across (probe 07-13: 26/33 read
    across case «for free» — the fovea's own auto-zoom), so lowercase is taught only to cover the genuinely
    different glyph forms (а/р/… differ, not just size). Static reading, no movement. 404 if abc is absent."""
    import glob as _glob
    import os as _os
    import numpy as _np
    from PIL import Image as _PImg, ImageDraw as _Draw, ImageFont as _Font
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    if vs is None:
        from process.video import VideoStream
        vs = rt._video_stream = VideoStream(rt)
    root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    abc = sorted(_glob.glob(_os.path.join(root, "media", "abc", "p*.png")))
    nums = sorted(_glob.glob(_os.path.join(root, "media", "nums", "p*.png")))
    upper = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
    lower = list("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
    digits = list("1234567890")
    if len(abc) != len(upper):
        return jsonify({"ok": False, "error": f"нет колоды media/abc ({len(abc)}/{len(upper)} карт)"}), 404

    def _pack(img, W=256, H=144):                         # a glyph centred on a light page, reading size
        img = _np.asarray(img, float)
        gh = int(H * 0.62); gw = max(1, int(img.shape[1] * gh / img.shape[0]))
        g = _np.asarray(_PImg.fromarray(img.astype("uint8")).resize((gw, gh)), float)
        c = _np.full((H, W), 245.0); y0 = (H - gh) // 2; x0 = (W - gw) // 2
        c[y0:y0 + gh, x0:x0 + gw] = g
        return _np.stack([c] * 3, -1)

    def _card(path):
        return _pack(_PImg.open(path).convert("L"))

    def _render(ch):                                      # lowercase from a font (fallback: skip if none)
        try:
            fnt = None
            for nm in ("arial.ttf", "DejaVuSans.ttf"):
                try:
                    fnt = _Font.truetype(nm, 120); break
                except Exception:
                    continue
            if fnt is None:
                return None
            im = _PImg.new("L", (200, 200), 255); d = _Draw.Draw(im)
            b = d.textbbox((0, 0), ch, font=fnt)
            d.text(((200 - b[2] - b[0]) / 2, (200 - b[3] - b[1]) / 2), ch, fill=0, font=fnt)
            a = _np.asarray(im, float); ys, xs = _np.where(a < 128)
            return _pack(a[ys.min() - 4:ys.max() + 4, xs.min() - 4:xs.max() + 4])
        except Exception:
            return None
    try:
        deck = [(upper[i], _card(f)) for i, f in enumerate(abc)]
        if len(nums) == len(digits):
            deck += [(digits[i], _card(f)) for i, f in enumerate(nums)]
        low_rendered = 0
        for ch in lower:
            fr = _render(ch)
            if fr is not None:
                deck.append((ch, fr)); low_rendered += 1
        learned = vs.learn_cards(deck, passes=4)         # 4 interleaved passes — belief replant grows with
        #                                                  the deck, so keep it modest (a one-time ~45s action)
        return jsonify({"ok": True, "learned": learned,
                        "upper": len(abc), "digits": len(nums) if len(nums) == len(digits) else 0,
                        "lower": low_rendered,
                        "teacher_w": round(float(getattr(vs, "_read_teacher_w", 1.0)), 2)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@bp.route("/api/vision/read_aloud", methods=["POST"])
def api_vision_read_aloud():
    """The eye READS ALOUD what it recognised — the cleaned line → the substrate's OWN formant voice
    (espeak G2P → ipa_to_audio formants, prosody from state), NOT Piper: reading is heard in the same
    robot-cousin voice the cochlea hears, sight closing to speech. Returns audio/wav, or 400 if nothing
    is read yet. Body: {text?} — override the read line (else the current scan's recognised text)."""
    import io as _io
    import numpy as _np
    from scipy.io import wavfile as _wavfile
    from core.phoneme_synthesizer import text_to_audio, SR, VOICE_BRIGHT
    from core.projections import substrate_voice_params
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    data = request.get_json(silent=True) or {}
    # read aloud through the word PRIOR — the substrate sounds the word it settled on, not the noisy letters
    read = (vs.read_corrected() if vs is not None else "") or (vs.read_aloud_text() if vs is not None else "")
    text = str(data.get("text") or read).strip()
    if not text:
        return jsonify({"ok": False, "error": "nothing read yet — nothing to sound"}), 400
    try:
        vp = substrate_voice_params(rt.loop.state)
    except Exception:
        vp = {}
    try:
        wave = text_to_audio(text, f0=float(vp.get("f0", 120.0)), rate=float(vp.get("rate", 1.0)), bright=VOICE_BRIGHT)
    except Exception as e:
        return jsonify({"ok": False, "error": f"synthesis failed: {e}"}), 500
    wave = _np.asarray(wave)
    if wave.size == 0:
        return jsonify({"ok": False, "error": "empty waveform"}), 500
    try:
        rt._mark_speaking(wave.size / float(SR))         # gate the mic during playback (echo guard)
    except Exception:
        swallowed()
    peak = float(_np.max(_np.abs(wave))) or 1.0
    buf = _io.BytesIO()
    _wavfile.write(buf, SR, (wave / peak * 0.85 * 32767).astype(_np.int16))
    buf.seek(0)
    resp = Response(buf.read(), mimetype="audio/wav")
    resp.headers["X-Baddle-Read"] = text
    return resp


@bp.route("/api/vision/teach_form", methods=["POST"])
def api_vision_teach_form():
    """Learn how a NAMED thing looks — «это треугольник» while showing it (one shape/object per image). The
    substrate imprints its DRAWABLE form (so «нарисуй треугольник» works from memory) AND a recognition
    concept (so it NAMES it when seen). Body: {name, image_b64}. What it isn't shown, it honestly can't
    draw/name."""
    import base64 as _b64, io as _io
    import numpy as _np
    from PIL import Image as _PImg
    data = request.get_json(silent=True) or {}
    name = str(data.get("name") or "").strip()
    image_b64 = str(data.get("image_b64") or "").strip()
    if not name or not image_b64:
        return jsonify({"ok": False, "error": "нужны имя и картинка"}), 400
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    if vs is None:
        from process.video import VideoStream
        vs = rt._video_stream = VideoStream(rt)
    try:
        raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        img = _np.asarray(_PImg.open(_io.BytesIO(_b64.b64decode(raw))).convert("RGB"), float)
        ok = vs.teach_form(name, img)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({"ok": bool(ok), "name": name, "known_forms": sorted(vs._object_forms.keys())})


@bp.route("/api/vision/recognise", methods=["POST"])
def api_vision_recognise():
    """Name what the substrate is shown — settle a shape/object to the nearest LEARNED form, honestly «не
    знаю» when nothing resonates. Body: {image_b64}. This is «что это?» for a shown picture."""
    import base64 as _b64, io as _io
    import numpy as _np
    from PIL import Image as _PImg
    data = request.get_json(silent=True) or {}
    image_b64 = str(data.get("image_b64") or "").strip()
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    if vs is None or not image_b64:
        return jsonify({"ok": False, "error": "нет картинки / зрения"}), 400
    try:
        raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        img = _np.asarray(_PImg.open(_io.BytesIO(_b64.b64decode(raw))).convert("RGB"), float)
        name, score = vs.recognise_form(img)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    return jsonify({"ok": True, "name": name, "score": round(score, 2),
                    "reply": (f"Это «{name}»." if name else "Не знаю, что это — я такого не видел. Научи: покажи и назови.")})


@bp.route("/api/vision/read_word", methods=["POST"])
def api_vision_read_word():
    """READ A SHOWN WORD — drawn on the canvas or handed as a picture. The word floor: the eye scans
    the page, the units it holds settle into ONE address, and a familiar word answers WHOLE (letters
    are never consulted — a printed word is swept, so its fixations are not letters anyway).

    ⊙⊙ «Не знаю» is PHYSICS here, not a threshold: the observation is let settle, and if the field
    could not land it in any basin (lock < keep) the substrate says so — and ASKS. That question is
    the same «рождение вопроса» the object organ does («что это?»), on the reading floor: the missing
    side of the relation is the word's NAME, and the answer teaches it (`/api/vision/teach_word`).

    Body: {image_b64, settle?: bool=true}. `settle` false = read only, don't let it accrete."""
    import base64 as _b64, io as _io
    import numpy as _np
    from PIL import Image as _PImg
    data = request.get_json(silent=True) or {}
    image_b64 = str(data.get("image_b64") or "").strip()
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    if vs is None:
        from process.video import VideoStream
        vs = rt._video_stream = VideoStream(rt)
    if not image_b64:
        return jsonify({"ok": False, "error": "нет картинки"}), 400
    try:
        raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        img = _np.asarray(_PImg.open(_io.BytesIO(_b64.b64decode(raw))).convert("RGB"), float)
        doc = rt.read_document(img, settle=bool(data.get("settle", True)))
    except Exception as e:
        return jsonify({"ok": False, "error": f"не смог посмотреть: {e}"}), 400
    words = [w for row in doc["lines"] for w in row]
    if not words:
        return jsonify({"ok": True, "text": "", "known": False,
                        "reply": "Я не вижу здесь текста — покажи покрупнее или темнее."})
    unknown = [w for w in words if not w["word"]]
    rt._word_asking = unknown[0]["units"] if unknown else None
    rt._last_read_doc = doc                          # …so «подумать» can take what was actually read
    payload = {"ok": True, "text": doc["text"], "sentences": doc["sentences"],
               "n_words": len(words), "n_unknown": len(unknown),
               "known": not unknown,
               "score": max((w["score"] for w in words), default=0.0)}
    if not unknown:
        payload["reply"] = f"Читаю: «{doc['text']}»."
    elif len(unknown) == len(words):
        payload["reply"] = ("Вижу слово, но не узнаю его. Что здесь написано?" if len(words) == 1
                            else f"Вижу здесь {len(words)} слов(а), но ни одного не узнаю. Что тут написано?")
        payload["asking"] = True
    else:
        payload["reply"] = f"Читаю: «{doc['text']}» — «?» там, где не узнаю. Что там написано?"
        payload["asking"] = True
    return jsonify(payload)


@bp.route("/api/vision/think_read", methods=["POST"])
def api_vision_think_read():
    """WHAT WAS READ BECOMES A THOUGHT — the end of the reading tract, and until now it had no door.

    `think_about_reading` has been built for a while: what the eye actually recognised goes into the
    substrate through the SAME entrance a book does — a graph node, text phases, `_evoked_affect`
    (charged content re-fires its charge), a tick so the substrate RESPONDS. From there it is
    indistinguishable from anything else lived. Only the «?» holes are left out: what it did not
    recognise does not become something it read.

    Takes the last thing read (`/api/vision/read_word`), so the human's flow is: show a page → read →
    think about it."""
    rt = get_runtime()
    doc = getattr(rt, "_last_read_doc", None)
    if not doc or not (doc.get("text") or "").strip():
        return jsonify({"ok": False, "error": "нечего обдумывать — сначала прочитай"}), 400
    try:
        got = rt.think_about_reading(doc)
    except Exception as e:
        return jsonify({"ok": False, "error": f"не вышло: {e}"}), 400
    n, v, i = got.get("ingested", 0), got.get("evoked_valence", 0.0), got.get("evoked_intensity", 0.0)
    felt = ("оно во мне отозвалось" if abs(float(v)) > 0.05 or float(i) > 0.05
            else "спокойно, ничего не всколыхнуло")
    return jsonify({"ok": True, **got,
                    "reply": (f"Прочитанное стало моим: {n} кусок(ов) вошли, {felt}."
                              + (f" Всплывает: {', '.join(got['resonance'])}."
                                 if got.get("resonance") else ""))})


@bp.route("/api/vision/teach_word", methods=["POST"])
def api_vision_teach_word():
    """ANSWER the substrate's «что здесь написано?» — the name lands on the address the eye just
    settled, exactly as an object's name lands on its self-learned identity. Also feeds the reading
    prior (`teach_words`), so the same word helps correct noisy letters later.

    Body: {name, image_b64?} — the picture is optional: without it the answer names what was asked
    about last; with it the substrate looks again first (so «покажи и назови» works in one call)."""
    import base64 as _b64, io as _io
    import numpy as _np
    from PIL import Image as _PImg
    data = request.get_json(silent=True) or {}
    name = str(data.get("name") or "").strip()
    image_b64 = str(data.get("image_b64") or "").strip()
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    if not name:
        return jsonify({"ok": False, "error": "нужно слово"}), 400
    if image_b64:
        try:
            raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
            img = _np.asarray(_PImg.open(_io.BytesIO(_b64.b64decode(raw))).convert("RGB"), float)
        except Exception as e:
            return jsonify({"ok": False, "error": f"не смог посмотреть: {e}"}), 400
        r = rt.teach_document(img, name)
        doc = rt.read_document(img, settle=False)
        ok = doc["text"].split() == name.split()
        return jsonify({"ok": True, "taught": name, "reads_back": doc["text"],
                        "n_words": r["n_words"], "n_names": r["n_names"],
                        "reply": (f"Понял: «{doc['text']}». Теперь узнаю." if ok
                                  else f"Запомнил «{name}» — пока читаю «{doc['text']}», покажи ещё раз.")})
    units = getattr(rt, "_word_asking", None)
    if not units:
        return jsonify({"ok": False, "error": "нечего называть — сначала покажи слово"}), 400
    for _ in range(8):
        rt.see_word(units)
    key = rt.teach_word(name)
    if vs is not None:
        try:
            vs.teach_words([name])
        except Exception:
            swallowed()
    rt._word_asking = None
    got, score = rt.read_word(units)
    return jsonify({"ok": True, "taught": name, "key": key, "reads_back": got,
                    "score": round(float(score), 3),
                    "reply": (f"Понял: «{name}». Теперь узнаю его." if got == name
                              else f"Запомнил «{name}» — пока читаю неуверенно, покажи ещё раз.")})


@bp.route("/api/vision/teach_pointing", methods=["POST"])
def api_vision_teach_pointing():
    """THE TEACHER LEADS THE EYE — a finger on each word, in reading order, saying what is there.

    Two things are learned from the one act and neither is declared: the word under the finger takes
    its name, and the finger's PATH gives the reading direction — the evidence the page itself cannot
    give (learning order from the scan only echoes the scan). Left-to-right settles at (+1,0),
    right-to-left on the same ink at (−1,0). Pointing at part of a word teaches that part, so being
    led through syllables is the same act on a smaller unit.

    Body: {image_b64, points: [{x, y, name}]} — x/y in IMAGE pixels, in the order touched."""
    import base64 as _b64, io as _io
    import numpy as _np
    from PIL import Image as _PImg
    data = request.get_json(silent=True) or {}
    image_b64 = str(data.get("image_b64") or "").strip()
    points = data.get("points") or []
    rt = get_runtime()
    if not image_b64 or not points:
        return jsonify({"ok": False, "error": "нужны картинка и точки с именами"}), 400
    try:
        raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        img = _np.asarray(_PImg.open(_io.BytesIO(_b64.b64decode(raw))).convert("RGB"), float)
        r = rt.teach_pointing(img, points)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    d = r.get("direction") or (0.0, 0.0)
    return jsonify({"ok": True, "taught": r.get("taught", 0), "direction": list(d),
                    "reply": (f"Провёл по {r.get('taught', 0)} словам. Понял, куда идёт текст: "
                              + ("слева направо." if float(d[0]) > 0 else "справа налево."))})


@bp.route("/api/vision/draw", methods=["POST"])
def api_vision_draw():
    """The hand DRAWS / WRITES a held wave as a pen trajectory — the motor twin of reading aloud. Returns
    the trajectory (with pen-up breaks) so the UI can WATCH it lay stroke by stroke, plus what the eye
    reads its OWN ink back as (sight→hand→sight closes). Body:
      {text} — WRITE a letter or a whole word FROM MEMORY (each glyph's imprinted form; needs «выучить
               алфавит» first — a human writes «кот» without a copy in front of them),
      {}     — draw whatever the eye is reading now (live)."""
    data = request.get_json(silent=True) or {}
    text = str(data.get("text") or data.get("letter") or "").strip()
    image_b64 = str(data.get("image_b64") or "").strip()
    demo = str(data.get("demo") or "").strip()
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    if vs is None:
        from process.video import VideoStream
        vs = rt._video_stream = VideoStream(rt)
    if text and not vs._letter_forms:
        return jsonify({"ok": False, "error": "алфавит ещё не выучен — нажми «📖 алфавит», чтобы впечатать формы букв"}), 400
    demo_img = None
    if image_b64:                                        # a picture the user chose from a file → redraw in colour
        import base64 as _b64, io as _io
        import numpy as _np
        from PIL import Image as _PImg
        try:
            raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
            demo_img = _np.asarray(_PImg.open(_io.BytesIO(_b64.b64decode(raw))).convert("RGB"), float)
        except Exception as e:
            return jsonify({"ok": False, "error": f"не смог прочитать картинку: {e}"}), 400
    elif demo:
        import os as _os
        import numpy as _np
        from PIL import Image as _PImg
        root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        demo_files = {"shapes": "secret.jpg", "landscape": "images.jpg"}
        path = _os.path.join(root, "media", demo_files.get(demo, ""))
        if not _os.path.exists(path):
            return jsonify({"ok": False, "error": f"нет демо-картинки «{demo}»"}), 404
        demo_img = _np.asarray(_PImg.open(path).convert("RGB"), float)   # colour — the pen tints by perceived hue
    try:
        d = vs.write(text) if text else vs.draw(image=demo_img)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    if not d:
        msg = (f"«{text}» нечем написать — эти буквы ещё не выучены («📖 алфавит»)" if text
               else "нечего рисовать — глаз ничего не видит (включи камеру/видео в «зрении» или выбери пример)")
        return jsonify({"ok": False, "error": msg}), 400
    saw = text if text else (vs.read_line().strip() if (not demo and getattr(vs, "_read_scan", None)) else "")
    read_back = vs.read_drawing().strip() if text else ""   # close the loop for WRITING; a picture isn't «read» as letters
    return jsonify({"ok": True, "traj": d["traj"], "strokes": d["strokes"], "colors": d.get("colors"),
                    "hw": d["hw"], "frame_hw": d["frame_hw"], "from_memory": d.get("from_memory", False),
                    "paint": bool(d.get("paint")), "line_w": d.get("line_w"),
                    "is_image": bool(demo or image_b64 or (not text)), "saw": saw.strip(), "read_back": read_back})


# ── Server-side drive. realtime=true (default) → FreeRun: the world in its OWN process (30fps
# shared-memory ring, ZOH motor), the substrate samples at its own cadence — viewer FPS and decision
# rate decoupled. realtime=false → DriveRun: lockstep fast-forward прожитый опыт (fills action_log
# faster than real time — the forward brake's food) + every seeded/deterministic probe.
@bp.route("/api/sim/drive/start", methods=["POST"])
def api_sim_drive_start():
    """Start the drive session. Body (all optional): {realtime: bool=true, duration_s: float,
    seed: int, frame_dt: float=0.18, thin_dt: float=0.06, track: [curv…] (drawn track), lights:
    [{frac,color}…], city: bool, eyes: bool=true, fps: float=30 (free-run world), restart: bool}.
    Depth source (DEFAULT since 08-12): «с двух глаз» — the textured pair → block-matching EARNS the
    depth, the real stereo-camera chain. eyes=false falls back to the world's own geometry riding
    every render for free; that is the ground-truth sandbox channel, and the whole tempo law reads
    depth, so on it the substrate lives in a world it has not earned. One session
    at a time; restart=true replaces a running one. NOTE: stop the browser's own video stream
    first — both feed the SAME VideoStream."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    existing = getattr(rt, "_drive_run", None)
    if existing is not None and existing.running:
        if not data.get("restart"):
            return jsonify({"ok": True, "already_running": True})
        existing.stop()
    _thin = data.get("thin_dt", 0.06)          # fast-thin steering cadence; 0/null → single-cadence
    _eng = data.get("engine")
    world_kw = {"lights": data.get("lights"),
                "seed": data.get("seed"), "city": bool(data.get("city", False)),
                "engine": _eng,                 # "carla10" (UE5) / "carla" (UE4) за тем же кольцом
                # spawn omitted → the host's CURRICULUM pick: the longest pre-junction runway
                # by the map's own waypoint walk (point 0 was a pedestrian courtyard)
                "spawn": data.get("spawn"),
                "carla_port": data.get("carla_port")}
    if bool(data.get("realtime", True)):
        from process.drive_runner import FreeRun
        run = FreeRun(
            rt,
            frame_dt=float(data.get("frame_dt", 0.18) or 0.18),
            thin_dt=float(_thin or 0.06),
            duration_s=data.get("duration_s"),
            eyes=bool(data.get("eyes", True)),
            # the CARLA world is CPU-bound in sync mode (tick + sensor encode) and the UE5
            # viewport adds its own load when the window is open — 20fps is the probed-solid
            # pace (the default 30 crawled to 7 world-fps with the window up, 2026-07-09)
            world_kw=world_kw, fps=float(data.get("fps") or
                                         (20.0 if _eng in ("carla", "carla10") else 30.0)),
            # the retina stays 256×144 (field/depth statistics are resolution-free); the CARLA
            # viewer frame rides the engine's GPU — crisper for free
            render_scale=(3 if world_kw.get("engine") in ("carla", "carla10") else 2))
    else:
        from process.drive_runner import DriveRun
        from process.metadrive_world import MetaDriveWorld
        world = MetaDriveWorld(
            w=256, h=144, lights=world_kw["lights"],
            seed=world_kw["seed"], city=world_kw["city"])
        run = DriveRun(
            rt, world,
            frame_dt=float(data.get("frame_dt", 0.18) or 0.18),
            duration_s=data.get("duration_s"),
            thin_dt=(float(_thin) if _thin else None),
            eyes=bool(data.get("eyes", True)))
    rt._drive_run = run
    vs = getattr(rt, "_video_stream", None)
    if vs is not None:
        vs._voxel_drive = None        # a fresh world = a fresh held volume (units/scene change)
    run.start()
    return jsonify({"ok": True, "mode": ("free_run" if bool(data.get("realtime", True)) else "lockstep"),
                    "eyes": run.eyes, "duration_s": run.duration_s})


@bp.route("/api/sim/drive/stop", methods=["POST"])
def api_sim_drive_stop():
    """Stop the drive loop; returns the final state (telemetry survives until the next start)."""
    rt = get_runtime()
    run = getattr(rt, "_drive_run", None)
    if run is None:
        return jsonify({"ok": True, "was_running": False})
    was = run.running
    run.stop()
    return jsonify({"ok": True, "was_running": was, **run.state(with_pov=False)})


@bp.route("/api/sim/drive/frame.jpg")
def api_sim_drive_frame():
    """The latest POV as a single JPEG (waves + fovea baked in). The UI chains these via <img>.onload
    for a smooth stream WITHOUT holding a worker thread — a long-lived MJPEG stream starves the Flask
    dev server (SSE + pollers already use threads), so short one-shot requests are the right shape.
    FreeRun: the HOST paints and encodes at the world's ~30fps — ready bytes straight from the shm
    ring, zero PIL under the server's GIL. DriveRun (lockstep): the sidecar thread as before."""
    import time as _time
    rt = get_runtime()
    run = getattr(rt, "_drive_run", None)
    if run is None:
        return Response(b"", status=404)
    ring = getattr(run, "ring", None)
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
    """The affordance field as an ISOMETRIC map — the substrate's spatial understanding drawn as a
    tilted field of tiles: the drivable corridor, oncoming movers with their raced futures, blocked
    walls, fog (unknown), the arrival-time wave and the chosen descent. Rendered server-side from the
    held field (`_last_field`, built by the parvo worker), time-gated so it never hammers the GIL the
    drive threads share. Display-only — the substrate perceives the POV camera, not this readout."""
    import io as _io
    import time as _time
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    fld = getattr(vs, "_last_field", None) if vs is not None else None
    if fld is None:
        return Response(b"", status=404)
    now = _time.time()
    cache = getattr(rt, "_field_iso_cache", None)          # (ts, jpg) — cap re-render to ~5.5fps
    if cache is not None and cache[1] is not None and (now - cache[0]) < 0.18:
        return Response(cache[1], mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
    from PIL import Image
    from process.field_view import render_field_iso
    arr = render_field_iso(fld)
    if arr is None:
        return Response(b"", status=404)
    buf = _io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=78)
    jpg = buf.getvalue()
    rt._field_iso_cache = (now, jpg)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/sim/drive/depth.jpg")
def api_sim_drive_depth():
    """The depth eye as the substrate carries it (nearness, warm=near) — the CARLA own-body
    leak was caught with exactly this view; loop-side bytes, nothing encoded here."""
    rt = get_runtime()
    vs = getattr(rt, "_video_stream", None)
    jpg = getattr(vs, "_depth_jpg", None) if vs is not None else None
    if jpg is None:
        return Response(b"", status=404)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/sim/drive/state")
def api_sim_drive_state():
    """Live readout the browser-viewer polls: POV png + fovea + motor + lap telemetry + wall_hz."""
    rt = get_runtime()
    run = getattr(rt, "_drive_run", None)
    if run is None:
        return jsonify({"ok": True, "running": False})
    st = run.state(with_pov=request.args.get("pov", "1") != "0")
    # SENSORY RELAY live readout — the top-down precision the relay applies to the input right now:
    # wake (circadian ∨ arousal tone), the visual attention (routine self-flow dims, a mover breaks
    # through), the applied visual precision (wake × attention), and whether the eye is mid-saccade.
    try:
        import numpy as _np
        _att = getattr(rt, "_relay_attention", {}) or {}
        _vs = getattr(rt, "CORTICAL_VISUAL_SLOTS", None)
        _vprec = (float(_np.asarray(rt._channel_precision[_vs[0]:_vs[1]]).mean())
                  if _vs is not None else 1.0)
        st["relay"] = {
            "wake": round(float(getattr(rt, "_relay_wake", 1.0)), 3),
            "visual_attention": round(float(_att.get("visual", 1.0)), 3),
            "visual_precision": round(_vprec, 3),
            "saccading": bool(getattr(rt, "_saccading", False)),
            "expected_visual": round(float(getattr(rt, "_relay_expected_visual", 0.0)), 3),
        }
    except Exception:
        swallowed()
    return jsonify({"ok": True, **st})


@bp.route("/api/sensor/daydream")
def api_sensor_daydream():
    """Idle visual daydream — a held образ surfaces, drifting + fading with recency (#1). The UI polls
    this when the eye is idle (no live frame), so «о чём думает» wanders the substrate's held images."""
    return jsonify({"ok": True, **get_runtime().daydream_image()})


@bp.route("/api/book/feed", methods=["POST"])
def api_book_feed():
    """Ingest long-form text → substrate. Body: {text, source?, max_sentences?}.
    Returns {ok, count, source} с new graph node ids."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    source = str(data.get("source", "book"))
    # node_type: "book_text" (default, a known fork-source) or the self-physics
    # corpus type (analogy.SELF_CORPUS_NODE_TYPE) → kept out of the analogy forks.
    node_type = str(data.get("node_type", "book_text"))
    max_sentences = max(1, min(2000, int(data.get("max_sentences", 500))))
    rt = get_runtime()
    new_ids = rt.ingest_book(
        text, source=source, max_sentences=max_sentences, node_type=node_type)
    # Char encoder absorbs book text — large corpus feed accelerates basis growth
    try:
        rt.char_encoder.absorb(text)
    except Exception:
        swallowed()
    try:
        rt.save()
    except Exception:
        swallowed()
    return jsonify({
        "ok": True,
        "count": len(new_ids),
        "source": source,
        "first_id": new_ids[0] if new_ids else None,
        "last_id": new_ids[-1] if new_ids else None,
    })


