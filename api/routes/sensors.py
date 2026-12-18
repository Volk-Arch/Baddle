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


@bp.route("/api/voice/phoneme_thought", methods=["POST"])
def api_voice_phoneme_thought():
    """Способ 1 (без текста): разворачивает текущую мысль/чанк Baddle через 10D фонемный кристалл `MC_ph`
    и синтезирует речь напрямую из моторных фонем → WAV (+ X-Phonemes)."""
    import io as _io
    import numpy as _np
    from scipy.io import wavfile as _wavfile
    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    target = data.get("target")
    ipa, sr_out, wave = rt.speak_wave_phonemes(target=target)
    wave = _np.asarray(wave, dtype=_np.float32)
    if wave.size == 0:
        return jsonify({"ok": False, "error": "no phonemes decoded from current 10D wave", "ipa": ipa}), 404
    peak = float(_np.max(_np.abs(wave))) or 1.0
    pcm = (wave / peak * 0.88 * 32767).astype(_np.int16)
    buf = _io.BytesIO()
    _wavfile.write(buf, sr_out, pcm)
    buf.seek(0)
    return Response(buf.read(), mimetype="audio/wav", headers={"X-Phonemes": ipa.encode("utf-8").decode("latin-1", "ignore")})


@bp.route("/api/voice/strip_labels", methods=["POST"])
def api_voice_strip_labels():
    """Стирает текстовые ярлыки `bc._labels` и переводит память в чистый 10D режим без текста."""
    rt = get_runtime()
    n_del = rt.strip_text_labels()
    rt.configure({"use_text_labels": False})
    rt.persist_runtime_config()
    return jsonify({"ok": True, "removed": n_del, "use_text_labels": False})


@bp.route("/api/voice/wave_audio", methods=["POST"])
def api_voice_wave_audio():
    """Способ 2 (обратная кохлея, 0 текста и 0 фонем): проецирует текущую 10D волну `bc.H` (или сборку `target`)
    напрямую через слуховую кору `M_aud` → Griffin–Lim → WAV."""
    import io as _io
    import numpy as _np
    from scipy.io import wavfile as _wavfile
    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    target = data.get("target")
    sr_out, wave = rt.hear_wave_thought(wave=target)
    wave = _np.asarray(wave, dtype=_np.float32)
    if wave.size == 0:
        return jsonify({"ok": False, "error": "empty wave audio"}), 404
    peak = float(_np.max(_np.abs(wave))) or 1.0
    pcm = (wave / peak * 0.88 * 32767).astype(_np.int16)
    buf = _io.BytesIO()
    _wavfile.write(buf, sr_out, pcm)
    buf.seek(0)
    return Response(buf.read(), mimetype="audio/wav")


@bp.route("/api/audio/feed", methods=["POST"])
def api_audio_feed():
    """Единый сырой слуховой вход: принимает WAV-файл (raw body или multipart 'file') и прогоняет
    прямо в `Runtime.hear_audio()` (улитка → VAD → 10D кристалл + обратная кохлея, 0 текста!)."""
    import io as _io
    import numpy as _np
    from scipy.io import wavfile as _wavfile
    rt = get_runtime()
    raw = request.files["file"].read() if "file" in request.files else request.get_data()
    if not raw:
        return jsonify({"ok": False, "error": "empty audio payload"}), 400
    try:
        sr_in, x = _wavfile.read(_io.BytesIO(raw))
    except Exception as e:
        return jsonify({"ok": False, "error": f"bad wav: {e}"}), 400
    x = _np.asarray(x, dtype=_np.float32)
    if x.dtype != _np.float32 or float(_np.max(_np.abs(x))) > 1.5:
        x = x / 32768.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    source = str(request.args.get("source", "microphone"))
    res = rt.hear_audio(x, sr=int(sr_in), source=source)
    return jsonify({"ok": True, "events": res["events"], "episodes": len(res["episodes"]), "source": source})


@bp.route("/api/radio/start", methods=["POST"])
def api_radio_start():
    """Включает потоковый слуховой приёмник `RadioFeed` (URL интернет-радио или путь к WAV/MP3 файлу)."""
    from world.radio import RadioFeed
    rt = get_runtime()
    data = request.get_json(silent=True) or {}
    source = str(data.get("source") or "").strip()
    if not source:
        return jsonify({"ok": False, "error": "source (URL или путь к аудиофайлу) обязателен"}), 400
    if rt.radio_feed is not None and rt.radio_feed.is_alive():
        rt.radio_feed.stop()
    continuous = bool(data.get("continuous", False))
    feed = RadioFeed(rt, source=source, continuous=continuous,
                     chunk_s=float(data.get("chunk_s", 0.12 if continuous else 2.0)),
                     realtime=bool(data.get("realtime", True)), loop=bool(data.get("loop", False)))
    rt.radio_feed = feed
    feed.start()
    return jsonify({"ok": True, **feed.state()})


@bp.route("/api/radio/stop", methods=["POST"])
def api_radio_stop():
    """Останавливает потоковый слуховой приёмник `RadioFeed`."""
    rt = get_runtime()
    if rt.radio_feed is None:
        return jsonify({"ok": True, "running": False})
    rt.radio_feed.stop()
    return jsonify({"ok": True, **rt.radio_feed.state()})


@bp.route("/api/radio/state")
def api_radio_state():
    """Статус потокового слухового входа `RadioFeed`."""
    rt = get_runtime()
    if rt.radio_feed is None:
        return jsonify({"ok": True, "running": False})
    return jsonify({"ok": True, **rt.radio_feed.state()})


@bp.route("/api/mind/crystal.jpg")
def api_mind_crystal():
    """Живая 2D-проекция 10D квазикристалла Z[τ]¹⁰ (`H`, `H_play`, `H_echo`) → JPEG."""
    rt = get_runtime()
    return Response(rt.crystal_jpeg(size=240), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/mind/imagery.jpg")
def api_mind_imagery():
    """Внутренний визуальный образ из обратной сетчатки V1 (`M_vis @ H(t)`) → JPEG."""
    rt = get_runtime()
    target = (request.args.get("target") or "").strip() or None
    return Response(rt.imagine_jpeg(wave=target, out_size=192), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@bp.route("/api/mind/state")
def api_mind_state():
    """Сводка живого 10D состояния для показа в веб-интерфейсе."""
    rt = get_runtime()
    with rt._core:
        bc = rt.substrate.belief_core
        now = bc.now()
        held = [{"key": str(k), "label": now.voice(k) or str(k), "val": round(float(v), 2)} for k, v in now.held()[:8]]
        return jsonify({
            "ok": True,
            "assemblies": int(bc._m),
            "h_play": bool(bc._play_active),
            "use_text_labels": bool(rt.use_text_labels),
            "speech_mode": str(rt.speech_mode),
            "phonemes": len(rt.cortex.phonemes),
            "visual_traces": len(rt.imagery._seen_keys),
            "sleep_pressure": round(float(rt.night.pressure(now.mass())), 2),
            "theme": now.theme(8),
            "held": held,
        })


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
    if data.get("source") == "mini_city":
        from world.mini_city import MiniStreetRun
        run = MiniStreetRun(rt)
        run.start()
        return jsonify({"ok": True, "mode": "mini_city"})
    if data.get("source") == "ttt":
        from world.arcade import TTTRun
        run = TTTRun(rt, human=bool(data.get("human", False)))
        run.start()
        return jsonify({"ok": True, "mode": "ttt", "human": run.human})
    if data.get("source") == "dot":
        from world.arcade import DotRun
        run = DotRun(rt)
        run.start()
        return jsonify({"ok": True, "mode": "dot"})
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


@bp.route("/api/sim/ttt/move", methods=["POST"])
def api_sim_ttt_move():
    """Ход человека (O) по клетке 0..8 или сброс доски (`reset: true`) в живом `TTTRun`."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    run = rt.drive_run
    if run is None or not hasattr(run, "human_move"):
        return jsonify({"ok": False, "error": "ttt not running"}), 400
    if data.get("reset"):
        run.reset_board()
        return jsonify({"ok": True, **run.state()})
    ok = run.human_move(int(data.get("cell", -1)))
    return jsonify({"ok": ok, **run.state()})


@bp.route("/api/book/feed", methods=["POST"])
def api_book_feed():
    """{text, source?, max_sentences?} → the ear → {ok, count, source}."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    source = str(data.get("source", "book"))
    if source == "user_message":                                    # голос эпизода — его провенанс у рта
        return jsonify({"ok": False, "error": "голос собеседника — не книга"}), 400
    max_sentences = max(1, min(2000, int(data.get("max_sentences", 500))))
    rt = get_runtime()
    count = int(rt.hear(text, source=source, max_sentences=max_sentences)["sentences"])   # звучит в часах мира; связку пишет автосейв
    return jsonify({"ok": True, "count": count, "source": source})
