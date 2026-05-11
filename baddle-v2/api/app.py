"""Flask app для baddle-v2 UI.

Routes:
- GET /              — UI page
- GET /api/state     — JSON snapshot
- POST /api/tick     — run N ticks
- POST /api/chat     — chat round (LLMGateway)
- POST /api/feedback — push manual sensor reading

Run: `python -m api.app` from baddle-v2/ directory.
"""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from .runtime import Runtime


app = Flask(__name__)
_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    return jsonify(get_runtime().state_snapshot())


@app.route("/api/tick", methods=["POST"])
def api_tick():
    data = request.get_json(silent=True) or {}
    n = max(1, min(500, int(data.get("n", 1))))
    rt = get_runtime()
    rt.tick(n)
    return jsonify(rt.state_snapshot())


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    rt = get_runtime()
    try:
        response, state = rt.chat(text)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({"response": response, "state": state})


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    """Push manual sensor reading (для testing без real Polar).

    Body: {"source": str, "kind": str, "metrics": {sensor_name: value}}
    """
    from sensors.stream import SensorReading

    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    reading = SensorReading(
        ts=rt.loop.ts,
        source=str(data.get("source", "manual")),
        kind=str(data.get("kind", "checkin")),
        metrics={k: float(v) for k, v in (data.get("metrics") or {}).items()},
    )
    rt.sensor_stream.push(reading)
    return jsonify({"ok": True, "stream_size": len(rt.sensor_stream)})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
