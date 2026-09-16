"""Flask app — тонкая оболочка: страница, поток микрофона, роуты по областям."""
from __future__ import annotations

from flask import Flask, render_template
from flask_sock import Sock

from ._core import get_runtime  # noqa: F401  — run.py импортирует отсюда
from utils.swallow import swallowed

app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0     # статика без кэша — правки видны по перезагрузке
sock = Sock(app)


@app.route("/")
def index():
    return render_template("index.html")


@sock.route("/ws/audio")
def ws_audio(ws):
    """Непрерывный поток микрофона: клиент шлёт Float32 блоками по 4096 отсчётов на 22050 Гц, субстрат слышит."""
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
                        rt.ear.feed_audio(samples, streaming=True)
                except Exception:
                    swallowed()
    except Exception:
        swallowed()


from .routes import chat, config, persist, sensors, wave  # noqa: E402

for _bp_mod in (chat, config, persist, sensors, wave):
    app.register_blueprint(_bp_mod.bp)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
