"""Flask app — тонкая оболочка: страница и роуты по областям."""
from __future__ import annotations

from flask import Flask, render_template

from ._core import get_runtime  # noqa: F401  — run.py импортирует отсюда

app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0     # статика без кэша


@app.route("/")
def index():
    return render_template("index.html")


from .routes import chat, config, persist, sensors  # noqa: E402

for _bp_mod in (chat, config, persist, sensors):
    app.register_blueprint(_bp_mod.bp)
