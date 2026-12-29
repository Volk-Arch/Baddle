"""Flask app — thin UI shell for Baddle-Zero (no LLM)."""
from __future__ import annotations

from flask import Flask, render_template

from .routes.chat import bp as chat_bp
from .routes.persist import bp as persist_bp
from .routes.sensors import bp as sensors_bp

app = Flask(__name__, template_folder="templates", static_folder="static")
for _bp in (chat_bp, persist_bp, sensors_bp):
    app.register_blueprint(_bp)


@app.route("/")
def index():
    return render_template("index.html")
