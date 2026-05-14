"""Flask routes split по доменам (W14.6 — extracts из assistant.py).

Blueprint объявляется здесь, child modules регистрируют routes через
`@assistant_bp.route(...)`. Каждый child file — один домен:

  chat.py       — /assist + /assist/state + /assist/feedback + chat/*
  goals.py      — /goals/* (list/add/complete/recurring/constraints/...)
  activity.py   — /activity/* (start/stop/history/...)
  plans.py      — /plan/* (today/add/complete/skip/delete)
  checkins.py   — /checkin/* (add/latest/history)
  profile.py    — /profile/* (get/add/remove/context/learn)
  briefings.py  — /assist/morning + /assist/weekly + /assist/alerts
  tasks.py      — /tasks/* (W12 part А)
  transfer.py   — /analogy/* (W16.2 analogy injection)
  misc.py       — /sensor/* + /patterns/* + /debug/* + /assist/decompose

`assistant_bp` Blueprint регистрируется ui.py через
`from src.io.routes import assistant_bp` (assistant.py shim
dropped W18 closure 2026-05-02 per Rule 10).
"""
from flask import Blueprint

assistant_bp = Blueprint("assistant", __name__)

# Child modules регистрируют routes (импорт triggers @assistant_bp.route).
from . import chat, goals, profile, activity, plans, checkins, briefings, misc, tasks, transfer
__all__ = ["assistant_bp", "chat", "goals", "profile", "activity", "plans",
           "checkins", "briefings", "misc", "tasks", "transfer"]
