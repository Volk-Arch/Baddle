"""Shared runtime singleton for the Flask layer.

`get_runtime()` lazily builds the one Runtime and hands it to every route
blueprint (api/routes/*) and to the app shell. Kept free of Flask imports so
blueprints depend on it without a cycle (app → routes → _core → runtime).
"""

from __future__ import annotations

from .runtime import Runtime

_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        # auto_load=True so friend-opens-2nd-time hydrates от data/baddle.json
        # if it exists. Missing file → fresh substrate, never raises.
        # Env var override: BADDLE_AUTO_LOAD=0 disables (conftest sets для test
        # isolation чтобы accumulated persistence file не leaked в pytest).
        import os
        auto_load = os.environ.get("BADDLE_AUTO_LOAD", "1") != "0"
        _runtime = Runtime(auto_load=auto_load)
    return _runtime
