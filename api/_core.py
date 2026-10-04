"""Shared runtime singleton for the Flask layer.

`get_runtime()` lazily builds the one Runtime and hands it to every route
blueprint (api/routes/*) and to the app shell. Kept free of Flask imports so
blueprints depend on it without a cycle (app → routes → _core → runtime).
"""

from __future__ import annotations

from house.runtime import Runtime

_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        # Hydrate from the saved bundle if one exists (missing file → fresh substrate, never raises);
        # BADDLE_AUTO_LOAD=0 starts cold.
        import os
        auto_load = os.environ.get("BADDLE_AUTO_LOAD", "1") != "0"
        _runtime = Runtime(auto_load=auto_load)
    return _runtime
