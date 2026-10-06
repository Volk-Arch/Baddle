"""Runtime singleton for the Flask layer; no Flask imports — no cycle (app → routes → _core → runtime)."""

from __future__ import annotations

from house.runtime import Runtime

_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        # hydrates from the saved bundle (missing → fresh, never raises); BADDLE_AUTO_LOAD=0 starts cold
        import os
        auto_load = os.environ.get("BADDLE_AUTO_LOAD", "1") != "0"
        _runtime = Runtime(auto_load=auto_load)
    return _runtime
