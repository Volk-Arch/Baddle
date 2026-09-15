"""Persistence I/O primitives — paths, bundle version, runtime-config read/write.

The "where & how state is persisted" concern, split out of api/runtime.py so the
PersistenceMixin can share these names without importing the god-object. A leaf
module (stdlib only) → both runtime.py and runtime_persistence.py import from it
with no cycle.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# Persistence — single bundled JSON file. Default lives в `data/v2/`
# at repo root (gitignored). V2 moved к root 2026-05-15; V1 still в
# `v1/` subdir с its own `data/` files. Override via BADDLE_DATA_PATH
# или explicit Runtime(data_path=).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_PATH = _REPO_ROOT / "data" / "v2" / "baddle.json"
# Runtime config — LLM + embedder settings persisted separately от substrate
# bundle. Config = app settings (which model, which embedder, api_url/key),
# bundle = substrate's lived state (waves, graph, memory). Distinct domains
# с distinct lifecycles (config rarely changes, bundle every save_interval).
# Precedence at boot: ENV var > config file > built-in default.
_RUNTIME_CONFIG_PATH = _REPO_ROOT / "data" / "v2" / "runtime_config.json"
BUNDLE_VERSION = "baddle-v2.2"   # 09-16: масса пробуждения ⊕ прожитые близости голосов; 09-13: связка без умолчаний — старая отказывает вслух


def dumps_bundle(data: dict) -> str:
    """Serialise a bundle the way a MACHINE reads it — compact, and without float64's tail.

    A warmed-up school snapshot measured 40.6 MB, and 27 of those were formatting rather than
    substrate: `indent=2` printed every phase on its own padded line (15.2 MB of whitespace), and
    full float repr spent another 12 MB on digits below 1e-6. Phases are ANGLES and weights live in
    [0, 1] — a millionth of a radian is far under anything the substrate resolves, and of the
    1 273 613 numbers in that file exactly 135 (0.011%) are small enough to round to zero.

    DECIMALS, not significant digits: `round(x, 6)` leaves a Unix timestamp's whole integer part
    intact, while `%.6g` would have silently thrown away minutes. Rounds in place — the bundle is
    built fresh per save and thrown away after.
    """
    def _round(obj):
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        for k, v in items:
            if isinstance(v, float):
                obj[k] = round(float(v), 6)
            elif isinstance(v, (dict, list)):
                _round(v)
        return obj

    return json.dumps(_round(data), ensure_ascii=False, separators=(",", ":"))


def _load_runtime_config_file() -> dict | None:
    """Read persisted runtime config от _RUNTIME_CONFIG_PATH.

    Returns the parsed dict, или None если file missing / corrupt / wrong shape.
    """
    if not _RUNTIME_CONFIG_PATH.exists():
        return None
    try:
        with _RUNTIME_CONFIG_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _save_runtime_config_file(data: dict) -> bool:
    """Atomic JSON write of `data` к _RUNTIME_CONFIG_PATH (tmp + os.replace)."""
    try:
        _RUNTIME_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8",
            dir=_RUNTIME_CONFIG_PATH.parent, delete=False, suffix=".tmp",
        ) as tmp:
            tmp.write(payload)
            tmp_path = tmp.name
        os.replace(tmp_path, _RUNTIME_CONFIG_PATH)
        return True
    except Exception:
        return False


def default_data_path() -> Path:
    """Resolve persistence path: env override → packaged default."""
    env = os.environ.get("BADDLE_DATA_PATH", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _DEFAULT_DATA_PATH
