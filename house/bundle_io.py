"""Persistence I/O: paths, bundle version, runtime config. Stdlib-only leaf."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# override: BADDLE_DATA_PATH or Runtime(data_path=)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_PATH = _REPO_ROOT / "data" / "v2" / "baddle.json"
# LLM settings (app settings, not lived state): file > ENV > default; an explicit `llm_config` skips the file
_RUNTIME_CONFIG_PATH = _REPO_ROOT / "data" / "v2" / "runtime_config.json"
BUNDLE_VERSION = "baddle-v10.5"   # другую версию загрузка отказывает вслух; v10.5 — задержки синапсов «что за чем»; v10.4 — связи объяснения среды (что объясняет сборку; сирот нет); v10.3 — вид вещи частями (2 × 8 × ориентации ⊕ цвет); v10.2 — клетки места отвечают раскладкой, норма шага видов в связке; v10.1 — починка руками: масса пробуждения ночи, суммы формы толчка, колено уха; v10.0 — один проход переписи: новая форма всех органов (среда, вещи и места, ночь, слух, тело); v9.2 — суммы мышцы-фильтра звена; v9.1 — синапсы растут в зерне, клетки места, сцены вещей, тождество одним законом; v9.0 — коды слов живого банка улитки; эпизод гиппокампа без вида


def dumps_bundle(data: dict) -> str:
    """Compact JSON, floats rounded in place to 6 decimals (below the substrate's resolution; decimals, not significant
    digits, so a Unix timestamp keeps its integer part)."""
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
    """Config dict, or None if missing, corrupt or not a dict."""
    if not _RUNTIME_CONFIG_PATH.exists():
        return None
    try:
        with _RUNTIME_CONFIG_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _save_runtime_config_file(data: dict) -> bool:
    """Atomic write; False on failure."""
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
    env = os.environ.get("BADDLE_DATA_PATH", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _DEFAULT_DATA_PATH
