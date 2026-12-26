"""Named snapshots alongside the active bundle. Restoring never redirects autosave into a snapshot."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import secrets
from threading import Lock

from house.bundle import default_data_path


session_lock = Lock()
_PATTERN = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")


def _directory(rt):
    path = Path(rt.data_path or default_data_path())
    return path.parent / (path.name + ".branches")


def branches(rt):
    return sorted((p.stem for p in _directory(rt).glob("*.baddle")
                   if _PATTERN.fullmatch(p.stem) and p.is_file() and not p.is_symlink()), reverse=True)


def checkpoint(rt):
    name = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)
    output = _directory(rt) / (name + ".baddle")
    result = rt.save(output, activate=False)
    if not result["ok"]:
        raise OSError(result["error"])
    return name


def restore(rt, name):
    if name not in branches(rt):
        raise ValueError("Нет такой точки сохранения")
    if rt.drive_run is not None and rt.drive_run.is_alive():
        raise RuntimeError("Сначала остановите источник")
    # Keep the current timeline recoverable, including a life without a city.
    with rt._core:
        backup = checkpoint(rt)
        result = rt.load(_directory(rt) / (name + ".baddle"), activate=False)
        if not result["ok"]:
            raise OSError(result["error"])
    return backup
