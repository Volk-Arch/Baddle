"""JsonlStore — primitive для append-only jsonl event logs (W12 part Б).

Дубликат `_append/_read_all/_replay` API в `plans.py / goals_store.py /
activity_log.py` (1112 LOC raw) собрался в один primitive. Каждый модуль
держит instance + передаёт свой `fold_fn` для replay-state shape.

Pattern (per module):

    from .jsonl_store import JsonlStore

    _store = JsonlStore(PATH_TO_FILE, log_prefix="goals_store")

    def _append(entry: dict):
        _store.append(entry)

    def _read_all() -> list[dict]:
        return _store.read_all()

    def _replay() -> dict[str, dict]:
        return _store.replay(_fold_event)

    def _fold_event(state: dict, e: dict) -> None:
        # Mutates state in-place per event type
        ...

Не покрывает: rotation (gzip архив старых событий) — module-specific
predicate'ы решают что архивировать (goals_store rotates только closed-id;
activity_log не ротирует). Rotation остаётся per-module.

## Thread safety contract (TD #21)

`append()` использует filesystem-level atomicity '\\n'-terminated lines —
один `write()` syscall с atomic posix semantics для файлов открытых в
'a' mode. Множественные writers на same file (concurrent Flask handlers
+ daemon cognitive_loop) НЕ corrupt entries (POSIX gaurantee), но порядок
events between threads non-deterministic — caller responsible если order
matters.

`replay()` reads full file — eventually consistent с recent appends.

In-memory caching (e.g. recent events buffer) НЕ defended — assumed
single-process design. Если callers нуждаются в strong consistency между
append + replay в same thread — wrap critical section в lock.
"""
from __future__ import annotations
import json
import logging
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)


class JsonlStore:
    """Append-only jsonl event log primitive."""

    def __init__(self, path: Path, log_prefix: str = "jsonl_store"):
        """
        Args:
            path: Path к jsonl файлу.
            log_prefix: Префикс для warning'ов в log (для отладки какого
                        store'а упал append/read).
        """
        self.path = path
        self.log_prefix = log_prefix

    def append(self, entry: dict, default_ts: bool = True) -> None:
        """Atomic append одной jsonl entry.

        Args:
            entry: dict для сериализации.
            default_ts: если True (default) и entry не содержит `ts`,
                        добавляем `time.time()`.

        Failures (file IO error, serialize error) логируются warning'ом
        и swallow'ятся — append-only логи не критичны для работы.
        """
        if default_ts:
            entry.setdefault("ts", time.time())
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            log.warning(f"[{self.log_prefix}] append failed: {e}")

    def read_all(self) -> list[dict]:
        """Читает все entries из файла. Битые JSON-строки skip'аются.

        Returns: list[dict], в порядке записи. Empty list если файл
        не существует или пуст.
        """
        if not self.path.exists():
            return []
        out: list[dict] = []
        try:
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            log.warning(f"[{self.log_prefix}] read failed: {e}")
        return out

    def replay(self,
               fold_fn: Callable[[dict, dict], None],
               state_factory: Callable[[], dict] = dict) -> dict:
        """Fold events в state-dict через `fold_fn`.

        Args:
            fold_fn: callable(state, event) — mutates state in-place
                     для каждого event'а. Может бросить — exception
                     swallow'ится с debug log, replay продолжается.
            state_factory: фабрика initial state. Default: пустой dict.

        Returns: финальный state после fold всех events.
        """
        state = state_factory()
        for event in self.read_all():
            try:
                fold_fn(state, event)
            except Exception as e:
                log.debug(f"[{self.log_prefix}] fold failed for "
                           f"{event!r}: {e}")
        return state
