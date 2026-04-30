"""Storage — jsonl primitives + 5 append-only event logs (W18 Фаза 3 ✅).

W18 ontology branch H — техническая I/O layer, отделённая от концептуальной
memory (graph, workspace, state_graph, consolidation):

  - jsonl_store.py    — primitive (W12 part Б, 2026-04-30)
  - goals_store.py    — append-only event log целей (oneshot/recurring/constraint)
  - plans.py          — карта будущего (events + recurring habits)
  - activity_log.py   — manual ground-truth трекер (start/stop/...)
  - tasks.py          — задачный слой (W12 part А) между goals и activity_log
  - recurring.py      — read-only filter view над goals_store

5 stores используют `JsonlStore(path, log_prefix)` instance + thin
`_append/_read_all/_replay` wrappers + extracted `_fold_*_event` функции.
"""
from .jsonl_store import JsonlStore

__all__ = ["JsonlStore"]
