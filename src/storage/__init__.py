"""Storage — jsonl primitives для append-only event logs (W18 Фаза 3 in progress).

W12 part Б (2026-04-30): single `JsonlStore` shared между goals_store /
plans / activity_log — устраняет дубликат `_append/_read_all/_replay` в
3 модулях. Каждый передаёт свой `fold_fn` для replay-state shape.
"""
from .jsonl_store import JsonlStore

__all__ = ["JsonlStore"]
