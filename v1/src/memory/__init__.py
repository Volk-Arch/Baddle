"""Memory — STM (workspace) + LTM (graph) substrate.

Реализует ветвь H.3 онтологии (см. examples/ontology-v3-baddle-branch.md).

Содержит:
  - workspace.py — STM scope-flag layer (W14.1+ scope/expires_at primitives)
  - graph_logic.py — LTM operations (nodes/edges, _bayesian_update_distinct,
    record_action, snapshot, capacity-aware Bayes-freeze, Beta-prior)
  - state_graph.py — episodic memory (тиков history, replay)
  - consolidation.py — hebbian decay + REM-style merge + archive (night cycle)

W18 Фаза 2 done 2026-04-30: 3 файла мигрировали из `src/` корня и
`src/process/` через git mv + import sweep.
"""
from . import workspace, graph_logic, state_graph, consolidation
from .consolidation import consolidate_all

__all__ = [
    "workspace",
    "graph_logic",
    "state_graph",
    "consolidation",
    "consolidate_all",
]
