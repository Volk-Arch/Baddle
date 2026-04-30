"""NightCycleMixin — ночной cycle + REM phases для CognitiveLoop (W13 #8 extract).

Из cognitive_loop.py extracted ~255 LOC:

  - _run_night_cycle  scout + REM emotional + REM creative + consolidation (24ч)
  - _rem_emotional    pump эпизодов с |rpe| > REM_RPE_THRESHOLD за последние 100
  - _rem_creative     manual_link для embedding-близких + path-далёких пар

Все методы — instance methods на CognitiveLoop через mixin inheritance.
Class consts (NIGHT_CYCLE_INTERVAL, REM_RPE_THRESHOLD, REM_EMO_MAX_PUMPS,
REM_CREATIVE_DIST_MAX, REM_CREATIVE_PATH_MIN, REM_CREATIVE_MAX_MERGES) +
instance attr `_last_night_summary` живут на CognitiveLoop, mixin читает
через self.X.

Helpers (`self._throttled_idle`, `self.set_thinking`, `self.clear_thinking`,
`self._record_baddle_action`, `self._run_pump_bridge`) — также с парента.

Связь с W14.8-11: ночной cycle сейчас содержит scout+REM+consolidation как
sequential phases. Будущие waves расширят NREM (sequential integration),
REM (cross-batch random_old × today), synaptic homeostasis (decay all LTM).
Этот mixin — точка приложения для тех расширений.
"""
import logging
from typing import Optional

from ..graph_logic import _graph
from .signals import Signal

log = logging.getLogger(__name__)


class NightCycleMixin:
    """Ночной 24ч cycle с 6 phases. См. module docstring."""

    def _run_night_cycle(self, ctx) -> Optional[Signal]:
        """24ч ночной цикл — Scout + REM emotional + REM creative + Consolidation.

        5 phases: scout pump+save, REM emotional pump, REM creative merge,
        consolidation (decay/prune/archive), patterns detect, goals rotation.

        Side effects: _last_night_summary, scout_bridge action в графе.
        Phase B (2026-04-25): экстрагировано из _check_night_cycle.
        Returns: Signal с urgency=0.6 (fixed daily) или None.
        """
        if not self._throttled_idle("_last_night_cycle", self.NIGHT_CYCLE_INTERVAL):
            return None
        log.info("[cognitive_loop] night cycle starting")
        self.set_thinking("scout", {"phase": "night"})

        summary: dict = {}

        # Phase 1: Scout pump+save
        if len(_graph.get("nodes", [])) >= 5:
            bridge = self._run_pump_bridge(max_iterations=2, save=True)
            summary["scout"] = {
                "bridge_saved": bridge is not None,
                "bridge_text": (bridge.get("text", "") if bridge else "")[:60],
            }
            # Action Memory: ночной scout-save = action. Outcome 24ч.
            if bridge:
                self._record_baddle_action(
                    "scout_bridge",
                    text=f"Night scout: {(bridge.get('text') or '')[:120]}",
                    extras={"quality": round(bridge.get("quality", 0), 3)},
                )
        else:
            summary["scout"] = {"skipped": "graph_too_small"}

        # Phase 2: REM emotional
        summary["rem_emotional"] = self._rem_emotional()

        # Phase 3: REM creative
        summary["rem_creative"] = self._rem_creative()

        # Phase 4: Consolidation (decay → prune → archive)
        try:
            from .consolidation import consolidate_all
            res = consolidate_all()
            summary["consolidation"] = {
                "decayed": res.get("decay", {}).get("decayed", 0),
                "pruned": res.get("content", {}).get("removed", 0),
                "archived": res.get("state", {}).get("archived", 0),
            }
        except Exception as e:
            summary["consolidation"] = {"error": str(e)}

        # Phase 5: Patterns detector (weekday × activity → исход)
        try:
            from ..patterns import detect_all
            detected = detect_all(days_back=21)
            summary["patterns"] = {"detected": len(detected)}
        except Exception as e:
            summary["patterns"] = {"error": str(e)}

        # Phase 6: Rotation goals.jsonl (gzip старых завершённых событий)
        try:
            from ..goals_store import rotate_if_needed
            rotated = rotate_if_needed()
            summary["rotation"] = {"archived_file": rotated}
        except Exception as e:
            summary["rotation"] = {"error": str(e)}

        s = summary
        cs = s.get("consolidation", {}) or {}
        text = (
            f"Ночной цикл: "
            f"Scout {'+мост' if s['scout'].get('bridge_saved') else 'пропуск'} · "
            f"REM эмо pump {s['rem_emotional'].get('pumped', 0)} · "
            f"REM merge {s['rem_creative'].get('merged', 0)} · "
            f"decay {cs.get('decayed', 0)} / "
            f"прунинг {cs.get('pruned', 0)} / "
            f"архив {cs.get('archived', 0)}"
        )
        # Side effects (preserved): persist summary outside alerts queue —
        # briefing reads _last_night_summary directly. Bridge from scout
        # phase goes to BRIDGE_KINDS action в графе for morning briefing query.
        self._last_night_summary = dict(summary)
        # W14.5c-3: bridge уже записан в граф через _record_baddle_action в Phase 1
        # (line ~1019). Параллельный _recent_bridges deque удалён.
        log.info(f"[cognitive_loop] night cycle done: {text}")
        self.clear_thinking()

        import datetime as _dt
        today_str = _dt.date.today().strftime("%Y-%m-%d")
        return Signal(
            type="night_cycle",
            urgency=0.6,
            content={
                "type": "night_cycle",
                "severity": "info",
                "text": text,
                "text_en": text,
                "summary": summary,
            },
            expires_at=ctx.now + 43200,   # 12h — overnight summary stays fresh
            dedup_key=f"night_cycle:{today_str}",
            source="detect_night_cycle",
        )

    # ── REM emotional: прогон эпизодов с высоким |rpe| через Pump ──

    def _rem_emotional(self) -> dict:
        """Находит state_nodes с |recent_rpe| > REM_RPE_THRESHOLD за последние 100
        записей, берёт их content_touched, запускает Pump между парой.

        Эффект: эмоционально-насыщенные эпизоды получают новую переработку —
        рождаются новые связи именно поверх тех нод которые удивили.
        """
        from ..state_graph import get_state_graph
        from .pump import pump

        try:
            entries = get_state_graph().read_all()
        except Exception as e:
            return {"pumped": 0, "error": f"read_failed: {e}"}

        candidates: list[tuple[float, list]] = []
        seen_pair: set = set()
        for entry in entries[-100:]:
            snap = entry.get("state_snapshot") or {}
            neuro = snap.get("neurochem") or {}
            rpe = neuro.get("recent_rpe")
            if not isinstance(rpe, (int, float)):
                continue
            if abs(rpe) < self.REM_RPE_THRESHOLD:
                continue
            touched = entry.get("content_touched") or []
            if len(touched) < 2:
                continue
            sig = tuple(sorted(touched[:2]))
            if sig in seen_pair:
                continue
            seen_pair.add(sig)
            candidates.append((abs(float(rpe)), list(touched)))

        if not candidates:
            return {"pumped": 0, "candidates": 0}

        # Самые неожиданные эпизоды сначала
        candidates.sort(key=lambda x: -x[0])
        nodes = _graph.get("nodes", [])
        pumped = 0
        for _, touched in candidates[:self.REM_EMO_MAX_PUMPS]:
            valid = [
                t for t in touched
                if 0 <= t < len(nodes)
                and nodes[t].get("embedding")
                and nodes[t].get("type") in ("hypothesis", "thought")
            ]
            if len(valid) < 2:
                continue
            try:
                result = pump(valid[0], valid[1], max_iterations=1, lang="ru")
                if result and not result.get("error") and result.get("all_bridges"):
                    pumped += 1
            except Exception as e:
                log.debug(f"[rem_emotional] pump failed: {e}")
        return {"pumped": pumped, "candidates": len(candidates)}

    # ── REM creative: пары близкие в embedding + далёкие в пути графа ──

    def _rem_creative(self) -> dict:
        """Находит «далёких но близких» — content ноды с distinct(emb) < 0.2
        при BFS-расстоянии по графу ≥ 3, ставит manual_link между ними.

        Это **парадоксальные связи**: ноды думают похожее но не связаны
        путём. Creative merge — ночной мостик между ними. Без LLM синтеза
        (дорого) — просто manual_link + alert; collapse юзер делает явно.
        """
        from ..main import distinct
        from collections import defaultdict, deque
        import numpy as np

        nodes = _graph.get("nodes", [])
        if len(nodes) < 6:
            return {"merged": 0, "reason": "graph_too_small"}

        # Adjacency из similarity-edges + directed
        adj = defaultdict(set)
        from ..graph_logic import _compute_edges
        try:
            sim_edges = _compute_edges(nodes, threshold=0.91, sim_mode="embedding")
        except Exception as e:
            return {"merged": 0, "error": f"edges_failed: {e}"}
        for e in sim_edges:
            adj[e["from"]].add(e["to"])
            adj[e["to"]].add(e["from"])
        for pair in _graph.get("edges", {}).get("directed", []) or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                a, b = pair
                adj[a].add(b); adj[b].add(a)

        def path_dist(start: int, goal: int, cap: int = 6) -> int:
            if start == goal:
                return 0
            visited = {start}
            queue = deque([(start, 0)])
            while queue:
                node, d = queue.popleft()
                if d >= cap:
                    continue
                for n in adj[node]:
                    if n in visited:
                        continue
                    if n == goal:
                        return d + 1
                    visited.add(n)
                    queue.append((n, d + 1))
            return cap

        active = [
            (i, n) for i, n in enumerate(nodes)
            if n.get("depth", 0) >= 0
            and n.get("type") in ("hypothesis", "thought")
            and n.get("embedding")
        ]

        candidates: list[tuple[float, int, int, int]] = []
        for ii in range(len(active)):
            for jj in range(ii + 1, len(active)):
                i, ni = active[ii]
                j, nj = active[jj]
                va = np.asarray(ni["embedding"], dtype=np.float32)
                vb = np.asarray(nj["embedding"], dtype=np.float32)
                d_emb = float(distinct(va, vb))
                if d_emb > self.REM_CREATIVE_DIST_MAX:
                    continue
                pd = path_dist(i, j)
                if pd < self.REM_CREATIVE_PATH_MIN:
                    continue
                candidates.append((d_emb, pd, i, j))

        if not candidates:
            return {"merged": 0, "candidates": 0}

        # Самые парадоксальные сначала: близкие в emb, далёкие в path
        candidates.sort(key=lambda x: (x[0], -x[1]))

        merged = 0
        insights: list[dict] = []
        manual_links = _graph["edges"].setdefault("manual_links", [])
        for d_emb, pd, i, j in candidates[:self.REM_CREATIVE_MAX_MERGES]:
            pair = [min(i, j), max(i, j)]
            if pair in manual_links:
                continue
            manual_links.append(pair)
            merged += 1
            insights.append({
                "node_a": i, "text_a": nodes[i].get("text", "")[:60],
                "node_b": j, "text_b": nodes[j].get("text", "")[:60],
                "d_emb": round(d_emb, 3), "path_dist": pd,
            })

        return {"merged": merged, "candidates": len(candidates),
                "insights": insights}
