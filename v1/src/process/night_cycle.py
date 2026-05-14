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
import math
import time
from typing import Optional

import numpy as np

from ..memory.graph_logic import _graph, graph_lock, _bump_evidence
from ..substrate.distinct import cosine_similarity
from ..memory import workspace
from .signals import Signal

log = logging.getLogger(__name__)


# ── W14.8 sequential integration thresholds ─────────────────────────

# Composite quality(N) cutoff: workspace ноды с quality ниже — archive
# (не интегрируем). См. _quality() helper.
WORKSPACE_QUALITY_THRESHOLD = 0.2

# Composite quality(N) — spec'овский «evidence/references/recency» (Power
# formula closed via Slice 5 → blocker rationale dropped). 4 канала с
# разными весами, sum → ∈ [0, 1].
QUALITY_W_URGENCY = 0.45        # primary push signal — dominant вес
QUALITY_W_RECENCY = 0.25        # newer = relevant для night integration
QUALITY_W_EVIDENCE = 0.20       # verified content (related_to/contradicts)
QUALITY_W_REFERENCES = 0.10     # connected nodes (overnight_insight refs)

QUALITY_RECENCY_HALFLIFE_H = 24.0   # 1-day half-life — past day работы priority
QUALITY_EVIDENCE_CAP = 5.0          # 5 evidence items → score=1.0
QUALITY_REFERENCES_CAP = 3.0        # 3 inbound refs → score=1.0


def _node_timestamp(node: dict) -> Optional[float]:
    """Extract Unix timestamp из node — handle оба формата.

    `committed_at` хранится как float (workspace.record_committed на
    `time.time()`). `created_at` хранится как ISO datetime string
    (graph_logic._add_node на `datetime.now(timezone.utc).isoformat()`).
    Returns None если ни одного валидного timestamp нет.
    """
    ts = node.get("committed_at")
    if isinstance(ts, (int, float)):
        return float(ts)
    raw = node.get("created_at")
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str) and raw:
        try:
            from datetime import datetime
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except (ValueError, AttributeError):
            return None
    return None


def _quality(node: dict, now: Optional[float] = None) -> float:
    """W14.8 composite quality(N) — urgency × recency × evidence × references.

    Заменяет MVP «quality = urgency only». Power formula closed (Slice 5)
    дал continuous decision layer — quality поднимается на тот же уровень
    composite scoring вместо single-channel proxy.

    Returns: ∈ [0, 1] weighted sum по 4 каналам.
    """
    now = now if now is not None else time.time()

    # Explicit None check — urgency=0.0 валидное значение (низкий приоритет),
    # `or` swallow'нул бы его в default 0.5.
    u_raw = node.get("urgency")
    u = float(u_raw if u_raw is not None else 0.5)

    # Recency: exponential decay от commit time. Свежая нода ≈ 1.0,
    # 24h ≈ 0.5, 48h ≈ 0.25. Если timestamp отсутствует — recency=1.0
    # (treat as fresh, не штрафуем).
    ts = _node_timestamp(node)
    if ts is None:
        recency = 1.0
    else:
        age_h = max(0.0, (float(now) - ts) / 3600.0)
        recency = math.exp(-age_h * math.log(2) / QUALITY_RECENCY_HALFLIFE_H)

    # Evidence: count supporting/contradicting items (через _bump_evidence).
    e_n = len(node.get("evidence") or [])
    e_score = min(1.0, e_n / QUALITY_EVIDENCE_CAP)

    # References: outbound refs (overnight_insight refs / synthesized_from).
    refs = node.get("references") or node.get("synthesized_from") or []
    r_score = min(1.0, len(refs) / QUALITY_REFERENCES_CAP)

    return (QUALITY_W_URGENCY * u
            + QUALITY_W_RECENCY * recency
            + QUALITY_W_EVIDENCE * e_score
            + QUALITY_W_REFERENCES * r_score)

# Cosine similarity thresholds для merge / related decisions.
# MERGE: «уже знаем эту мысль» — link + evidence bump на existing.
# RELATED (mid-distance): «semantically resonant но не связаны» — новый edge.
# Ниже RELATED — ноды слишком далеки, не emit edge.
MERGE_THRESHOLD = 0.92
RELATED_THRESHOLD = 0.7

# Если ≥ N mid-distance neighbors — very_resonant → emit overnight_insight.
INSIGHT_RESONANCE_TH = 2

# Cap на batch — не интегрируем больше 50 нод за ночь.
MAX_INTEGRATION_BATCH = 50

# Wall-time cap per integration pass (spec: max 5 мин). После — break loop,
# remaining nodes archive с reason='time_budget_exceeded'.
MAX_INTEGRATION_TIME_S = 300.0

# Cap на noted queries за ночь (W14.9 lazy recall consumer).
MAX_QUERIES_PROCESSED = 20

# ── W14.10 cross-batch REM scout caps ───────────────────────────────
#
# LLM budget: today_batch_size × REMOTE_OLDS_PER_NEW calls для remote phase.
# 3 olds per new — на today=20 нод → 60 calls, ночной cycle не hot path.
# Если по use observations remote bridges окажутся шумными — снизить до 2/1.

INTERNAL_PAIRS_CAP = 3              # сколько pairs внутри today_batch проверить
REMOTE_OLDS_PER_NEW = 3             # сколько random old LTM нод за каждую today
INTERNAL_QUALITY_TH = 0.5           # порог bridge.quality для cross_batch_insight
REMOTE_QUALITY_TH = 0.6             # порог для remote_association

# ── W14.11 synaptic homeostasis (Tononi & Cirelli 2014) ─────────────
#
# DECAY_FACTOR = 0.95 → untouched ноды ≈half-life 14 дней (0.95^14 ≈ 0.49).
# Если archive слишком агрессивный per use observations через 1-2 мес —
# поднять до 0.97 (half-life ≈ 23 дня) или 0.98 (≈34 дня). Calibration =
# data-driven, не tuning сейчас.

DECAY_FACTOR = 0.95                 # ночное ослабление confidence на all LTM
RESTORE_TOUCHED = 1.0 / DECAY_FACTOR  # touched_today nodes — net stable
ARCHIVE_THRESHOLD = 0.05            # confidence ниже → soft-archive

# Considered "touched today" если last_accessed моложе TOUCH_RECENT_S.
# 24ч = типичное окно дня. Используется для restore-decision в homeostasis.
TOUCH_RECENT_S = 86400.0


def _find_similar_ltm(target_emb, k: int = 20,
                       exclude_idx: Optional[int] = None
                       ) -> list[tuple[float, int]]:
    """Top-k LTM-нод (scope='graph') по cosine similarity. desc по sim.

    Returns: [(similarity, node_idx), ...]. Empty если target_emb пуст
    или нет LTM нод с embedding'ами.
    """
    if not target_emb:
        return []
    try:
        target = np.asarray(target_emb, dtype=np.float32)
    except Exception:
        return []
    nodes = _graph.get("nodes") or []
    out: list[tuple[float, int]] = []
    for i, n in enumerate(nodes):
        if i == exclude_idx:
            continue
        if n.get("scope") != "graph":
            continue
        emb = n.get("embedding")
        if not emb:
            continue
        try:
            sim = float(cosine_similarity(
                target, np.asarray(emb, dtype=np.float32)))
        except Exception:
            continue
        out.append((sim, i))
    out.sort(key=lambda x: -x[0])
    return out[:k]


def _edge_exists(a: int, b: int) -> bool:
    """Check manual_link edge между нодами (undirected)."""
    edges = _graph.get("edges") or {}
    pair = (min(a, b), max(a, b))
    for ml in edges.get("manual_links", []) or []:
        if isinstance(ml, (list, tuple)) and len(ml) == 2:
            if (min(ml[0], ml[1]), max(ml[0], ml[1])) == pair:
                return True
    return False


def _add_related_edge(a: int, b: int) -> bool:
    """Add manual_link если ещё не существует. Returns True если добавлено."""
    with graph_lock:
        manual_links = _graph.setdefault("edges", {}).setdefault(
            "manual_links", [])
        pair = [min(a, b), max(a, b)]
        if pair in manual_links:
            return False
        manual_links.append(pair)
        return True


def _record_overnight_insight(text: str, refs: list[int]) -> Optional[int]:
    """Workspace кандидат для morning briefing — mid-distance discovery."""
    return workspace.record_committed(
        actor="baddle",
        action_kind="overnight_insight",
        text=(text or "")[:200],
        urgency=0.6,
        ttl_seconds=86400,        # 24h — морнинг briefing успевает
        extras={"references": list(refs)},
    )


def _record_ltm_recall(query_text: str, answer_idxs: list[int],
                        source_node_idx: int) -> Optional[int]:
    """W14.9 query answer — workspace кандидат для next-morning."""
    nodes = _graph.get("nodes") or []
    answers = []
    for i in answer_idxs[:3]:
        if 0 <= i < len(nodes):
            answers.append({
                "idx": int(i),
                "text": (nodes[i].get("text") or "")[:120],
            })
    text_summary = (
        f"Recall «{(query_text or '')[:60]}»: " +
        "; ".join(a["text"] for a in answers)
    )[:280]
    return workspace.record_committed(
        actor="baddle",
        action_kind="ltm_recall_overnight",
        text=text_summary,
        urgency=0.4,
        ttl_seconds=43200,        # 12h
        extras={
            "query": (query_text or "")[:200],
            "source_node": int(source_node_idx),
            "answers": answers,
        },
    )


class NightCycleMixin:
    """Ночной 24ч cycle. См. module docstring."""

    def _run_night_cycle(self, ctx) -> Optional[Signal]:
        """24ч ночной цикл: W14.8 sequential integration + legacy scout/REM
        + W14.10/11 cross-batch + homeostasis + consolidation/patterns/rotation.

        Side effects: _last_night_summary, scout_bridge action в графе.
        Returns: Signal с urgency=0.6 (fixed daily) или None.
        """
        if not self._throttled_idle("_last_night_cycle", self.NIGHT_CYCLE_INTERVAL):
            return None
        log.info("[cognitive_loop] night cycle starting")
        self.set_thinking("scout", {"phase": "night"})

        summary: dict = {}

        # Phase 1: W14.8 Sequential integration (workspace → LTM, emergent insights)
        summary["integration"] = self._integrate_workspace()

        # Phase 2: Scout pump+save (legacy LTM-graph scout)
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

        # Phase 3: REM emotional (legacy state_graph high-RPE pump)
        summary["rem_emotional"] = self._rem_emotional()

        # Phase 4: REM creative (legacy embedding-close × path-far merge)
        summary["rem_creative"] = self._rem_creative()

        # Phase 5: W14.10 Cross-batch REM scout (today_batch × random old LTM)
        promoted_idxs = (summary.get("integration") or {}).get("promoted_idxs") or []
        summary["cross_batch"] = self._cross_batch_scout(promoted_idxs)

        # Phase 6: W14.11 Synaptic homeostasis (global confidence decay/restore)
        summary["homeostasis"] = self._synaptic_homeostasis()

        # Phase 7: Consolidation (decay → prune → archive)
        try:
            from ..memory.consolidation import consolidate_all
            res = consolidate_all()
            summary["consolidation"] = {
                "decayed": res.get("decay", {}).get("decayed", 0),
                "pruned": res.get("content", {}).get("removed", 0),
                "archived": res.get("state", {}).get("archived", 0),
            }
        except Exception as e:
            summary["consolidation"] = {"error": str(e)}

        # Phase 8: Patterns detector (weekday × activity → исход)
        try:
            from .patterns import detect_all
            detected = detect_all(days_back=21)
            summary["patterns"] = {"detected": len(detected)}
        except Exception as e:
            summary["patterns"] = {"error": str(e)}

        # Phase 9: Rotation goals.jsonl (gzip старых завершённых событий)
        try:
            from ..storage.goals_store import rotate_if_needed
            rotated = rotate_if_needed()
            summary["rotation"] = {"archived_file": rotated}
        except Exception as e:
            summary["rotation"] = {"error": str(e)}

        # Phase 10: Wave engine sleep cycle — REM-style replay top-K memory
        # entries. Hebbian strengthening без external input. Биологически —
        # hippocampal pattern reactivation, cortical replay во сне.
        try:
            from ..wave_engine.bridge import WaveBridge
            wave_summary = WaveBridge.get().consolidate(
                n_replays=5, replay_ticks=20,
            )
            summary["wave_consolidation"] = {
                "replays": wave_summary.get("replays", 0),
                "tick_advance": (
                    wave_summary.get("tick_end", 0)
                    - wave_summary.get("tick_start", 0)
                ),
                "final_R": wave_summary.get("final_coherence"),
                "final_D": wave_summary.get("final_distinctness"),
            }
        except Exception as e:
            summary["wave_consolidation"] = {"error": str(e)}

        s = summary
        cs = s.get("consolidation", {}) or {}
        ig = s.get("integration", {}) or {}
        cb = s.get("cross_batch", {}) or {}
        ho = s.get("homeostasis", {}) or {}
        wc = s.get("wave_consolidation", {}) or {}
        text = (
            f"Ночной цикл: "
            f"Integ {ig.get('promoted', 0)}↑/{ig.get('merged', 0)}~/{ig.get('insights', 0)}💡"
            + (
                f"/{ig.get('underintegrated', 0) + ig.get('time_budget_exceeded', 0) + ig.get('archived_low_quality', 0)}🗄"
                if (ig.get("underintegrated", 0) + ig.get("time_budget_exceeded", 0) + ig.get("archived_low_quality", 0))
                else ""
            )
            + " · "
            f"Scout {'+мост' if s['scout'].get('bridge_saved') else 'пропуск'} · "
            f"REM эмо pump {s['rem_emotional'].get('pumped', 0)} · "
            f"REM merge {s['rem_creative'].get('merged', 0)} · "
            f"X-batch {cb.get('internal_bridges_found', 0)}+{cb.get('remote_bridges_found', 0)} · "
            f"Homeo {ho.get('decayed', 0)}↓/{ho.get('restored', 0)}↑/{ho.get('archived', 0)}🗑 · "
            f"decay {cs.get('decayed', 0)} / "
            f"прунинг {cs.get('pruned', 0)} / "
            f"архив {cs.get('archived', 0)}"
            + (
                f" · 🌊 wave {wc.get('replays', 0)}×replay (+{wc.get('tick_advance', 0)} ticks)"
                if wc.get('replays', 0) else ""
            )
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

    # ── W14.8 Sequential integration: workspace → LTM with emergent insights ──

    def _integrate_workspace(self) -> dict:
        """Pass over workspace nodes (NREM + emergent REM в одном проходе).

        Per node N в порядке quality desc (composite — see `_quality`):
          - quality < WORKSPACE_QUALITY_THRESHOLD → archive (skip integrate)
          - top-similar ≥ MERGE_THRESHOLD → merge: link + evidence bump на existing
          - else: mid-distance neighbors → manual_link edges (insight emergence);
            если ≥ INSIGHT_RESONANCE_TH mid → emit overnight_insight кандидат;
            promote N (scope: workspace → graph)

        Process W14.9 noted queries on each node — повешена nodes_near answer
        в next-morning workspace под `ltm_recall_overnight`.

        Returns summary dict с promoted_idxs (input для W14.10 cross-batch).
        """
        summary = {
            "scanned": 0,
            "merged": 0,
            "promoted": 0,
            "related_edges": 0,
            "insights": 0,
            "archived_low_quality": 0,
            "underintegrated": 0,
            "time_budget_exceeded": 0,
            "queries_processed": 0,
            "promoted_idxs": [],
        }

        pending = workspace.list_pending()
        if not pending:
            return summary

        # Sort by composite quality desc — spec'овский «evidence/references/recency»
        # (W14.8 angle #2 closed). Power formula closed via Slice 5 → blocker
        # rationale dropped, threshold remains 0.2 (см. _quality весов).
        sort_now = time.time()
        pending.sort(key=lambda n: _quality(n, now=sort_now), reverse=True)
        summary["scanned"] = len(pending)

        # Overflow: nodes beyond MAX_INTEGRATION_BATCH (low-priority по quality
        # после sort) не успеют интегрироваться — soft-archive с reason='underintegrated'.
        # `scope='archive'` выводит из workspace.list_pending следующих ночей
        # (immediate effect, без ожидания TTL).
        if len(pending) > MAX_INTEGRATION_BATCH:
            now = time.time()
            with graph_lock:
                for overflow_node in pending[MAX_INTEGRATION_BATCH:]:
                    overflow_node["scope"] = "archive"
                    overflow_node["archived_at"] = now
                    overflow_node["archive_reason"] = "underintegrated"
                    summary["underintegrated"] += 1

        batch = pending[:MAX_INTEGRATION_BATCH]
        queries_processed = 0
        integration_start = time.time()

        for processed_count, node in enumerate(batch):
            # Time budget guard: spec'овский 5-мин cap на ночной pass.
            if time.time() - integration_start > MAX_INTEGRATION_TIME_S:
                # Archive оставшиеся (включая current) с reason='time_budget_exceeded'
                tb_now = time.time()
                with graph_lock:
                    for unprocessed in batch[processed_count:]:
                        if unprocessed.get("scope") == "workspace":
                            unprocessed["scope"] = "archive"
                            unprocessed["archived_at"] = tb_now
                            unprocessed["archive_reason"] = "time_budget_exceeded"
                            summary["time_budget_exceeded"] += 1
                break

            try:
                idx = int(node.get("id"))
            except Exception:
                continue
            quality = _quality(node)

            if quality < WORKSPACE_QUALITY_THRESHOLD:
                # Low-quality archive (soft-delete) — node не претендует на
                # integration, но trace остаётся в графе.
                with graph_lock:
                    node["scope"] = "archive"
                    node["archived_at"] = time.time()
                    node["archive_reason"] = "low_quality"
                summary["archived_low_quality"] += 1
                continue

            emb = node.get("embedding")
            similar = _find_similar_ltm(emb, k=20, exclude_idx=idx) if emb else []

            if similar and similar[0][0] >= MERGE_THRESHOLD:
                # Merge: link + evidence bump на existing. Не promote N —
                # она УСИЛИВАЕТ existing (workspace expire'нет естественно).
                _, top_idx = similar[0]
                try:
                    _add_related_edge(idx, top_idx)
                    with graph_lock:
                        nodes = _graph.get("nodes") or []
                        if 0 <= top_idx < len(nodes):
                            _bump_evidence(nodes[top_idx],
                                            supports=True, strength=1.0)
                    summary["merged"] += 1
                except Exception as e:
                    log.debug(f"[w14.8] merge failed idx={idx}: {e}")
            else:
                # Promote path: mid-distance edges + insight emergence
                mid = [(s, i) for s, i in similar
                       if MERGE_THRESHOLD > s >= RELATED_THRESHOLD]
                for sim, mi in mid:
                    if not _edge_exists(idx, mi):
                        if _add_related_edge(idx, mi):
                            summary["related_edges"] += 1

                if len(mid) >= INSIGHT_RESONANCE_TH:
                    refs = [int(idx)] + [int(mi) for _, mi in mid[:3]]
                    insight_text = (
                        f"Mid-distance паттерн: "
                        f"«{(node.get('text') or '')[:80]}» + "
                        f"{len(mid)} resonant нод"
                    )
                    _record_overnight_insight(insight_text, refs)
                    summary["insights"] += 1

                # Promote (scope: workspace → graph, expires_at=None)
                workspace.commit([idx])
                summary["promoted"] += 1
                summary["promoted_idxs"].append(idx)

            # Process W14.9 noted queries
            notes = node.get("notes") or {}
            queries = notes.get("queries") or []
            for qi, q in enumerate(queries):
                if queries_processed >= MAX_QUERIES_PROCESSED:
                    break
                if q.get("answered"):
                    continue
                query_text = q.get("text") or ""
                if not query_text:
                    continue
                # LTM search via embedding
                q_emb = None
                try:
                    from ..llm.api_backend import api_get_embedding
                    q_emb = api_get_embedding(query_text)
                except Exception as e:
                    log.debug(f"[w14.8] query embedding failed: {e}")

                answer_idxs: list[int] = []
                if q_emb:
                    sim = _find_similar_ltm(q_emb, k=3, exclude_idx=idx)
                    answer_idxs = [i for _, i in sim]

                if answer_idxs:
                    _record_ltm_recall(query_text, answer_idxs,
                                        source_node_idx=idx)
                    workspace.mark_query_answered(idx, qi)
                    queries_processed += 1
                    summary["queries_processed"] += 1

        return summary

    # ── W14.10 Cross-batch REM scout (today_batch × today_batch + × old LTM) ──

    def _cross_batch_scout(self, today_batch_idxs: list[int]) -> dict:
        """REM-style remote associations над свежим батчем W14.8.

        Phase 2a — pump.scout pairs внутри today_batch (сегодняшние promoted
        нод между собой). Insight emerge из combinations не покрытых W14.8
        sequential pass (он смотрит каждую ноду в LTM, но не между сегодняшними).

        Phase 2b — pump.scout (today × random old LTM) для remote associations
        (Walker, Stickgold REM): связи через большие embedding-distances могут
        дать неочевидные мосты.

        Heavy ops capped: max INTERNAL_PAIRS_CAP + today × REMOTE_OLDS_PER_NEW.
        Bridges с quality > threshold → workspace кандидаты (TTL=24h).
        """
        summary = {
            "internal_pairs_tried": 0,
            "internal_bridges_found": 0,
            "remote_pairs_tried": 0,
            "remote_bridges_found": 0,
        }
        if not today_batch_idxs:
            return summary

        from itertools import combinations
        import random as _r
        from .pump import pump

        # TD #17: skip closed nodes — закрытая мысль не повод для night
        # cross-batch scout pump pairs.
        nodes = _graph.get("nodes") or []
        today_batch_idxs = [
            i for i in today_batch_idxs
            if 0 <= i < len(nodes) and not nodes[i].get("closed")
        ]
        if not today_batch_idxs:
            return summary

        # Phase 2a — internal pairs (≥ 2 today_batch nodes)
        pairs = list(combinations(today_batch_idxs, 2))
        _r.shuffle(pairs)
        for i, j in pairs[:INTERNAL_PAIRS_CAP]:
            try:
                result = pump(int(i), int(j), max_iterations=1)
                summary["internal_pairs_tried"] += 1
                bridges = result.get("all_bridges") or []
                if bridges and float(bridges[0].get("quality", 0)) >= INTERNAL_QUALITY_TH:
                    best = bridges[0]
                    workspace.record_committed(
                        actor="baddle",
                        action_kind="cross_batch_insight",
                        text=f"Cross-batch: {(best.get('text') or '')[:120]}",
                        urgency=0.6,
                        ttl_seconds=86400,
                        extras={
                            "references": [int(i), int(j)],
                            "quality": round(float(best.get("quality", 0)), 3),
                        },
                    )
                    summary["internal_bridges_found"] += 1
            except Exception as e:
                log.debug(f"[w14.10] internal pump failed {i}-{j}: {e}")

        # Phase 2b — remote associations (today × random old LTM).
        # TD #17 asymmetric: today_batch уже filtered closed (свежий seed),
        # но old_candidates может включать closed past sessions — это и есть
        # «вспомнить прошлое в связи с новым» (REM remote association).
        today_set = set(int(i) for i in today_batch_idxs)
        old_candidates = [
            i for i, n in enumerate(nodes)
            if i not in today_set
            and n.get("scope") == "graph"
            and n.get("embedding")
        ]
        if old_candidates:
            _r.shuffle(old_candidates)
            old_sample = old_candidates[:REMOTE_OLDS_PER_NEW]
            for new_idx in today_batch_idxs:
                for old_idx in old_sample:
                    try:
                        result = pump(int(new_idx), int(old_idx),
                                       max_iterations=1)
                        summary["remote_pairs_tried"] += 1
                        bridges = result.get("all_bridges") or []
                        if bridges and float(bridges[0].get("quality", 0)) >= REMOTE_QUALITY_TH:
                            best = bridges[0]
                            workspace.record_committed(
                                actor="baddle",
                                action_kind="remote_association",
                                text=f"Remote: {(best.get('text') or '')[:120]}",
                                urgency=0.65,
                                ttl_seconds=86400,
                                extras={
                                    "references": [int(new_idx), int(old_idx)],
                                    "quality": round(float(best.get("quality", 0)), 3),
                                },
                            )
                            summary["remote_bridges_found"] += 1
                    except Exception as e:
                        log.debug(f"[w14.10] remote pump failed: {e}")

        return summary

    # ── W14.11 Synaptic homeostasis (Tononi & Cirelli 2014 — global rebalance) ──

    def _synaptic_homeostasis(self) -> dict:
        """Global confidence rebalance: untouched ноды slowly decay, touched
        восстанавливаются (net stable). При confidence < ARCHIVE_THRESHOLD —
        soft-archive (`scope="archive"`) — нода не удаляется, но скрыта.

        Эффект: bandwidth освобождается для нового, важное удерживается.
        Дополняет per-node hebbian decay из consolidation.py — это batch
        global, один pass за ночь.
        """
        summary = {
            "scanned": 0,
            "decayed": 0,
            "restored": 0,
            "archived": 0,
        }
        now = time.time()
        with graph_lock:
            nodes = _graph.get("nodes") or []
            for n in nodes:
                if n.get("scope") != "graph":
                    continue
                conf = n.get("confidence")
                if not isinstance(conf, (int, float)):
                    continue
                summary["scanned"] += 1

                # Touched today? Last access young enough.
                last_acc = n.get("last_accessed") or n.get("created_at") or 0
                try:
                    if isinstance(last_acc, str):
                        from datetime import datetime
                        last_ts = datetime.fromisoformat(
                            last_acc.replace("Z", "+00:00")
                        ).timestamp()
                    else:
                        last_ts = float(last_acc)
                except Exception:
                    last_ts = 0.0
                touched = (now - last_ts) < TOUCH_RECENT_S

                # Save pre-decay для restoration if needed
                if "confidence_at_promote" not in n:
                    n["confidence_at_promote"] = float(conf)

                new_conf = float(conf) * DECAY_FACTOR
                if touched:
                    new_conf *= RESTORE_TOUCHED  # net stable
                    summary["restored"] += 1
                else:
                    summary["decayed"] += 1

                if new_conf < ARCHIVE_THRESHOLD:
                    n["scope"] = "archive"
                    n["archived_at"] = now
                    summary["archived"] += 1
                else:
                    n["confidence"] = round(new_conf, 4)
        return summary

    # ── REM emotional: прогон эпизодов с высоким |rpe| через Pump ──

    def _rem_emotional(self) -> dict:
        """Находит state_nodes с |recent_rpe| > REM_RPE_THRESHOLD за последние 100
        записей, берёт их content_touched, запускает Pump между парой.

        Эффект: эмоционально-насыщенные эпизоды получают новую переработку —
        рождаются новые связи именно поверх тех нод которые удивили.
        """
        from ..memory.state_graph import get_state_graph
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
        from ..substrate.distinct import distinct
        from collections import defaultdict, deque
        import numpy as np

        nodes = _graph.get("nodes", [])
        if len(nodes) < 6:
            return {"merged": 0, "reason": "graph_too_small"}

        # Adjacency из similarity-edges + directed
        adj = defaultdict(set)
        from ..memory.graph_logic import _compute_edges
        from .nand import NEURAL_THRESHOLD
        try:
            sim_edges = _compute_edges(nodes, threshold=NEURAL_THRESHOLD)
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
