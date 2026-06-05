"""Read-only views / reports over substrate state - extracted from Runtime.

Passive resonance readout, the Metrics-tab aggregate, free-energy + PE trend,
and the event-log / tick-history timelines. All observe substrate state, never
drive it. Composed back via `class Runtime(ReportsMixin, ...)`. Leaf module
(self.* + from-source imports + a local _ema), so no api.runtime import.
"""
from __future__ import annotations

from typing import Any

from core.diffusion_dynamics import total_inhibition
from core.projections import balance


def _ema(seq, alpha: float) -> float:
    """Exponential moving average. Empty sequence -> 0.0.

    Fast EMA (alpha large) reacts fast; slow EMA (alpha small) heavy inertia.
    Used by sync_error for PE trend detection.
    """
    e = 0.0
    for x in seq:
        e = alpha * float(x) + (1 - alpha) * e
    return e


class ReportsMixin:
    def wave_thinking(
        self, top_k: int = 5, min_age_seconds: float = 1.0,
    ) -> dict[str, Any]:
        """V1-style continuous resonance — what the wave engine currently
        «hears» in PhaseMemory (raw resonance, no event-emission gate).

        These matches don't fire recall WaveEvents but indicate what
        patterns are passively resonating с the current phase configuration.
        Plus recent observer events + substrate interventions.

        min_age_seconds filter excludes self-matches от current tick so Top
        resonance reflects genuine past memories, не just «I'm resonating with
        myself one tick ago».
        """
        import numpy as _np

        body = self.loop.state.body
        tw_phases = self.substrate.timewaves.phases()
        combined = _np.concatenate([body, tw_phases])

        memory = self.substrate.phase_memory
        memory_size = len(memory)
        now = self.loop.ts
        matches: list[dict] = []
        if memory_size > 0:
            try:
                results = memory.retrieve(
                    combined, top_k=top_k, min_similarity=0.0,
                    min_age_seconds=min_age_seconds, now=now,
                )
                for _idx, sim, snap in results:
                    matches.append({
                        "similarity": float(sim),
                        "age_seconds": float(max(0.0, now - snap.ts)),
                        "stored_ts": float(snap.ts),
                        "context": dict(snap.context or {}),
                    })
            except Exception:
                pass

        # Separate text-bound matches — V1-style «к чему substrate сейчас
        # тянется». Sparse text-bound entries lost in dense auto-snapshot
        # noise — scan все text-bound entries explicitly, V1 circular_similarity,
        # return top-K. Same min_age filter to exclude self-matches.
        text_matches: list[dict] = []
        if memory_size > 0:
            try:
                from core.phase_memory import circular_similarity
                text_scored: list[tuple[float, object]] = []
                for snap in self.substrate.phase_memory._snapshots:
                    if not snap.context or not snap.context.get("text"):
                        continue
                    if now - snap.ts < min_age_seconds:
                        continue
                    s = _np.asarray(snap.phases, dtype=float)
                    if s.shape != combined.shape:
                        continue
                    sim = circular_similarity(combined, s)
                    text_scored.append((sim, snap))
                text_scored.sort(key=lambda x: x[0], reverse=True)
                for sim, snap in text_scored[:top_k]:
                    ctx = snap.context
                    text_matches.append({
                        "similarity": float(sim),
                        "age_seconds": float(max(0.0, now - snap.ts)),
                        "text": str(ctx.get("text", ""))[:200],
                        "source": str(ctx.get("source", "")),
                        "fragment_idx": ctx.get("fragment_idx"),
                    })
            except Exception:
                pass

        return {
            "memory_size": memory_size,
            "matches": matches,
            "text_matches": text_matches,
            "current_coherence": float(
                self.loop.state.body.shape[0] > 0 and float(
                    _np.abs(_np.exp(1j * combined).mean()) if len(combined)
                    else 0.0
                ) or 0.0
            ),
            "recent_events": list(self._recent_events[-10:]),
            "recent_interventions": list(self._recent_interventions[-5:]),
            "tick": self.loop.tick_count,
        }

    def metrics(self) -> dict[str, Any]:
        """Aggregate snapshot for Metrics tab — synthesizes sync_error,
        posterior detail, goal/task counts, intervention counts.
        """
        from process.goals import goal_stats

        # Posteriors detail с CI
        posteriors_detail = {}
        for name, p in self.substrate.posteriors.items():
            sigma = p.variance ** 0.5
            posteriors_detail[name] = {
                "mean": float(p.mean),
                "variance": float(p.variance),
                "sigma": float(sigma),
                "ci_lower": max(0.0, float(p.mean - 1.96 * sigma)),
                "ci_upper": min(1.0, float(p.mean + 1.96 * sigma)),
                "evidence_count": int(p.evidence_count),
                "prior_mean": float(p._prior_mean),
                "is_confident": p.is_confident(),
            }

        # Intervention counts by kind
        intv_counts: dict[str, int] = {}
        for itv in self._recent_interventions:
            k = itv.get("kind", "unknown")
            intv_counts[k] = intv_counts.get(k, 0) + 1

        # V1 dashboard «last consolidation» — collapse run timestamp + summary
        last_collapse = None
        if self._last_collapse_ts is not None:
            last_collapse = {
                "ts": float(self._last_collapse_ts),
                "age_seconds": float(max(0.0, self.loop.ts - self._last_collapse_ts)),
                "summary": dict(self._last_collapse_summary),
            }

        return {
            "sync_error": self.sync_error(),
            "posteriors": posteriors_detail,
            "goals": goal_stats(self.graph),
            "interventions_by_kind": intv_counts,
            "graph_size": sum(
                1 for n in self.graph.nodes if n.scope == "graph"
            ),
            "tick_count": self.loop.tick_count,
            "last_collapse": last_collapse,
            "phase_memory_size": len(self.substrate.phase_memory),
        }

    def sync_error(self) -> dict[str, Any]:
        """Free energy F at equilibrium + recent PE trajectory + EMA pair.

        F = U(state | couplings, bias, anchor) — energy of current state в
        landscape. Lower = closer к attractor (better fit). Friston FEP frame:
        F ≈ negative log-evidence under Gaussian approximation.

        Recent PE history = the substrate's own one-tick self-prediction RPE
        (main_loop._self_rpe_history: |actual chem − mean-reversion expectation|).
        Fast/slow EMA pair tracks system learning trend:
        - `pe_ema_fast` α=0.1 — recent (last ~10 ticks dominate)
        - `pe_ema_slow` α=0.01 — background (last ~100 ticks dominate)
        - `pe_ema_delta = fast - slow` — negative → improving (recently lower
          PE than baseline); positive → degrading.
        """
        F = total_inhibition(self.loop.state, self.substrate.posteriors)
        pe = list(self.loop._self_rpe_history)
        pe_recent = pe[-30:] if pe else []
        fast = _ema(pe, alpha=0.1)
        slow = _ema(pe, alpha=0.01)
        return {
            "F": float(F),
            "balance": float(balance(self.loop.state)),
            "pe_recent": [float(p) for p in pe_recent],
            "pe_mean": float(sum(pe_recent) / len(pe_recent)) if pe_recent else 0.0,
            "pe_count": len(pe),
            "pe_ema_fast": float(fast),
            "pe_ema_slow": float(slow),
            "pe_ema_delta": float(fast - slow),
            "tick": self.loop.tick_count,
        }


    def trajectory(self, limit: int = 100) -> list[dict]:
        """Return recent N tick history entries."""
        return list(self._tick_history)[-limit:]

    # ── Event-log views ──────────────────────────────────────────────────
    # `_emitted_events` is the single event store; these are READ-only views over
    # it (filter by kind + remap к the shape their consumers expect). No separate
    # buffers, no double-writes — one store, derived readers.
    @property
    def _recent_interventions(self) -> list:
        out: list[dict] = []
        for e in self._emitted_events:
            k = e.get("kind")
            if k == "intervention":
                out.append({
                    "ts": e.get("loop_ts", e.get("ts")),
                    "kind": e.get("intervention_kind", "intervention"),
                    "urgency": e.get("urgency"),
                    "source": e.get("source", ""),
                    "reason": e.get("reason"),
                })
            elif k == "converge":
                out.append({
                    "ts": e.get("loop_ts", e.get("ts")),
                    "kind": "converge",
                    "urgency": e.get("urgency", 0.0),
                    "source": e.get("source", "substrate"),
                    "reason": e.get("reason"),
                })
        return out

    @property
    def _recent_events(self) -> list:
        return [
            {
                "ts": e.get("loop_ts", e.get("ts")),
                "kind": e.get("event_kind", ""),
                "coherence": e.get("coherence"),
                "text": e.get("text", ""),
                "source": e.get("source", ""),
                "similarity": e.get("similarity"),
            }
            for e in self._emitted_events if e.get("kind") == "wave_event"
        ]

    def timeline(self, limit: int = 50) -> list[dict]:
        """Combined chronological timeline: graph nodes + signals + events."""
        items: list[dict] = []
        for n in self.graph.nodes:
            if n.scope == "deleted":
                continue
            items.append({
                "ts": n.created_at, "kind": "node:" + n.type,
                "id": n.id, "text": n.text[:120], "topic": n.topic,
            })
        for evt in self._recent_events:
            items.append({
                "ts": evt["ts"], "kind": "event:" + evt["kind"],
                "coherence": evt["coherence"],
            })
        for itv in self._recent_interventions:
            items.append({
                "ts": itv["ts"], "kind": "intervention:" + itv["kind"],
                "urgency": itv.get("urgency"),
            })
        # Sort by ts (string ISO sort works для node.created_at; float для signals)
        items.sort(key=lambda x: str(x.get("ts", "")), reverse=True)
        return items[:limit]

    def _outcome_summary(self) -> dict:
        """Layer 4 self-eval snapshot — completion rate + counts for state_snapshot.

        Subset of goal_stats() — minimal payload для frequent state polls.
        Detailed breakdown остаётся via /api/metrics.goals.
        """
        from process.goals import goal_stats
        s = goal_stats(self.graph)
        return {
            "success_rate": s.get("completion_rate", 0.0),
            "completed": s.get("by_status", {}).get("done", 0),
            "missed": s.get("by_status", {}).get("missed", 0),
            "active": s.get("by_status", {}).get("active", 0),
        }

    def state_snapshot(self) -> dict[str, Any]:
        """JSON-safe state for UI display — delegates к
        `process.state_snapshot.snapshot` which walks the DOMAINS registry.
        Extracted 2026-05-15 per logic audit finding C.

        Shape preserved (flat dict) for back-compat. Future move: nested
        `{domain: {...}}` shape = metrics tree falls out (см. §
        Unifying principle).
        """
        from process.state_snapshot import snapshot
        return snapshot(self)


