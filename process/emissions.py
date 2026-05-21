"""§ Emission — substrate's outward voice (extracted 2026-05-15).

Per logic audit (2026-05-15) finding D — emissions block moved
от Runtime god-object к own module. Pure functions operating on the
Runtime (passed as `rt`); no state lives here. Module-level constants
replace classvars.

Sources merged + ranked by salience desc:
- antenna — biological_antenna observations
- spontaneous — recent_events of kind 'spontaneous' (z-score outlier)
- scout / pump / collapse / rem / idea — graph nodes by type
- draft — pending workspace drafts

Salience = kind_weight × age_decay; substrate sync_regime sets a floor.
Per roadmap § Emission «salience — curated, not dumped».
"""

from __future__ import annotations

import datetime as _dt
import math
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# Graph node types that count as substrate emissions. Per the «1 точка
# выхода» consolidation (2026-05-15) chat replies are emissions too —
# kind=chat surfaces prominently in the unified voice feed. Reactive vs
# proactive is a `kind` tag, не a separate surface. user_message /
# outcome / signal still excluded — those are inputs / metadata, not
# substrate's voice.
EMISSION_GRAPH_TYPES: dict[str, str] = {
    "scout_seed": "scout",      # был "scout_thought" — отстал от scout.py (Igor: вернуть в ленту)
    "pump_thought": "pump",
    "consolidated": "collapse",
    "raw_idea": "idea",
    "baddle_response": "chat",
    "wave_response": "chat",
}

# Per-kind intrinsic salience — «how valuable is this kind of emission
# at peak freshness». Antenna + spontaneous + chat replies are at the
# top — substrate's voice directly to the user. scout/pump are bulk
# autonomic work. Floor 0.5 для unknown kinds.
EMISSION_KIND_SALIENCE: dict[str, float] = {
    "chat":        1.00,   # substrate's reactive voice к user
    "briefing":    1.00,   # proactive daily ritual — morning posture / evening recap
    "analogy_probe": 0.95, # proactive reach-out via a tuning fork on deficit
    "antenna":     1.00,   # outside-view companion observation
    "life":        0.95,   # baddle's volitional voice — own goals/plans/actions
    "spontaneous": 0.90,   # z-score outlier phase recall
    "collapse":    0.85,   # consolidation synthesis
    "draft":       0.80,   # pending user review
    "idea":        0.65,   # user-seeded pool entry
    "scout":       0.55,   # adjacent thought
    "pump":        0.55,   # iterative elaboration
}

# Age decay — `exp(−age_s / HALF_LIFE)`. 1 hour half-life — emissions
# past their first hour fade to ~37%, past 3h к ~5%.
EMISSION_HALF_LIFE_SECONDS = 3600.0

# Substrate-state floor — minimum salience an emission must clear к
# surface. Per-regime monotonic gate (PROTECT highest = «curate
# aggressively», FLOW lowest = «let more through»). Domain calibration
# per roadmap § Emission («salience — curated, not dumped»). Values are
# domain choice, не paradigm threshold — per-regime tuning surface.
EMISSION_REGIME_FLOOR: dict[str, float] = {
    "FLOW":    0.05,
    "REST":    0.10,
    "CONFESS": 0.15,
    "PROTECT": 0.25,
}


def emission_salience(kind: str, ts: float, now_ts: float) -> float:
    """Salience = kind_weight × age_decay. Pure function — caller
    compares к the substrate-state floor to filter the feed."""
    base = EMISSION_KIND_SALIENCE.get(kind, 0.5)
    age = max(0.0, float(now_ts) - float(ts))
    return base * math.exp(-age / EMISSION_HALF_LIFE_SECONDS)


def _lifecycle_voice_text(evt: dict, terse: bool) -> str:
    """baddle's volitional event in its own voice — the payload `text` is already
    first-person. Resolved goals get a short outcome frame; chip-level voice is
    truncated to a one-liner."""
    text = (evt.get("text") or "").strip()
    if not text:
        return ""
    if evt.get("kind") == "self_goal_resolved":
        text = ("Получилось: " if evt.get("outcome") == "completed"
                else "Не вышло: ") + text
    if terse and len(text) > 60:
        return text[:57].rstrip() + "…"
    return text[:300]


def _iso_to_epoch(iso: str) -> float | None:
    if not iso:
        return None
    try:
        ts = _dt.datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=_dt.timezone.utc)
    return ts.timestamp()


def collect(
    rt: "Runtime",
    since_ts: float | None = None,
    limit: int = 20,
    salience_floor: float | None = None,
) -> list[dict[str, Any]]:
    """Unified view over what substrate emits unprompted.

    Composes existing buffers + graph queries — no new store, no new
    emission channel. `since_ts` filters к items after a wall-clock
    cursor (client passes its «last seen»). `limit` caps returned items.
    The «last-seen cursor» lives client-side (localStorage) — this
    function is stateless.
    """
    out: list[dict[str, Any]] = []

    # 1. Biological antenna — outside view
    try:
        for obs in rt.long_period_observer.observations():
            out.append({
                "kind": "antenna",
                "ts": float(obs.ts),
                "text": str(obs.text),
                "obs_kind": str(obs.kind),
                "ref_id": None,
            })
    except Exception:
        pass

    # 2. Spontaneous recall — z-score outlier surfaced phase memory
    for evt in rt._recent_events:
        if evt.get("kind") != "spontaneous":
            continue
        text = str(evt.get("text") or "")
        if not text:
            continue
        out.append({
            "kind": "spontaneous",
            "ts": float(evt.get("ts") or 0.0),
            "text": text,
            "ref_id": None,
        })

    # 3. Graph nodes — autonomic outputs (scout / pump / collapse /
    # REM / idea). Walk active graph; skip deleted / archived.
    for node in rt.graph.nodes:
        if node.scope != "graph":
            continue
        label = EMISSION_GRAPH_TYPES.get(node.type)
        if label is None:
            continue
        text = str(node.text or "").strip()
        if not text:
            continue
        ts_epoch = _iso_to_epoch(node.created_at) or 0.0
        out.append({
            "kind": label,
            "ts": ts_epoch,
            "text": text[:300],
            "ref_id": int(node.id),
        })

    # 4. Pending workspace drafts — observation-suggestion path
    from memory.workspace import pending_json
    for d in pending_json(rt.graph):
        ts_epoch = _iso_to_epoch(d.get("staged_at") or "") or 0.0
        out.append({
            "kind": "draft",
            "ts": ts_epoch,
            "text": str(d.get("text") or "")[:300],
            "ref_id": d.get("id"),
            "draft_kind": d.get("kind", ""),
        })

    # 5. Lifecycle voice — baddle's volitional life (own goals set/closed, plans
    # proposed, actions taken in the user's world), gated by assertiveness:
    # silent → stays in the Goals change-log only; louder → speaks here. Reuses
    # voice_level (the one knob). The quiet full record lives in lifecycle_log;
    # this is the salient, voiced view (DRY: one event stream, two views).
    try:
        from process.self_goals import (
            _LIFECYCLE_KINDS, VOICE_CHIP, VOICE_SILENT, voice_level,
        )
        lvl = voice_level(getattr(rt.substrate, "assertiveness", 0.5))
        if lvl != VOICE_SILENT:
            terse = lvl == VOICE_CHIP
            for evt in rt._emitted_events:
                if evt.get("kind") not in _LIFECYCLE_KINDS:
                    continue
                vtext = _lifecycle_voice_text(evt, terse)
                if not vtext:
                    continue
                out.append({
                    "kind": "life",
                    "ts": float(evt.get("ts") or 0.0),
                    "text": vtext,
                    "ref_id": evt.get("node_id"),
                })
    except Exception:
        pass

    # 6. Daily briefings — morning posture / evening recap, posted proactively
    # (already gated at emission by window + once/day + voice). Surface here so
    # they flow through the same chat merge.
    for evt in rt._emitted_events:
        if evt.get("kind") != "briefing":
            continue
        text = str(evt.get("text") or "").strip()
        if not text:
            continue
        out.append({
            "kind": "briefing",
            "ts": float(evt.get("ts") or 0.0),
            "text": text[:600],
            "ref_id": None,
            "when": evt.get("when"),
        })

    # 7. Analogy probes — substrate reaches out via a tuning fork on deficit
    # (already gated at emit by cooldown + assertiveness + deficit level).
    for evt in rt._emitted_events:
        if evt.get("kind") != "analogy_probe":
            continue
        text = str(evt.get("text") or "").strip()
        if not text:
            continue
        out.append({
            "kind": "analogy_probe",
            "ts": float(evt.get("ts") or 0.0),
            "text": text[:600],
            "ref_id": evt.get("fork_id"),
            "deficit": evt.get("deficit"),
        })

    # § Salience gating. Each emission scored = kind_weight × age_decay;
    # substrate sync_regime sets a floor (PROTECT curates aggressively,
    # FLOW lets more through). Filter + sort by salience — not pure
    # recency. Recency contributes via the age-decay term.
    # `salience_floor` overrides the substrate-derived floor — useful
    # для tests / debugging / explicit «show everything» (`floor=0`).
    now_ts = time.time()
    if salience_floor is not None:
        floor = max(0.0, float(salience_floor))
    else:
        regime = getattr(rt, "_last_sync_regime", None) or "FLOW"
        floor = EMISSION_REGIME_FLOOR.get(regime, 0.05)
    for e in out:
        e["salience"] = round(
            emission_salience(e["kind"], e["ts"], now_ts), 4,
        )
    # since_ts gate first (client cursor), then salience floor.
    if since_ts is not None:
        out = [e for e in out if e["ts"] > float(since_ts)]
    out = [e for e in out if e["salience"] >= floor]
    out.sort(key=lambda e: e["salience"], reverse=True)
    return out[: max(1, int(limit))]


def stage_observation_draft(rt: "Runtime", obs: Any) -> int | None:
    """Stage a biological-antenna observation as a workspace draft —
    the substrate's outside-view pattern becomes user-approvable rather
    than a silent emission. Deduped against pending drafts so a re-
    detected pattern doesn't pile up. Returns the draft id, or None
    if skipped (empty text / duplicate) or staging failed.
    """
    from memory.workspace import pending
    text = (getattr(obs, "text", "") or "").strip()
    if not text:
        return None
    if any(n.text == text for n in pending(rt.graph)):
        return None
    try:
        return rt.stage_draft(
            text,
            kind="observation_suggestion",
            reason=f"biological_antenna:{getattr(obs, 'kind', 'observation')}",
        )
    except Exception:
        return None
