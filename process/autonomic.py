"""Autonomic drives — substrate's background cognition, urge-dispatched.

Each tick computes every drive's URGE (want-к-fire score ∈ [0, 1]) from the
substrate's chem axes AND its body coherence — coherence routes explore-vs-
elaborate (incoherent → scout / idea_pool; coherent → wave_search / analogy),
so co-motivated drives no longer tie — and fires the HIGHEST-urge drive if it
crosses substrate's action threshold (chem-derived). One drive fires per tick
max. No per-drive interval timers or cooldown clocks — substrate's nervous
system decides when к do what, через its own state.

Behavioural gain: tired substrate sleeps when tired (high REM-urge от
1−energy), не «timer fired at 4am». Curious substrate scouts when curious
(high DA), не «cooldown elapsed». Per-drive substantive gates (user-
presence, LLM-active, cognition_load budget) stay — those are real
constraints, не thrashing prevention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# Action threshold — substrate fires когда the top urge exceeds this. Anchored
# к neutral chem state's typical urge magnitude. Modulated by chem so high-DA
# substrate acts on weaker urges (eager), low-DA holds back (hesitant).
_ACTION_THRESHOLD_BASE: float = 0.3


def _action_threshold(rt: "Runtime") -> float:
    """Chem-modulated minimum urge required к fire. High DA (motivation) →
    lower bar; low DA → higher bar. substrate's «boldness» knob via chem."""
    try:
        da = float(rt.loop.state.chem[0])
    except Exception:
        da = 0.5
    return _ACTION_THRESHOLD_BASE * max(0.0, 1.5 - da)


@dataclass(frozen=True)
class Drive:
    """One autonomic background loop.

    - `urge(rt)`: chem-derived want-к-fire score ∈ [0, 1]. Highest-urge drive
      that passes substantive gates fires this tick (один за tick).
    - `fire(rt)`: does the work. Substantive gates (cognition_load, recent
      progress) may still abort внутри fire — that's real constraints, не
      thrashing.
    - `pause_when_present`: True for LLM-touching drives (chat owns LLM
      когда user present).
    - `needs_llm`: gated centrally on `_llm_active` + cognition_load.
    """

    name: str
    urge: Callable[["Runtime"], float]
    fire: Callable[["Runtime"], None]
    pause_when_present: bool = True
    needs_llm: bool = True


_DRIVES: "list[Drive] | None" = None


def _coherence(rt: "Runtime") -> float:
    """Substrate's current body coherence (Kuramoto order param ∈ [0, 1]) — the
    routing signal between explore (incoherent: searching, no pattern holds →
    probe outward) and elaborate (coherent: a resonance has settled → build on
    it). Names the distinction the four urges below used к share blindly. 0.5
    before any observation."""
    try:
        h = rt.substrate.wave_observer._coh_history
        return float(h[-1]) if h else 0.5
    except Exception:
        return 0.5


def _satiation(rt: "Runtime") -> float:
    """Novelty satiation ∈ [0,1] — recent-information high-water mark (decays over
    hours, core/soul.py). It GATES the explore↔elaborate balance below: satiated →
    trust the coherence route; STARVED (decayed low) → exploration overrides it, so
    a bored-but-settled substrate still goes seeking (the dark-room antidote — the
    information deficit IS the drive, Aston-Jones explore mode in the urge balance).
    1.0 (neutral, coherence-routed) if absent."""
    try:
        return max(0.0, min(1.0, float(rt.substrate.novelty_satiation)))
    except Exception:
        return 1.0


def _urge_scout(rt: "Runtime") -> float:
    """Explore — DA × INcoherence, but information-STARVATION overrides toward
    exploration: the coherence route only holds while satiated, so a bored-but-
    settled substrate (the dark room) still probes outward for new material."""
    try:
        return float(rt.loop.state.chem[0]) * (
            1.0 - _coherence(rt) * _satiation(rt))
    except Exception:
        return 0.5


def _urge_idea_pool(rt: "Runtime") -> float:
    """Cultivate (divergent) — DA · ACh × INcoherence; starvation overrides toward
    exploration (see _urge_scout). DA·ACh = motivation × plasticity-gate."""
    try:
        chem = rt.loop.state.chem
        return float(chem[0]) * float(chem[3]) * (
            1.0 - _coherence(rt) * _satiation(rt))
    except Exception:
        return 0.25


def _urge_wave_search(rt: "Runtime") -> float:
    """Elaborate — DA × coherence × satiation. Settled resonant substrate digs what
    the current state reminds it of — but information-starvation suppresses dwelling
    (don't ruminate when the well's run dry — go explore instead)."""
    try:
        return float(rt.loop.state.chem[0]) * _coherence(rt) * _satiation(rt)
    except Exception:
        return 0.5


def _urge_analogy_bridge(rt: "Runtime") -> float:
    """Bridge (convergent) — DA · ACh × coherence × satiation. Learning-ready +
    settled → connect what coheres; starvation suppresses it (explore instead)."""
    try:
        chem = rt.loop.state.chem
        return float(chem[0]) * float(chem[3]) * _coherence(rt) * _satiation(rt)
    except Exception:
        return 0.25


def _urge_reflect(rt: "Runtime") -> float:
    """Introspection — fires когда there's a signal worth noticing. Proxy:
    arousal (NE / chem[2]) shifted from baseline — substrate's noticed something
    salient. Plus mild ACh weight (reflection IS a learning act)."""
    try:
        chem = rt.loop.state.chem
        ne_arousal = abs(float(chem[2]) - 0.5) * 2.0  # 0 at rest, 1 at extremes
        return ne_arousal * float(chem[3])
    except Exception:
        return 0.25


def _urge_mood_recovery(rt: "Runtime") -> float:
    """Low-5HT distress — substrate's anti-depression behaviour. Urge ramps
    linearly от 0 at 5HT=0.4 (doubt/certain band split, V2 paradigm) к 1 at
    5HT=0.0. Above the doubt band → no urge."""
    try:
        return max(0.0, (0.4 - float(rt.loop.state.chem[1])) / 0.4)
    except Exception:
        return 0.0


def _urge_time_recall(rt: "Runtime") -> float:
    """Rhythmic «déjà vu» — substrate vacillates back to similar past times-
    of-day when settled and learning-open. Urge ∝ ACh × (1 − NE) — calm
    learning-readiness state."""
    try:
        chem = rt.loop.state.chem
        ach = float(chem[3])
        ne_calm = max(0.0, 1.0 - float(chem[2]))
        return ach * ne_calm
    except Exception:
        return 0.25


def _drives() -> "list[Drive]":
    """The registry (built once). Lazy imports avoid import-time cycles."""
    global _DRIVES
    if _DRIVES is None:
        from process.analogy import maybe_bridge
        from process.scout import maybe_scout
        from process.idea_pool import maybe_cultivate_autonomous
        from process.introspection import (
            maybe_reflect_on_4f_patterns,
            maybe_reflect_on_habits,
        )
        from process.mood_recovery import maybe_fire_mood_recovery
        from process.spontaneous import maybe_fire_time_recall
        from process.wave_search import maybe_wave_search

        _DRIVES = [
            Drive("scout", _urge_scout, maybe_scout),
            Drive("idea_pool", _urge_idea_pool, maybe_cultivate_autonomous),
            Drive("wave_search", _urge_wave_search, maybe_wave_search),
            Drive("analogy_bridge", _urge_analogy_bridge, maybe_bridge),
            Drive("reflect_4f", _urge_reflect, maybe_reflect_on_4f_patterns),
            Drive("reflect_habits", _urge_reflect, maybe_reflect_on_habits),
            Drive(
                "mood_recovery", _urge_mood_recovery, maybe_fire_mood_recovery,
                pause_when_present=False, needs_llm=False,
            ),
            Drive(
                "time_recall", _urge_time_recall, maybe_fire_time_recall,
                needs_llm=False,
            ),
        ]
    return _DRIVES


def run_autonomic(rt: "Runtime") -> None:
    """Dispatch background cognition by chem-derived urge.

    Compute every drive's urge; pick highest among eligible (passes user-
    presence + LLM-active gates); fire it if urge exceeds substrate's action
    threshold. One drive per tick at most. Substrate's chem state IS the
    schedule — when DA high, urges high → some drive fires; when DA low, no
    drive crosses threshold → quiet substrate.

    Failures isolated per drive.
    """
    present = rt._user_present()
    try:
        llm_ok = rt._llm_active() and not rt._llm_busy()
    except Exception:
        llm_ok = False

    eligible: list[tuple[float, Drive]] = []
    for d in _drives():
        if d.pause_when_present and present:
            continue
        if d.needs_llm and not llm_ok:
            continue
        try:
            score = float(d.urge(rt))
        except Exception:
            continue
        eligible.append((score, d))

    if not eligible:
        return

    eligible.sort(key=lambda kv: -kv[0])
    top_urge, top_drive = eligible[0]
    if top_urge < _action_threshold(rt):
        return    # nothing pulls strongly enough — substrate quiet this tick

    try:
        top_drive.fire(rt)
        # Name the winner as the current object of attention (readout — см.
        # Runtime.current_focus). The drive that fired IS what's on the stage.
        import time as _t
        rt._focus_drive = top_drive.name
        rt._focus_drive_ts = _t.time()
    except Exception:
        pass
