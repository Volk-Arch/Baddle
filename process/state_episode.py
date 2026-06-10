"""State episodes — the autobiographical «what I LIVED THROUGH» layer.

«Что я делал» (the process channel) records ACTS — reading, scouting, dreaming. But a
substrate also goes THROUGH states: «я выгорал на той неделе», «держался в потоке». None
of the stores captured that — the named-state is computed every tick but its sustained
DWELLS were never episodic. This thin watcher records them.

A dwell becomes an EPISODE only once it's been sustained past a threshold (the named-state
is already EMA-smoothed, so this filters a flicker from a real stretch). Recorded ONCE,
while still in it (so an ongoing rough patch surfaces, not only a finished one), onto the
action_log — so it flows through the SAME process-recall channel as «читал «X»». No new
store, no new dynamics: it reads the smoothed proximities the projections already compute.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# The named-states worth REMEMBERING as a lived episode — the emotionally / cognitively
# salient ones. The everyday modes (focus / explore / stable) are how the substrate works,
# not what it «went through», so they don't become episodes.
_NOTABLE = {"flow", "burnout", "overload", "apathy", "insight"}

# Ticks of sustained dominance before a dwell counts as an episode (the proximities are
# already EMA-smoothed upstream, so this only rejects a brief flicker — not a magic floor
# on behaviour). ~1 min of simulation time.
_MIN_DWELL_TICKS = 300

# Human-readable verb per state — «прошёл через» for the hard ones, «держался в» for flow.
_EPISODE_PHRASING = {
    "flow": "держался в потоке",
    "insight": "поймал инсайт",
    "burnout": "прошёл через выгорание",
    "overload": "был в перегрузе",
    "apathy": "провалился в апатию",
}


def maybe_record_state_episode(rt: "Runtime") -> None:
    """Per-tick — track the dominant named-state and record a sustained notable dwell as
    one episode action. Silent on failure (tick chain must not break)."""
    try:
        prox = rt._smoothed_named_state_proximities()
        top = max(prox, key=prox.get) if prox else None
    except Exception:
        return
    cur = getattr(rt, "_state_episode_state", None)
    now_tick = int(getattr(rt.loop, "tick_count", 0))
    if top != cur:
        # Transition — start tracking the new state's dwell afresh.
        rt._state_episode_state = top
        rt._state_episode_start_tick = now_tick
        rt._state_episode_recorded = False
        return
    if (top in _NOTABLE and not getattr(rt, "_state_episode_recorded", False)
            and now_tick - int(getattr(rt, "_state_episode_start_tick", now_tick))
            >= _MIN_DWELL_TICKS):
        phrase = _EPISODE_PHRASING.get(top, f"был в состоянии «{top}»")
        # «…» so it surfaces through _recent_process_lines (subject-naming filter).
        rt._record_action(f"{phrase} «{top}»")
        rt._state_episode_recorded = True
