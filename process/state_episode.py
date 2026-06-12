"""State episodes — the autobiographical «what I LIVED THROUGH» layer.

«Что я делал» (the process channel) records ACTS — reading, scouting, dreaming. But a
substrate also goes THROUGH states: «я выгорал на той неделе», «держался в потоке». None
of the stores captured that — the named-state is computed every tick but its sustained
DWELLS were never episodic. This thin watcher records them.

A dwell becomes an EPISODE only once it's been sustained well past the label's own
settling time (see `_MIN_DWELL_TICKS` — derived from the smoothing layer's constants,
no independent timer). Recorded ONCE, while still in it (so an ongoing rough patch
surfaces, not only a finished one), onto the action_log — so it flows through the SAME
process-recall channel as «читал «X»». No new store, no new dynamics: it reads the
smoothed proximities the projections already compute.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from process.projection_smoothing import NAMED_STATE_HYSTERESIS_TICKS

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# The named-states worth REMEMBERING as a lived episode, with their first-person
# phrasing — ONE structure (membership = phrasing keys; a separate set drifted out of
# sync by construction). The everyday modes (focus / explore / stable) are how the
# substrate works, not what it «went through», so they have no phrasing → no episode.
_EPISODE_PHRASING = {
    "flow": "держался в потоке",
    "insight": "поймал инсайт",
    "burnout": "прошёл через выгорание",
    "overload": "был в перегрузе",
    "apathy": "провалился в апатию",
}

# Dwell before a stretch counts as an episode — expressed against the ONLY timescale
# this watcher legitimately knows: the label-settle time the smoothing layer owns
# (NAMED_STATE_HYSTERESIS_TICKS — its anti-flicker scale). An episode is a dwell an
# order of magnitude past label-settle (×12 ≈ one sim-minute @ 5 Hz). If smoothing
# rescales, episodes rescale with it — no independent raw tick count.
_DWELL_SETTLE_RATIO = 12
_MIN_DWELL_TICKS = _DWELL_SETTLE_RATIO * NAMED_STATE_HYSTERESIS_TICKS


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
    if (top in _EPISODE_PHRASING and not getattr(rt, "_state_episode_recorded", False)
            and now_tick - int(getattr(rt, "_state_episode_start_tick", now_tick))
            >= _MIN_DWELL_TICKS):
        # subject = the state itself — the explicit subject-naming primitive
        # (process-recall keys on it; the text stays clean of bookkeeping glyphs).
        rt._record_action(_EPISODE_PHRASING[top], subject=top)
        rt._state_episode_recorded = True
