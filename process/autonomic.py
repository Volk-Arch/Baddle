"""Autonomic drives — the substrate's background cognition, centralised.

`Runtime.tick` used to call a pile of `maybe_*(rt)` hooks inline, each repeating
the same gating (LLM available, System-2 budget, cooldown, presence). This module
owns the SEQUENCE + the common policy in one place: LLM-firing drives pause while
the user is actively here (the DMN runs at rest, so the single LLM worker serves
the chat). Each drive still keeps its own cooldown / drive condition for now —
those migrate into the registry incrementally. Per-drive failures are isolated so
the tick chain never breaks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


@dataclass(frozen=True)
class Drive:
    """One autonomic background loop.

    `fire(rt)` does the work (keeps its own cooldown / drive gate). When
    `pause_when_present` is True the drive touches the LLM, so it's skipped while
    the user is actively interacting (chat owns the single LLM worker).
    """

    name: str
    fire: Callable[["Runtime"], None]
    pause_when_present: bool = True
    needs_llm: bool = True  # gated on _llm_active + System-2 budget centrally


_DRIVES: "list[Drive] | None" = None


def _drives() -> "list[Drive]":
    """The registry (built once). Lazy imports avoid import-time cycles."""
    global _DRIVES
    if _DRIVES is None:
        from process.analogy import maybe_bridge
        from process.curiosity import maybe_scout
        from process.idea_pool import maybe_cultivate_autonomous
        from process.introspection import (
            maybe_reflect_on_4f_patterns,
            maybe_reflect_on_habits,
        )
        from process.wave_search import maybe_wave_search

        _DRIVES = [
            Drive("scout", maybe_scout),
            Drive("idea_pool", maybe_cultivate_autonomous),
            Drive("wave_search", maybe_wave_search),
            Drive("analogy_bridge", maybe_bridge),
            Drive("reflect_4f", maybe_reflect_on_4f_patterns),
            Drive("reflect_habits", maybe_reflect_on_habits),
        ]
    return _DRIVES


def run_autonomic(rt: "Runtime") -> None:
    """Run the background-cognition drives with central gating.

    LLM-firing drives are skipped while the user is present (chat owns the
    worker; the DMN runs at rest). Order preserved from the old inline tick
    block. Failures isolated per drive.
    """
    present = rt._user_present()
    # Single arbitration point for autonomic LLM (the System-2 «scheduler»):
    # an LLM-touching drive runs only when the user is away (chat owns the one
    # worker), the LLM is reachable, and System-2 has budget. Lifted here OUT of
    # every loop's copy-pasted preamble.
    try:
        llm_ok = rt._llm_active() and not rt.cognition_load.should_defer_llm(
            rt.loop.ts, energy=rt.substrate.energy,
        )
    except Exception:
        llm_ok = False
    for d in _drives():
        if d.pause_when_present and present:
            continue
        if d.needs_llm and not llm_ok:
            continue
        try:
            d.fire(rt)
        except Exception:
            pass
