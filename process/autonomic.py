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
from utils.swallow import swallowed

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


# Substrate-relative action gate — a drive fires only when the top urge STANDS OUT above the
# substrate's OWN recent top-urge baseline (mean + kσ), not above a magic floor. A steady idle
# background of urges no longer fires every tick; only a salient SPIKE does → autonomic action gets
# a natural RHYTHM (LLM as a pointed teacher, not a tonic co-processor). This works now that urge
# rides the oscillating cortical coherence — it did NOT when urge drifted monotonically with DA (the
# running mean lagged the trend, probe urge_threshold). Per memory `substrate_relative_threshold`.
_URGE_WINDOW: int = 20
_URGE_STANDOUT_K: float = 1.0
# «Движение бодрит» (Habr 1046820) — acting ABOVE one's own activity level lifts mood. The action gate's
# standout (how far the urge sits above its own mean+kσ bar) IS the boost size: a bigger activity-spike →
# more positive valence evidence, capped so a big spike lifts rather than jolts. Closes the loop
# activity→mood→DA(felt_baseline_offset)→urges. The surplus is in URGE units above the bar (not σ-units —
# a flat idle baseline has σ→0, and «steps above the norm» is the honest measure, not «σ above the norm»).
_ACTIVITY_BOOST_SCALE: float = 0.5   # positive valence evidence per unit of urge-spike above the bar
_ACTIVITY_BOOST_CAP: float = 0.4     # cap the spike — a soft lift (≤0.2), the familiar-voice class


def _urge_standout(rt: "Runtime", top_urge: float) -> float:
    """How far `top_urge` EXCEEDS the substrate's own recent top-urge bar (mean+kσ), in urge units —
    0.0 if it doesn't stand out. Drives BOTH the action gate (fire iff > 0) and the «движение бодрит»
    boost (the spike size IS the mood-lift size). Records every tick's top urge (fired or not) so the
    baseline IS the background. Warms up on the chem-derived _action_threshold until a window exists."""
    hist = getattr(rt, "_autonomic_urge_hist", None)
    if hist is None:
        hist = rt._autonomic_urge_hist = []
    if len(hist) >= _URGE_WINDOW:
        import numpy as _np
        arr = _np.asarray(hist[-_URGE_WINDOW:], dtype=float)
        bar = float(arr.mean()) + _URGE_STANDOUT_K * float(arr.std())
    else:
        bar = _action_threshold(rt)                  # warmup — chem floor until a baseline forms
    surplus = max(0.0, top_urge - bar)
    hist.append(float(top_urge))
    if len(hist) > 2 * _URGE_WINDOW:
        hist.pop(0)
    return surplus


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
    """CORTICAL coherence (Kuramoto R of the 64-unit semantic field ∈ [0,1]) — «has a THOUGHT
    settled». The routing signal between explore (scattered field: no thought holds → probe outward)
    and elaborate (settled field: a thought has formed → build on it). Cognitive routing is about
    THOUGHTS, so it reads the cortical wave — NOT the body Kuramoto, which is a noisy physiological
    rhythm (std ~2× the cortical field; probe two_focuses) = q_factor/arousal, the wrong wave for
    this. The body ring stays the focus/attention rhythm elsewhere. 0.5 before any field state."""
    try:
        return float(rt.substrate.cortical_resonator.coherence())
    except Exception:
        return 0.5


def _satiation(rt: "Runtime") -> float:
    """Novelty satiation ∈ [0,1] — recent-information high-water mark (decays over hours,
    core/soul.py). A HUNGER modulator on routing: starved (low) lifts exploring (the dark-room
    antidote — the information deficit IS a drive, Friston / Aston-Jones), sated (high) lets the
    substrate dwell. It no longer OVERRIDES coherence — the old `(1−coh·sat)` ignored coherence
    entirely at sat=0, which made idle explore storm regardless of whether a thought had settled;
    it now rides ALONGSIDE coherence (see _explore_pull / _elaborate_pull). 1.0 (sated) if absent."""
    try:
        return max(0.0, min(1.0, float(rt.substrate.novelty_satiation)))
    except Exception:
        return 1.0


# Dark-room antidote weight — how much information HUNGER lifts exploring even when a thought has
# settled (Friston: the organism won't sit in a dark room minimising error by inaction). Small — a
# background pull, not the dominant term; the storm was hunger OVERRIDING coherence, not riding it.
_STARVE_GAIN: float = 0.3


def _explore_pull(rt: "Runtime") -> float:
    """Drive to SEEK ∈ ~[0, 1.3] — a SCATTERED thought (1−coherence: nothing holds → probe outward)
    PLUS information hunger (starved → seek even when settled, the dark-room antidote). Coherence
    ALWAYS counts now (the old `(1−coh·sat)` ignored it at sat=0 → idle storm); hunger only ADDS."""
    return (1.0 - _coherence(rt)) + _STARVE_GAIN * (1.0 - _satiation(rt))


def _elaborate_pull(rt: "Runtime") -> float:
    """Drive to DWELL ∈ [0, 1] — a SETTLED thought (coherence) the substrate is sated enough to build
    on (satiation). Starvation suppresses dwelling (don't ruminate when the well's run dry)."""
    return _coherence(rt) * _satiation(rt)


# ── The cognitive plane — 4 drives = the 4 CORNERS of (settledness × plasticity), DA-gained ──
# Igor 2026-06-26 (spiral-2D реврейм): the star-vector move at the BEHAVIOUR level. scout/idea_pool/
# wave_search/analogy_bridge factor EXACTLY (cognitive_2d_dig — 100% argmax, val-diff 2e-16) into ONE
# generator: urge = DA × pull[settledness] × gate[plasticity]. The chem-state sits somewhere on this plane
# and the activation rolls to the QUADRANT it's in — a NEW cognitive drive is a new CORNER, not a new
# formula. (The 3 AFFECT drives — mood/reflect/time — ride OTHER chem axes; a separate region, kept apart.)
#   · settledness (pull): `_explore_pull` (scattered field → seek out) ↔ `_elaborate_pull` (settled → dwell);
#   · plasticity (gate):  motivation alone (DA) ↔ motivation × learning-readiness (DA·ACh) = divergent/convergent.
def _cognitive_urge(rt: "Runtime", pull, plastic: bool) -> float:
    try:
        gain = float(rt.loop.state.chem[0])              # DA — motivation (the plane's overall gain)
        if plastic:
            gain *= float(rt.loop.state.chem[3])         # × ACh — learning-readiness
        return gain * pull(rt)
    except Exception:
        return 0.25 if plastic else 0.5                  # neutral fallback (preserves the per-corner default)


def _urge_scout(rt: "Runtime") -> float:
    """explore · motivation corner. ⊙ NOT dispatched (removed as a tonic drive 2026-06-17 — the starvation
    override stormed every idle tick); kept as the canonical «inclination to explore» metric the §7 dark-room
    claim asserts against (epistemic_probe / vitals). Inclination is real (urge-LEVEL); per-tick action was the storm."""
    return _cognitive_urge(rt, _explore_pull, plastic=False)


def _urge_idea_pool(rt: "Runtime") -> float:
    """explore · learning corner — cultivate divergent ideas (scattered thought, learning-ready)."""
    return _cognitive_urge(rt, _explore_pull, plastic=True)


def _urge_wave_search(rt: "Runtime") -> float:
    """elaborate · motivation corner — dig a settled thought the substrate is sated enough to dwell on."""
    return _cognitive_urge(rt, _elaborate_pull, plastic=False)


def _urge_analogy_bridge(rt: "Runtime") -> float:
    """elaborate · learning corner — bridge a settled thought to known structure (convergent)."""
    return _cognitive_urge(rt, _elaborate_pull, plastic=True)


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
    5HT=0.0. Above the doubt band → no urge.

    ALLOSTATIC, not merely homeostatic: the urge no longer waits for the fall. `process/fragility`
    already measures critical slowing down PER AXIS, and a 5HT (`hyst`) axis whose autocorrelation
    and variance are both climbing is a well going flat — the dip is coming. Self-soothing then
    starts BEFORE it lands, exactly as `converge_K` fires on «approaching» instead of «stuck»
    (feedback_self_recovery_anticipatory), but on the chemistry. The predictor was already written;
    it just wasn't wired to the behaviour it predicts. Strength is the signal's own (substrate-
    relative), so a faint drift barely pulls and a clear slide pulls hard."""
    try:
        urge = max(0.0, (0.4 - float(rt.loop.state.chem[1])) / 0.4)     # already fallen — react
        frag = getattr(rt, "_fragility_latest", None) or {}
        ax = (frag.get("per_axis") or {}).get("hyst") or {}
        if ax.get("rising"):                                            # about to fall — anticipate
            urge = max(urge, float(ax.get("strength", 0.0)))
        return min(1.0, urge)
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
        from process.idea_pool import maybe_cultivate_autonomous
        from process.introspection import (
            maybe_reflect_on_4f_patterns,
            maybe_reflect_on_habits,
        )
        from process.mood_recovery import maybe_fire_mood_recovery
        from process.spontaneous import maybe_fire_time_recall
        from process.wave_search import maybe_wave_search

        _DRIVES = [
            # scout REMOVED as a tonic urge-drive (Igor 2026-06-17): a per-tick external-oracle LLM
            # probe is not biologically honest, and its starvation-override `(1−coh·sat)` made it
            # storm every idle tick when there was nothing to find — «тёмная комната» (probe
            # scripts/wave_without_scout_probe). The wave thinks on its own (Generator + phase);
            # scout now fires POINTED at a surfaced open_question (process/open_question._scout_on_gap),
            # so its rate = the rate of matured questions, not DA.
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
    # Rest-time consolidation of the DEFERRED phonetic pathway — the substrate fills in «how its answers
    # sounded» (cochlear) while idle, not while replying (chat._consolidate_pending_cochlear; the synth is
    # ~2s/sentence, kept off the reply path). At rest only — like perceptual consolidation; few per tick,
    # amortised, never a spike. present (chat / ingest tick) skips it → the hot path stays fast.
    # REST ≠ «нет чата»: an active sensorimotor stream (driving, live camera) is not quiet either — the
    # 2s-synth per tick crushed the drive loop ~10× while the substrate was mid-corner (incident episodes
    # made sentences pending, 2026-07-02). Consolidate only when BOTH the user and the senses are quiet.
    import time as _time
    streaming = (_time.time() - float(getattr(rt, "_last_stream_wall", 0.0))) < 2.0
    if not present and not streaming:
        try:
            from process.chat import _consolidate_pending_cochlear
            _consolidate_pending_cochlear(rt, limit=3)
        except Exception:
            swallowed()
    try:
        llm_ok = rt._llm_active() and not rt._llm_busy()
    except Exception:
        llm_ok = False

    eligible: list[tuple[float, Drive]] = []
    for d in _drives():
        if d.pause_when_present and present:
            continue
        # HEAVY DEEP-THINK YIELDS TO THE SENSES. A scout/pump converge cycle is a MULTI-SECOND
        # synchronous LLM chain; fired mid-corner it stalls the drive loop exactly as the cochlear
        # synth did — the very lesson learned one function up (streaming ≠ rest). The senses own the
        # loop while a stream is live; deep-think resumes the moment they quiet (2 s window). This is
        # NOT emergent-ifying S2's depth (roadmap keeps its tooling rich): its machinery is
        # untouched, only WHEN it fires — you don't work a puzzle mid-corner. The settled thought and
        # inner voice are NOT autonomic drives — they dispatch OFF the tick (`_voice_async`), so the
        # substrate still speaks its mind while driving; only the heavy converge cycles wait.
        if d.needs_llm and (not llm_ok or streaming):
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
    surplus = _urge_standout(rt, top_urge)
    if surplus <= 0.0:
        return    # top urge doesn't stand out above its own recent baseline — substrate quiet

    try:
        top_drive.fire(rt)
        # «Движение бодрит» (Habr 1046820): acting ABOVE one's own activity level lifts mood — positive
        # valence evidence graded by the spike size (σ, capped). Closes the loop activity → mood → DA
        # (felt_baseline_offset lifts gain) → urges → activity; self-limits as the urge mean rises (the bar
        # climbs → spikes rarer) and energy depletes. Run backwards (too spent to act → mood sags) it is
        # the down-spiral — behavioural activation, both directions, no schedule.
        boost = min(surplus, _ACTIVITY_BOOST_CAP) * _ACTIVITY_BOOST_SCALE
        rt.loop._pending_felt_valence = float(getattr(rt.loop, "_pending_felt_valence", 0.0) or 0.0) + boost
        # Name the winner as the current object of attention (readout — см.
        # Runtime.current_focus). The drive that fired IS what's on the stage.
        import time as _t
        rt._focus_drive = top_drive.name
        rt._focus_drive_ts = _t.time()
    except Exception:
        swallowed()
