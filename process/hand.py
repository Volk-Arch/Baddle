"""The hand as a BODY action — writing/drawing triggered OUTSIDE the manual button: a chat command
(«напиши привет») or the autonomous «хочу записать, что на уме» self-goal. The motor twin of the voice's
inner-speech channel: the substrate PRODUCES the act and emits a 'drawing' SSE event; the client renders
it on the drawing panel — exactly as the substrate emits `inner_voice` text the client turns into speech.

Honest boundary: the hand writes TEXT from its learned glyph forms (`VideoStream.write`) and redraws what
the eye sees now (`draw()`); it has no imprinted FORM of an arbitrary object (a cat), so «нарисуй кота»
writes the word «кот», it doesn't conjure a cat picture (that needs object-form imprinting, not built)."""
from __future__ import annotations

from typing import Any, Optional
from utils.swallow import swallowed


def _video(rt: Any):
    vs = getattr(rt, "_video_stream", None)
    if vs is None:
        from process.video import VideoStream
        vs = rt._video_stream = VideoStream(rt)
    return vs


def _emit(rt: Any, d: dict, act: str, label: str, trigger: str, read_back: str) -> None:
    try:
        rt._emit_event("drawing", {
            "traj": d.get("traj"), "frame_hw": d.get("frame_hw"), "colors": d.get("colors"),
            "from_memory": bool(d.get("from_memory")), "act": act, "label": label,
            "trigger": trigger, "read_back": read_back,
        })
    except Exception:
        swallowed()


def _close_write_loop(rt: Any, intended: str, read_back: str) -> float:
    """Writing is a FORWARD MODEL: to write X is to predict that the eye will SEE X. So the ink read
    back is not a UI decoration — it is the sensory consequence of my own act, and its mismatch with
    what I meant is an honest sensorimotor prediction error (predicted − observed), not |outcome|.

    Closes the hand's loop the same way «drive» closes the wheel's: log the act, stamp its lived
    outcome, feed felt-AGENCY («я причина — вышло, как задумал»). Returns the match ∈ [0,1]. All of
    it best-effort — the hand must never break the caller."""
    from difflib import SequenceMatcher
    match = SequenceMatcher(None, intended.lower(), (read_back or "").lower()).ratio()
    try:
        # the error IS the surprise — a hand that wrote what it meant is unsurprising; a scrawl jolts
        rt._emit_prediction_error(
            "рука", 1.0 - match, f"написал «{intended}», прочитал «{read_back or '—'}»")
    except Exception:
        swallowed()
    try:
        entry = rt._record_action("write", subject=intended)
        if entry is not None:
            entry.outcome_rpe = float(match - 0.5)     # read back what I meant → good; a scrawl → bad
        rt.loop._pending_felt_agency = float(match - 0.5)
    except Exception:
        swallowed()
    return float(match)


def hand_write(rt: Any, text: str, trigger: str = "chat") -> Optional[dict]:
    """Write `text` by hand from the imprinted glyph forms. Emits a 'drawing' event so the client renders
    it. Returns a short summary, or None if the alphabet isn't learned / nothing could be written."""
    vs = _video(rt)
    text = str(text or "").strip()
    if not text or not getattr(vs, "_letter_forms", None):
        return None
    d = vs.write(text)
    if not d:
        return None
    read_back = ""
    try:
        read_back = vs.read_drawing().strip()
    except Exception:
        swallowed()
    match = _close_write_loop(rt, text, read_back)     # eye → own ink → back into the substrate
    _emit(rt, d, act="write", label=text, trigger=trigger, read_back=read_back)
    return {"act": "write", "text": text, "strokes": d.get("strokes"),
            "read_back": read_back, "match": round(match, 3)}


def hand_draw(rt: Any, trigger: str = "chat") -> Optional[dict]:
    """Redraw whatever the eye is looking at now (live edge energy, letter-agnostic). Emits a 'drawing'
    event; None if the eye holds nothing to redraw."""
    vs = _video(rt)
    try:
        d = vs.draw()
    except Exception:
        return None
    if not d:
        return None
    _emit(rt, d, act="draw", label="", trigger=trigger, read_back="")
    return {"act": "draw", "strokes": d.get("strokes")}


def hand_draw_form(rt: Any, name: str, trigger: str = "chat") -> Optional[dict]:
    """Draw a NAMED thing's form FROM MEMORY — a glyph, or a shape/object the substrate was shown and named
    (`teach_form`). None if it has never seen `name` (the caller says «не знаю, как выглядит»)."""
    vs = _video(rt)
    if not vs.knows_form(name):
        return None
    try:
        d = vs.draw(letter=name)                          # recall the imprinted form and lay it down
    except Exception:
        return None
    if not d:
        return None
    _emit(rt, d, act="draw", label=name, trigger=trigger, read_back="")
    return {"act": "draw", "name": name, "strokes": d.get("strokes")}
