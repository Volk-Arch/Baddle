"""Listening turn-taking — «слушает, копит реколлы, отвечает накопившимся».

Igor's process (2026-06-11): when the user SPEAKS (mic), the substrate does not
transcribe — it LISTENS. Recalls that fire during the speech ACCUMULATE; its own
reply is SUPPRESSED while the voice is active; at the turn boundary (silence
after enough speech) the accumulated resonance VERBALIZES as one short reply.
No STT — paradigm-honest: the «what» of heard speech IS what it stirred
(resonance over phase memory), not words. The reply answers FROM that.

Mechanics (all transient, no new store):
  - `mark_voiced(rt)` — feed_audio calls it on RMS-voiced mic chunks: opens a
    turn (clears the buffer, un-suppresses nothing — the reply fires only at
    the boundary) and keeps `last_voiced` fresh.
  - `maybe_buffer_event(rt, kind, evt)` — the `_emit_event` funnel taps recall /
    heard_familiar_sound / spontaneous TEXTS into the turn buffer while
    listening is active (one tap point — events already self-surface there).
  - `maybe_listen_reply(rt)` — per-tick watcher (beside the episode watcher):
    fires ONCE per turn when speech ≥ MIN_SPEECH_S and silence ≥ SILENCE_S;
    skips silently when the LLM is busy/away or NOTHING resonated (a listener
    that has nothing stirred says nothing — honest, never invents).

The reply goes through the ordinary gateway grounding (runtime passed → anchor,
felt cue, wave, RAG all live), lands in the chat thread as a baddle_response
node and emits a `listen_reply` event — the client refreshes the thread and
SPEAKS it (the voice path), closing the voice↔voice loop.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# Voiced-chunk RMS gate — mic chunks are float waveforms ~[-1, 1]; speech RMS
# runs ~0.02-0.3, room noise ~0.005. Hardware/AGC-dependent — an MVP absolute
# gate (the cochlear path stays the perceptual judge; this only times TURNS).
VOICED_RMS = 0.012
# A turn needs this much speech before silence counts as a boundary (filters
# coughs/clicks), and this much silence to close (a breath pause must not cut
# the user off mid-sentence).
MIN_SPEECH_S = 0.9
SILENCE_S = 1.6
# Recalls count as «during listening» within this of the last voiced chunk.
LISTEN_ACTIVE_S = 6.0
BUFFER_CAP = 8


# Cap accumulated turn audio (~chunks at ~10 Hz) so a stuck-open turn can't grow
# unbounded — ~40 s of speech is far more than one conversational turn.
AUDIO_CHUNK_CAP = 400


def _state(rt: "Runtime") -> dict:
    st = getattr(rt, "_listen_turn", None)
    if st is None:
        st = {"last_voiced": 0.0, "speech_start": 0.0,
              "buffer": [], "audio": [], "replied": True}
        rt._listen_turn = st
    return st


def mark_voiced(rt: "Runtime", wf=None) -> None:
    """A voiced mic chunk arrived — open/extend the current listening turn, and
    accumulate the raw audio so the WORDS can be decoded (vosk) at the boundary."""
    st = _state(rt)
    now = time.time()
    if st["replied"] or now - st["last_voiced"] > LISTEN_ACTIVE_S:
        # New turn — fresh accumulation window.
        st["speech_start"] = now
        st["buffer"] = []
        st["audio"] = []
        st["replied"] = False
    st["last_voiced"] = now
    if wf is not None:
        buf = st.setdefault("audio", [])
        buf.append(wf)
        if len(buf) > AUDIO_CHUNK_CAP:
            buf.pop(0)


def listening_active(rt: "Runtime") -> bool:
    st = getattr(rt, "_listen_turn", None)
    return bool(st and not st["replied"]
                and time.time() - st["last_voiced"] < LISTEN_ACTIVE_S)


def maybe_buffer_event(rt: "Runtime", kind: str, evt: dict) -> None:
    """The `_emit_event` tap — accumulate what RESONATED while listening.
    Only the recall-class kinds carry «what the speech stirred»."""
    if not listening_active(rt):
        return
    text = ""
    if kind == "wave_event" and evt.get("event_kind") == "recall":
        text = str(evt.get("text") or "")
    elif kind == "spontaneous":
        text = str(evt.get("text") or "")
    elif kind == "heard_familiar_sound":
        # Узнавание звука несёт felt-тон прошлого момента (conditioning уже
        # вернул его в настроение) — дай вербализатору ту же окраску.
        pv = evt.get("past_valence")
        tone = ""
        if isinstance(pv, (int, float)):
            tone = (" — из тёплого момента" if pv > 0.3
                    else " — из резкого момента" if pv < -0.3 else "")
        text = f"звучит знакомо{tone}"
    if not text:
        return
    st = _state(rt)
    if text in st["buffer"]:
        return
    st["buffer"].append(text)
    if len(st["buffer"]) > BUFFER_CAP:
        st["buffer"].pop(0)


def maybe_listen_reply(rt: "Runtime") -> None:
    """Per-tick — close the turn at the silence boundary and verbalize the
    accumulated resonance. Silent on failure (tick chain must not break)."""
    st = getattr(rt, "_listen_turn", None)
    if st is None or st["replied"]:
        return
    now = time.time()
    if now - st["last_voiced"] < SILENCE_S:
        return                                  # still speaking / breath pause
    if st["last_voiced"] - st["speech_start"] < MIN_SPEECH_S:
        st["replied"] = True                    # a click, not a turn
        return
    st["replied"] = True                        # one shot per turn, whatever happens
    lines = list(st["buffer"])
    audio = list(st.get("audio", []))
    st["buffer"] = []
    st["audio"] = []
    try:
        if not (rt._llm_active() and not rt._llm_busy()):
            return                              # channel busy — skip the turn
    except Exception:
        return
    # WORDS first — the teacher (vosk) decodes the turn's speech and baddle answers it
    # grounded, the SAME path typed text takes («voice = keyboard»). Fall back to what
    # RESONATED (timbre) when no words decode — an honest listener never invents.
    reply = _reply_to_words(rt, audio)
    if reply is None:
        reply = _reply_to_resonance(rt, lines)
    if reply is None:
        return                                  # nothing heard, nothing stirred — silent
    response, nid = reply
    try:
        rt._record_s2("chat:listen")            # user-initiated: the user spoke
    except Exception:
        swallowed()
    rt._emit_event("listen_reply", {"text": response, "node_id": nid})


def _reply_to_words(rt: "Runtime", audio: list):
    """Decode the turn's words (vosk teacher) and answer them grounded. Returns
    (response, node_id) or None when there's no audio / no words / no vosk."""
    if not audio:
        return None
    try:
        import numpy as np
        from process import listen_words
        if not listen_words.available():
            return None
        wf = np.concatenate([np.asarray(a, dtype=float).reshape(-1) for a in audio])
        words = listen_words.transcribe(wf, sr=22050)
    except Exception:
        return None
    if not words:
        return None
    try:
        # rt.chat does the full grounded turn (ingest, reply node, wave) — voice = keyboard.
        response, _state, response_id, _res, _items = rt.chat(words, prefer_chat=True)
    except Exception:
        return None
    response = (response or "").strip()
    return (response, response_id) if response else None


def _reply_to_resonance(rt: "Runtime", lines: list):
    """Verbalize what RESONATED while listening (the timbre path) — the words weren't
    decoded, only the sound. Returns (response, node_id) or None."""
    if not lines:
        return None
    prompt = (
        "(Ты слушал голос собеседника — слова не распознаны, только звук. "
        "Пока слушал, в тебе отозвалось:\n"
        + "\n".join(f"- {ln[:160]}" for ln in lines)
        + "\nОтзовись коротко и живо, одной-двумя фразами — от того, что "
          "всколыхнулось, как реплика в разговоре.)"
    )
    try:
        response = rt.llm_gateway.chat(
            prompt, rt.substrate, rt.loop.state,
            graph=rt.graph, text_encoder=rt.text_encoder,
            runtime=rt, lang="ru",
        ).strip()
    except Exception:
        return None
    if not response:
        return None
    try:
        nid = rt.text_encoder.to_graph_node(
            rt.graph, response, node_type="baddle_response", topic="chat",
            extras={"source": "listen_reply"},
        )
        rt.llm_gateway.map_prompt_to_node(nid)
    except Exception:
        nid = -1
    try:
        from process.chat import ingest_response_to_wave
        ingest_response_to_wave(rt, response)
    except Exception:
        swallowed()
    return (response, nid)
