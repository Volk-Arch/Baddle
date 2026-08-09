"""Sound memory — one place, one flow: the substrate hears, remembers, recognises.

A heard sound is a hippocampal EPISODE — a cochlear trace bound to «how I felt
when I heard it», recalled and recognised by its envelope-weighted resemblance.

Why an audio-specific organ and not the cortical resonator: the cortex is a
SHARED workspace — audio, body rhythm, time and RAG all drive its one field, so a
specific sound drowns in the global coherence (a trained sound and a novel one
read the same; measured in scripts/sound_memory_probe.py). Discrete, felt-bound
sound episodes are hippocampal — `phase_memory` — not cortical.

THE FLOW — read top to bottom:

  hear(waveform, streaming):
     perceive   feed the cortical phonemic slot          → the substrate hears it
     segment    (streaming) VAD accretes one sound event  → a ~100 ms frame isn't a memory
     remember   store the cochlear trace + felt binding   → a hippocampal episode
     recognise  resemble a past sound? → «familiar» + re-awaken its felt (conditioning)

  recall(waveform)  → the past sounds it resembles, with their felt context
  (consolidation = REM phonemic replay, core/wave_replay.replay_phonemic)

ONE metric (`adapters.phase_cochlear.sound_resemblance`), ONE store (`phase_memory`
audio snaps), ONE scan (`_resembling`, read by both recall and recognition). No
second recall path — `Runtime.feed_audio` / `recall_audio` are thin delegates here.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from adapters.phase_cochlear import sound_resemblance, sound_signature
from core.phase_memory import adaptive_resonance_threshold
from utils.swallow import swallowed

# Honest perceptual calibrations — the measured resemblance gap is wide and stable:
# an identical sound scores ≈1.0, a similar timbre ≈0.5–0.7, an unrelated one <0.4.
FAMILIAR_SIM = 0.5   # resembles a stored sound → recognised (surface + condition)
IDENTITY_SIM = 0.9   # near-identical repeat → reinforce that memory, don't duplicate

# Streaming voice-activity segmentation.
_BG_WINDOW = 64      # frames of recent background energy (~6 s at ~10 Hz)
_BG_WARMUP = 16      # learn the quiet background before segmenting
_OFFSET_QUIET = 3    # quiet frames in a row to end a sound (~300 ms)
_MIN_EVENT = 2       # sounding frames — a lone spike is not a memory


class SoundMemory:
    """All of sound memory, behind one `hear`. See the module docstring for the flow."""

    def __init__(self, runtime) -> None:
        self.rt = runtime
        # Streaming VAD state (transient — not persisted; re-fills in seconds).
        self._frames: list = []
        self._bg: deque = deque(maxlen=_BG_WINDOW)
        self._active = False
        self._quiet = 0

    # ── the one entry: the substrate hears a sound ───────────────────────
    def hear(self, waveform, streaming: bool = False, react: bool = True) -> bool:
        """Perceive a sound and remember it — directly for a clip, or once-segmented
        for the live mic stream. Returns True iff a sound event was stored.

        `react=False` (baddle's OWN voice) — still PERCEIVE it (the cochlea hears
        itself, like the brain hears its inner voice) but don't remember it as an
        external episode or read its speaker identity. «это я»."""
        wf = np.asarray(waveform, dtype=float)
        self.perceive(wf)                     # always: the substrate hears it
        if not react:
            return False                      # heard, but my own voice — no episode
        if streaming:
            wf = self._segment(wf)            # VAD — None until an event completes
            if wf is None:
                return False
        return self._remember(wf)

    def recall(self, waveform, top_k: int = 5, min_similarity: float = 0.0) -> list:
        """The past sounds this one resembles, ranked, with their felt context — so
        «I've heard this before» arrives with «how I felt then». Same scan + metric
        as recognition; substrate-relative cutoff."""
        sig = sound_signature(self.rt._cortical_audio_adapter, np.asarray(waveform))
        if sig is None:
            return []
        scored = self._resembling(sig)
        if not scored:
            return []
        sims = np.array([s for s, _, _ in scored], dtype=float)
        cutoff = adaptive_resonance_threshold(sims, hard_floor=float(min_similarity))
        hits = sorted((t for t in scored if t[0] >= cutoff), key=lambda t: -t[0])[:top_k]
        return [_recall_item(sim, idx, snap) for sim, idx, snap in hits]

    # ── stages of hear() ─────────────────────────────────────────────────
    def perceive(self, wf) -> None:
        """Encode the sound into the cortical phonemic slot — the substrate hears it
        (text and voice share this one slot / adapter)."""
        adapter = self.rt._cortical_audio_adapter
        try:
            phases = adapter.encode(wf)
        except Exception:
            phases = adapter.encode_silent()
        start, end = self.rt.CORTICAL_PHONEMIC_SLOTS
        self.rt._set_cortical_input_slot(start, end, phases=phases)

    def _segment(self, wf) -> "np.ndarray | None":
        """Stream VAD: accrete frames while a sound sounds, return the whole event on
        its offset (sustained silence), else None. The onset bar is substrate-relative
        — a sound is a robust outlier over the recent background (mostly silence); a
        brief gap mid-sound is tolerated (offset hysteresis)."""
        energy = float(np.sqrt(np.mean(wf ** 2))) if wf.size else 0.0
        self._bg.append(energy)
        if len(self._bg) < _BG_WARMUP:
            return None
        bar = adaptive_resonance_threshold(
            np.asarray(self._bg, dtype=float), robust=True, min_samples=_BG_WARMUP)
        if energy > bar and energy > 1e-6:        # sounding
            self._quiet = 0
            self._frames.append(wf)
            self._active = True
            return None
        if not self._active:                      # quiet background
            return None
        self._quiet += 1                          # quiet inside a sound — tolerate a gap
        self._frames.append(wf)
        if self._quiet < _OFFSET_QUIET:
            return None
        body = self._frames[:-self._quiet]        # drop the trailing silence
        self._frames, self._active, self._quiet = [], False, 0
        return np.concatenate(body) if len(body) >= _MIN_EVENT else None

    def _remember(self, wf) -> bool:
        """Recognise FIRST (read before write → no self-match), then store. A
        near-identical repeat reinforces the matched memory instead of duplicating."""
        sig = sound_signature(self.rt._cortical_audio_adapter, wf)
        if sig is None:                           # silent — no memory
            return False
        # Whose voice? — a whole heard event also feeds the speaker-identity channel
        # (gated to voiced speech inside; a whistle/noise is just a sound episode).
        try:
            self.rt._hear_voice(wf)
        except Exception:
            swallowed()
        match = self._top_resembling(sig)
        if match is not None:
            sim, snap = match
            if sim >= FAMILIAR_SIM:
                self._recognise(snap, sim)
                if sim >= IDENTITY_SIM:           # the same sound again
                    snap.weight += 1.0
                    snap.ts = float(self.rt.loop.ts)
                    return False                  # …reinforced, not duplicated
        self._store(sig)
        return True

    def _recognise(self, snap, sim: float) -> None:
        """Surface «familiar» + re-awaken the remembered felt valence — Pavlovian:
        a sound heard in a good moment lifts the mood when heard again, one from a
        bad moment colours it (fed to the felt-sense like mood_recovery, no magic
        push, scaled by recognition strength)."""
        ctx = snap.context or {}
        self.rt._emit_event("heard_familiar_sound", {
            "similarity": round(sim, 3),
            "past_valence": ctx.get("valence"),
            "past_ts": float(snap.ts),
        })
        past_v = ctx.get("valence")
        if past_v is not None:
            self.rt.loop._pending_felt_valence = (
                float(self.rt.loop._pending_felt_valence or 0.0) + float(past_v) * sim)

    def _store(self, sig) -> None:
        """A hippocampal episode — the cochlear trace bound to how it felt."""
        rt = self.rt
        try:
            chem = [float(x) for x in rt.loop.state.chem]
        except Exception:
            chem = None
        try:
            valence = float(rt.substrate.valence)
        except Exception:
            valence = None
        try:
            state_phases = [float(p) for p in rt._state_phase_signature()]
        except Exception:
            state_phases = None
        io = _sig_io(sig)
        rt.substrate.phase_memory.add(
            np.asarray(io["cochlear_phases"], dtype=float),
            ts=float(rt.loop.ts), merge=False,
            context={
                "source": "audio", "kind": "heard",
                # A human label so the heard sound surfaces in the memory timeline
                # (which keys on `text`) coloured by how it felt — sounds become
                # visible memories, not just an internal trace.
                "text": _heard_label(valence),
                "chem": chem, "valence": valence, "state_phases": state_phases,
                **io,
            },
        )

    # ── the one scan + metric (read by recall AND recognition) ───────────
    def _resembling(self, sig) -> list:
        """Every stored audio episode scored by `sound_resemblance` to `sig` —
        list of (sim, snapshot_idx, snap)."""
        out = []
        for idx, snap in enumerate(self.rt.substrate.phase_memory._snapshots):
            ctx = snap.context or {}
            if ctx.get("source") != "audio":
                continue
            other = _ctx_sig(ctx)
            if other is not None:
                out.append((sound_resemblance(sig, other), idx, snap))
        return out

    def _top_resembling(self, sig):
        """Best resembling stored episode (sim, snap), or None when fewer than two
        audio episodes exist to discriminate against (cold-start grace)."""
        scored = self._resembling(sig)
        if len(scored) < 2:
            return None
        sim, _idx, snap = max(scored, key=lambda t: t[0])
        return float(sim), snap


def _heard_label(valence) -> str:
    """A human label for a heard-sound episode — «🔊 услышанный звук» coloured by
    how it felt, so it reads in the memory timeline (sounds have no words)."""
    tone = ""
    if valence is not None:
        if valence > 0.3:
            tone = " · приятный"
        elif valence < -0.3:
            tone = " · резкий"
    return "🔊 услышанный звук" + tone


# ── signature ⇄ snapshot-context serialisation ───────────────────────────
def _sig_io(sig: dict) -> dict:
    """Signature → JSON-storable snapshot-context fields."""
    phases = np.asarray(sig["phases"], dtype=float) % (2 * np.pi)
    frames = sig.get("frames")
    return {
        "cochlear_phases": [float(p) for p in phases],
        "cochlear_complex": [[float(z.real), float(z.imag)] for z in sig["complex"]],
        "cochlear_frames": (
            [[float(z.real), float(z.imag)] for z in frames]
            if frames is not None else None
        ),
    }


def _ctx_sig(ctx: dict) -> "dict | None":
    """Snapshot-context fields → a signature for `sound_resemblance`, or None."""
    cc = ctx.get("cochlear_complex")
    if not cc:
        return None
    try:
        c = np.asarray([complex(p[0], p[1]) for p in cc])
    except Exception:
        return None
    fr = ctx.get("cochlear_frames")
    frames = None
    if fr:
        try:
            frames = np.asarray([complex(p[0], p[1]) for p in fr])
        except Exception:
            frames = None
    from adapters.phase_cochlear import SOUND_N_FRAMES
    return {"complex": c, "frames": frames, "n_frames": SOUND_N_FRAMES}


def _recall_item(sim: float, idx: int, snap) -> dict:
    ctx = snap.context or {}
    return {
        "similarity": float(sim), "kind": "heard_sound", "ts": float(snap.ts),
        "valence": ctx.get("valence"), "chem": ctx.get("chem"),
        "state_phases": ctx.get("state_phases"), "snapshot_idx": int(idx),
    }
