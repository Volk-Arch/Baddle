"""Sound memory: the substrate hears, remembers, recognises.

A heard sound is a hippocampal episode — a cochlear trace bound to how it felt — recognised by
`hearing.cochlea.sound_resemblance`; a sound has no addresses in the field, so its sameness is the ear's to judge. Its own store, not a shared field: in a field that also carries body
rhythm and time a specific sound drowns in the global coherence. Flow: segment (streaming VAD) → recognise → store.
"""
from __future__ import annotations


import numpy as np

from hearing.cochlea import sound_resemblance, sound_signature
from house.laws import adaptive_resonance_threshold
from house.laws import Lived
from house.swallow import swallowed

# Resemblance scale: an identical sound ≈1.0, a similar timbre ≈0.5–0.7, an unrelated one <0.4.
FAMILIAR_SIM = 0.5   # resembles a stored sound → recognised (surface + condition)
IDENTITY_SIM = 0.9   # near-identical repeat → reinforce that memory, don't duplicate

# Streaming voice-activity segmentation.
_BG_WINDOW = 64      # frames of recent background energy (~6 s at ~10 Hz)
_BG_WARMUP = 16      # learn the quiet background before segmenting
# Конец звука и его наименьшая длина — временем, а не счётом кусков: куски микрофона и радио разной длины.
_OFFSET_QUIET_S = 0.3   # тишина внутри звука дольше этого — звук кончился
_MIN_EVENT_S = 0.2      # звучание короче — щелчок, а не память


class SoundMemory:
    """All of sound memory behind one `hear`."""

    def __init__(self, runtime) -> None:
        self.rt = runtime
        # Streaming VAD state (transient — not persisted; re-fills in seconds).
        self._frames: list = []
        self._bg = Lived(float(_BG_WINDOW), _BG_WARMUP, 2.0, robust=True)
        self._bg_n = 0                    # часы фона — счёт кусков транспорта (шаг уха: секунды)
        self._active = False
        self._quiet_s = 0.0               # сколько длится тишина внутри звука, с
        self._quiet_n = 0                 # …сколькими кусками — чтобы отрезать её хвост от события

    # ── два входа: что уже прозвучало, и что с этим делать ───────────────
    def segment(self, waveform, streaming: bool = False) -> "np.ndarray | None":
        """Завершённое звуковое событие — весь клип или отрезок живого потока на его затихании (VAD); None, пока
        событие не кончилось. Кусок транспорта звуком ещё не является, и реагировать на него не на что."""
        wf = np.asarray(waveform, dtype=float)
        return self._segment(wf) if streaming else wf

    def remember(self, event, heard=None) -> bool:
        """Событие — эпизодом гиппокампа: узнать раньше, чем положить (иначе оно узнает само себя). `heard` — уже
        сделанный проход улитки (`PhaseCochlear.hear`). → положено ли новым эпизодом."""
        return self._remember(np.asarray(event, dtype=float), heard)

    # ── stages ───────────────────────────────────────────────────────────
    def _segment(self, wf) -> "np.ndarray | None":
        """Stream VAD: accrete frames while a sound sounds, return the whole event on
        its offset (sustained silence), else None. The onset bar is substrate-relative
        — a sound is a robust outlier over the recent background (mostly silence); a
        brief gap mid-sound is tolerated (offset hysteresis in time, `_OFFSET_QUIET_S`)."""
        energy = float(np.sqrt(np.mean(wf ** 2))) if wf.size else 0.0
        self._bg_n += 1
        self._bg.add(energy, float(self._bg_n))          # единица фона пока — куски транспорта (секунды — шаг уха)
        if not self._bg.lived:
            return None
        bar = self._bg.width()
        if energy > bar and energy > 1e-6:        # sounding
            self._quiet_s, self._quiet_n = 0.0, 0
            self._frames.append(wf)
            self._active = True
            return None
        if not self._active:                      # quiet background
            return None
        sr = float(self.rt._cochlear_adapter.sr)
        self._quiet_s += wf.size / sr             # quiet inside a sound — tolerate a gap
        self._quiet_n += 1
        self._frames.append(wf)
        if self._quiet_s < _OFFSET_QUIET_S:
            return None
        body = self._frames[:-self._quiet_n]      # drop the trailing silence
        self._frames, self._active, self._quiet_s, self._quiet_n = [], False, 0.0, 0
        return np.concatenate(body) if body and sum(f.size for f in body) / sr >= _MIN_EVENT_S else None

    def _remember(self, wf, heard=None) -> bool:
        """Recognise FIRST (read before write → no self-match), then store. A
        near-identical repeat reinforces the matched memory instead of duplicating."""
        # один проход улитки на событие: им же читается отпечаток, голос и слова
        heard = heard if heard is not None else self.rt._cochlear_adapter.hear(wf)
        sig = sound_signature(heard)
        if sig is None:                           # silent — no memory
            return False
        # гиппокамп и химию пишут и миг мысли, и узнавание — сессия уха держит замок ядра
        with self.rt._core:
            match = self._top_resembling(sig)
            if match is not None:
                sim, ep = match
                if sim >= FAMILIAR_SIM:
                    self._recognise(ep, sim)
                    if sim >= IDENTITY_SIM:           # the same sound again
                        self.rt.substrate.hippocampus.strengthen(ep, float(self.rt.loop.ts))
                        return False                  # …reinforced, not duplicated
            self._store(sig)
            return True

    def _recognise(self, ep, sim: float) -> None:
        """Surface «familiar»: the event carries how the sound was felt when it was lived."""
        self.rt._emit_event("heard_familiar_sound", {
            "similarity": round(sim, 3),
            "past_valence": ep.felt,
            "past_ts": float(ep.ts),
        })

    def _store(self, sig) -> None:
        """A hippocampal episode — the cochlear trace bound to how it felt; its index is empty, the ear judges sameness."""
        rt = self.rt
        rt.substrate.hippocampus.lay("sound", (), ts=float(rt.loop.ts), felt=float(rt.loop.state.valence),
                                     source="audio", trace=_trace(sig))

    # ── the one scan + metric (recognition reads it) ─────────────────────
    def _top_resembling(self, sig):
        """Best resembling heard episode (sim, episode) by `sound_resemblance`, or None when fewer than two exist to
        discriminate against (cold-start grace)."""
        scored = [(sound_resemblance(sig, _sig(ep.trace)), i, ep)
                  for i, ep in enumerate(self.rt.substrate.hippocampus.of("sound"))]
        if len(scored) < 2:
            return None
        sim, _i, ep = max(scored, key=lambda t: t[0])
        return float(sim), ep


# ── signature ⇄ the episode's trace ──────────────────────────────────────
def _trace(sig: dict) -> dict:
    """Signature → the JSON-storable trace of a heard episode: the whole sound and its time slices as complex pairs."""
    frames = sig["frames"]
    return {"complex": [[float(z.real), float(z.imag)] for z in sig["complex"]],
            "frames": None if frames is None else [[float(z.real), float(z.imag)] for z in frames]}


def _sig(trace: dict) -> dict:
    """A heard episode's trace → a signature for `sound_resemblance`."""
    from hearing.cochlea import SOUND_N_FRAMES
    fr = trace["frames"]
    return {"complex": np.asarray([complex(a, b) for a, b in trace["complex"]]),
            "frames": None if fr is None else np.asarray([complex(a, b) for a, b in fr]),
            "n_frames": SOUND_N_FRAMES}
