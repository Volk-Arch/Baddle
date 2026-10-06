"""Sound memory: heard sounds as hippocampal episodes (cochlear trace ⊕ felt); a sound has no addresses in the field,
so its sameness is the ear's (`sound_resemblance`). Its own store: in the shared field a sound drowns in body rhythm and
time. Flow: segment (streaming VAD) → recognise → store."""
from __future__ import annotations


import numpy as np

from hearing.cochlea import sound_resemblance, sound_signature
from house.laws import OUT_OF_ORDINARY, Lived
from house.swallow import swallowed

# resemblance: identical ≈1.0, similar timbre ≈0.5–0.7, unrelated <0.4
FAMILIAR_SIM = 0.5   # → recognised
IDENTITY_SIM = 0.9   # → reinforce, don't duplicate

_BG_WINDOW = 64      # frames of background energy (~6 s at ~10 Hz)
_BG_WARMUP = 16      # learn the quiet first
# временем, не счётом кусков (они разной длины)
_OFFSET_QUIET_S = 0.3   # тишина дольше, с — звук кончился
_MIN_EVENT_S = 0.2      # короче, с — щелчок


class SoundMemory:
    """All of sound memory: `segment` → `remember` (called by `Ear.feed_audio`)."""

    def __init__(self, runtime) -> None:
        self.rt = runtime
        # transient VAD state
        self._frames: list = []
        self._bg = Lived(float(_BG_WINDOW), _BG_WARMUP, OUT_OF_ORDINARY, robust=True)
        self._bg_n = 0                    # часы фона — куски транспорта (шаг уха — секунды)
        self._active = False
        self._quiet_s = 0.0               # тишина внутри звука, с
        self._quiet_n = 0                 # …в кусках — отрезать хвост

    def segment(self, waveform, streaming: bool = False) -> "np.ndarray | None":
        """Событие: клип целиком или отрезок потока на затихании; None — не кончилось."""
        wf = np.asarray(waveform, dtype=float)
        return self._segment(wf) if streaming else wf

    def remember(self, event, heard=None) -> bool:
        """Событие — эпизодом; `heard` — готовый проход улитки (один на событие). → положен ли новым."""
        return self._remember(np.asarray(event, dtype=float), heard)

    def _segment(self, wf) -> "np.ndarray | None":
        """Stream VAD: onset — robust outlier over background; the event ends on sustained silence."""
        energy = float(np.sqrt(np.mean(wf ** 2))) if wf.size else 0.0
        self._bg_n += 1
        self._bg.add(energy, float(self._bg_n))
        if not self._bg.lived:
            return None
        bar = self._bg.width()
        if energy > bar and energy > 1e-6:
            self._quiet_s, self._quiet_n = 0.0, 0
            self._frames.append(wf)
            self._active = True
            return None
        if not self._active:
            return None
        sr = float(self.rt._cochlear_adapter.sr)
        self._quiet_s += wf.size / sr             # gap inside a sound
        self._quiet_n += 1
        self._frames.append(wf)
        if self._quiet_s < _OFFSET_QUIET_S:
            return None
        body = self._frames[:-self._quiet_n]      # drop the trailing silence
        self._frames, self._active, self._quiet_s, self._quiet_n = [], False, 0.0, 0
        return np.concatenate(body) if body and sum(f.size for f in body) / sr >= _MIN_EVENT_S else None

    def _remember(self, wf, heard=None) -> bool:
        """Recognise before store (no self-match); a near-identical repeat reinforces."""
        heard = heard if heard is not None else self.rt._cochlear_adapter.hear(wf)
        sig = sound_signature(heard)
        if sig is None:
            return False
        with self.rt._core:                       # the thought moment writes hippocampus and chem too
            match = self._top_resembling(sig)
            if match is not None:
                sim, ep = match
                if sim >= FAMILIAR_SIM:
                    self._recognise(ep, sim)
                    if sim >= IDENTITY_SIM:
                        self.rt.substrate.hippocampus.strengthen(ep, float(self.rt.loop.ts))
                        return False
            self._store(sig)
            return True

    def _recognise(self, ep, sim: float) -> None:
        """Surface «familiar» with how it was felt."""
        self.rt._emit_event("heard_familiar_sound", {
            "similarity": round(sim, 3),
            "past_valence": ep.felt,
            "past_ts": float(ep.ts),
        })

    def _store(self, sig) -> None:
        """Empty index — the ear judges sameness."""
        rt = self.rt
        rt.substrate.hippocampus.lay("sound", (), ts=float(rt.loop.ts), felt=float(rt.loop.state.valence),
                                     source="audio", trace=_trace(sig))

    def _top_resembling(self, sig):
        """Best (sim, episode); None below two episodes."""
        scored = [(sound_resemblance(sig, _sig(ep.trace)), i, ep)
                  for i, ep in enumerate(self.rt.substrate.hippocampus.of("sound"))]
        if len(scored) < 2:
            return None
        sim, _i, ep = max(scored, key=lambda t: t[0])
        return float(sim), ep


def _trace(sig: dict) -> dict:
    """Signature → JSON trace."""
    frames = sig["frames"]
    return {"complex": [[float(z.real), float(z.imag)] for z in sig["complex"]],
            "frames": None if frames is None else [[float(z.real), float(z.imag)] for z in frames]}


def _sig(trace: dict) -> dict:
    """Trace → signature."""
    from hearing.cochlea import SOUND_N_FRAMES
    fr = trace["frames"]
    return {"complex": np.asarray([complex(a, b) for a, b in trace["complex"]]),
            "frames": None if fr is None else np.asarray([complex(a, b) for a, b in fr]),
            "n_frames": SOUND_N_FRAMES}
