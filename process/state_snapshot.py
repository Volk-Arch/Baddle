"""Снимок состояния для UI — каждое поле есть проекция `f(state)`, ничего не хранится."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from core.phase_dynamics import distinctness, kuramoto_order_parameter
from core.projections import (
    aperture_radians, autonomic_tone, balance, bio_rhythm, dopamine_serotonin_profile, named_state,
    q_factor,
)
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def _kinematic(rt: "Runtime") -> dict:
    body = rt.loop.state.body
    return {
        "tick": rt.loop.tick_count, "ts": rt.loop.ts,
        "chem": [float(v) for v in rt.loop.state.chem],
        "aux": [float(v) for v in rt.loop.state.aux],
        "body": [float(v) for v in body],
        "self_recognition": round(float(getattr(rt.loop, "_last_self_recognition", 0.0)), 4),
        "coherence_R": float(kuramoto_order_parameter(body)),
        "distinctness": float(distinctness(body)),
    }


def _named(rt: "Runtime") -> dict:
    st = rt.loop.state
    qf = q_factor(rt.substrate.posteriors, body_phases=st.body)
    return {"balance": balance(st), "named_state": named_state(st), "aperture_radians": aperture_radians(st),
            "q_factor": qf, "q_cone": float(rt._cone_q()), "sync_regime": rt._current_sync_regime()}


def _bio(rt: "Runtime") -> dict:
    st = rt.loop.state
    return {"bio": {**bio_rhythm(st), "autonomic": autonomic_tone(st)}}


def _posteriors(rt: "Runtime") -> dict:
    return {"posteriors": {name: {"mean": p.mean, "variance": p.variance, "evidence": p.evidence_count}
                           for name, p in rt.substrate.posteriors.items()}}


def _relay(rt: "Runtime") -> dict:
    att = rt._relay_attention or {}
    return {"relay": {"wake": round(float(rt._relay_wake), 3), "phonemic": round(float(att.get("phonemic", 1.0)), 3),
                      "saccading": bool(rt._saccading)}}


def _channel_speeds(rt: "Runtime") -> dict:
    """Скорость волны по каналам коры — что движется: слух или мысль."""
    import numpy as _np
    cr = rt.substrate.cortical_resonator
    if getattr(cr, "last_velocity", None) is None:
        return {}
    vel = _np.abs(_np.asarray(cr.last_velocity, dtype=float) - _np.asarray(cr.intrinsic_velocity, dtype=float))
    n = len(vel)

    def _ch(slots) -> float:
        s, e = int(slots[0]), min(int(slots[1]), n)
        return round(float(_np.mean(vel[s:e])), 3) if e > s else 0.0
    return {"слух": _ch(rt.CORTICAL_PHONEMIC_SLOTS), "мышление": _ch(rt.CORTICAL_SEMANTIC_SLOTS)}


def _cortical(rt: "Runtime") -> dict:
    cr = rt.substrate.cortical_resonator
    bc = rt.substrate.belief_core
    return {
        "cortical": {"n_units": cr.n_units, "coherence": cr.coherence(), "active_coherence": cr.active_coherence(),
                     "active_units": cr.active_unit_count(),
                     "speed": round(float(getattr(rt, "_coupling_smooth", 0.0)), 3),
                     "moving": bool(getattr(rt, "_coupling_armed", False)), "channels": _channel_speeds(rt)},
        "belief_core": {"nodes": int(bc.n_nodes), "held": len(bc.held_keys())},
        "thoughts": list(getattr(rt, "_thought_trail", []) or [])[-6:],
        "pattern_health": rt._current_pattern_health(),
    }


def _clock(rt: "Runtime") -> dict:
    return {"clock": rt.substrate.timewaves.decoded_clock()}


def _life(rt: "Runtime") -> dict:
    return {"autonomous_life": {"energy": round(float(rt.substrate.energy), 4),
                                "valence": round(float(rt.substrate.valence), 4),
                                "profile": dopamine_serotonin_profile(rt.loop.state)},
            "felt": [float(v) for v in rt.substrate.felt]}


def _memory(rt: "Runtime") -> dict:
    things = getattr(rt, "_things", None)
    places = getattr(rt, "_places", None)
    hearing = rt._hearing
    out = {"graph_nodes": len(rt.graph.nodes), "phase_memory": len(rt.substrate.phase_memory),
           "things": int(things.n_wells) if things is not None else 0,
           "places": int(places.n_wells) if places is not None else 0}
    if hearing is not None:
        try:
            m = hearing.maturity()
            out["hearing"] = {"vocabulary": m["vocabulary"], "teacher_share": m["teacher_share"]}
        except Exception:
            swallowed()
    return {"memory": out}


def _prediction_loop(rt: "Runtime") -> dict:
    from core.locus_coeruleus import FORCING_NE_THRESHOLD
    lc = rt.substrate.locus_coeruleus
    hub_amp = float(lc.amplitude(rt.loop.state.chem))
    return {"prediction_loop": {"hub_amplitude": round(hub_amp, 3), "hub_active": hub_amp >= FORCING_NE_THRESHOLD,
                                "last_trigger": lc.last_trigger},
            "input_surprise": rt._last_input_surprise}


def _events(rt: "Runtime") -> dict:
    return {"recent_events": [e for e in rt._emitted_events if e.get("kind") == "wave_event"][-15:]}


DOMAINS: list[Callable[["Runtime"], dict]] = [
    _kinematic, _named, _bio, _posteriors, _relay, _cortical, _clock, _life, _memory, _prediction_loop, _events,
]


def snapshot(rt: "Runtime") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fn in DOMAINS:
        try:
            out.update(fn(rt))
        except Exception:
            swallowed()
    return out
