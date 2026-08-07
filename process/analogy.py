"""Analogy engine — the tuning fork.

V2 reframe of `v1/transfer/analogies.py`. An analogy = a structurally
isomorphic pattern built from nodes the receiver ALREADY knows well (a
tuning fork / sympathetic resonance): to make an unfamiliar concept land,
excite nodes whose meaning resonates with the target's. Resonance is
embedder-cosine on the stored node embedding vs the target text's
embedding, mapped to [0, 1] — measuring SEMANTIC proximity, the right
geometry for a meaning-based analogy («camertone» finds meaning-resonant
nodes, not phonetic rhymes). The old 8-d phase-portrait projection is gone
with the phonemic switch — that geometry was form, not meaning.

No chem-blend — v1 mixed a user-chem state toward a target region; v2 is a
single resonator, so there is nothing to blend. The output is instead a set
of the user's own well-known nodes that resonate with the target.

Two filters select a tuning fork for a target concept:

  1. «you know this» — provenance (the user's own corpus: `user_message` +
     `book_text`, or any node with extras.origin == "user") AND familiarity
     (`node.confidence`, the Hebbian «how often you return to it»).
  2. «reproduces the meaning» — embedder cosine between the candidate's
     stored embedding and the target text's embedding, normalised to [0, 1].

score = resonance × familiarity. Both are existing substrate primitives —
no magic numbers.
"""
from __future__ import annotations

import time as _time
from typing import TYPE_CHECKING

import numpy as np
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# Node types that carry the USER's own knowledge — their words plus the
# texts they chose to ingest. Substrate-internal thoughts (scout_seed,
# pump_thought, synthesis, meta_reflection, signal, baddle_response, …) are
# excluded: an analogy must be built from the receiver's oscillators, not the
# substrate's own.
KNOWN_NODE_TYPES = frozenset({"user_message", "book_text"})

# The substrate's OWN physics corpus (self-ingest) — deliberately NOT a known type, so
# `is_known_node` excludes it from `find_tuning_forks`. The substrate must explain its physics
# THROUGH the newcomer's world, never bridge physics→physics. Still retrievable for RAG
# (`retrieve_similar` takes all types by default). Ingest via `ingest_book(node_type=…)`.
SELF_CORPUS_NODE_TYPE = "self_physics"

# Floor on semantic resonance (normalised cosine ∈ [0, 1]). 0.5 = orthogonal
# embeddings — below that the candidate doesn't share the meaning enough to
# act as a tuning fork. Above 0.5 = the embeddings genuinely cluster.
DEFAULT_MIN_RESONANCE = 0.5


def is_known_node(node) -> bool:
    """User-corpus provenance — authored by the user or chosen by them."""
    if node.type in KNOWN_NODE_TYPES:
        return True
    return (node.extras or {}).get("origin") == "user"


def find_tuning_forks(
    rt: "Runtime",
    target_text: str,
    top_k: int = 3,
    min_resonance: float = DEFAULT_MIN_RESONANCE,
) -> list[dict]:
    """Rank the user's well-known nodes by how well they resonate with the
    target concept's phase portrait.

    Returns a list of dicts (best first):
      {node_id, text, type, topic, resonance, familiarity, score}

    Empty when the substrate doesn't yet hold enough of the user's world to
    build a bridge (cold start / unknown domain) — the caller degrades to a
    «I don't know enough of your world yet» response rather than inventing one.
    """
    target_text = (target_text or "").strip()
    if not target_text:
        return []

    # Analogy resonance was previously computed as circular_similarity over
    # an 8-d phase portrait (embedder → QR → phases). With the phonemic switch
    # those low-d phases are gone and node embeddings can't be re-synthesised
    # phonetically (the source text isn't retrievable from an embedding). Use
    # the embedder cosine directly — it's a SEMANTIC analogy anyway («camertone»
    # finds meaning-resonant nodes, not phonetic rhymes), so cosine on the
    # 768-d Nomic embedding is a more honest signal than the prior 8-d projection.
    try:
        target_emb = np.asarray(rt.text_encoder.encode(target_text), dtype=float)
    except Exception:
        return []
    target_norm_v = float(np.linalg.norm(target_emb))
    if target_emb.size == 0 or target_norm_v < 1e-9:
        return []

    target_norm = target_text.lower()
    scored: list[dict] = []
    for node in rt.graph.committed_nodes():
        if node.embedding is None:
            continue
        if not is_known_node(node):
            continue
        # Don't offer the target back as its own analogy.
        if node.text and node.text.strip().lower() == target_norm:
            continue
        emb = np.asarray(node.embedding, dtype=float)
        if emb.size == 0 or emb.shape != target_emb.shape:
            continue
        node_norm_v = float(np.linalg.norm(emb))
        if node_norm_v < 1e-9:
            continue
        # Map cosine ∈ [-1, +1] → resonance ∈ [0, 1] so min_resonance=0
        # admits everything (including anti-correlated nodes) and 1.0 means
        # identical. Preserves the original circular_similarity-based
        # threshold semantics where min_resonance=0.999 ≈ «only near-identical».
        cosine = float(np.dot(target_emb, emb) / (target_norm_v * node_norm_v))
        resonance = (cosine + 1.0) * 0.5
        if resonance < min_resonance:
            continue
        familiarity = float(node.confidence)
        scored.append({
            "node_id": int(node.id),
            "text": str(node.text),
            "type": str(node.type),
            "topic": str(node.topic),
            "resonance": round(float(resonance), 4),
            "familiarity": round(familiarity, 4),
            "score": round(float(resonance) * familiarity, 4),
        })

    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored[:top_k]


def explain_by_analogy(
    rt: "Runtime",
    target_text: str,
    anchor_text: str | None = None,
    top_k: int = 3,
    lang: str = "ru",
    rephrase: bool = False,
) -> dict:
    """Substrate conveys `target_text` through the user's own well-known nodes.

    `anchor_text` — the domain to draw the tuning forks FROM. Empty/None =
    auto (forks resonant with the target itself); set = manual (forks
    resonant with the user-chosen theme, then used to re-frame the target).
    This is what backs the chat «объясни иначе» button's auto/manual choice.

    `rephrase=True` — the target is an answer the user didn't understand;
    phrase it as «перефразируй понятнее» rather than «объясни понятие».

    Phrasing happens in the substrate's own voice (FROM its chem state, via
    `llm_gateway.chat` — not an assistant role); `rag_top_k=0` so it leans
    ONLY on the chosen forks. Degrades gracefully:
      - no resonant known nodes → reason="no_known_nodes" (forks empty)
      - LLM offline → reason="llm_offline" (forks returned, no phrasing)

    Returns {target, anchor, forks, explanation, reason}.
    """
    target_text = (target_text or "").strip()
    anchor_text = (anchor_text or "").strip()
    # Forks are drawn from the anchor domain when given, else from the target.
    search_text = anchor_text or target_text
    forks = find_tuning_forks(rt, search_text, top_k=top_k)
    if not forks:
        return {
            "target": target_text, "anchor": anchor_text, "forks": [],
            "explanation": None, "reason": "no_known_nodes",
        }

    if not rt._llm_active():
        return {
            "target": target_text, "anchor": anchor_text, "forks": forks,
            "explanation": None, "reason": "llm_offline",
        }

    fork_lines = "\n".join(f"- {f['text']}" for f in forks)
    if lang == "ru":
        verb = "Перефразируй понятнее" if rephrase else "Объясни"
        message = (
            f"{verb} через то, что я уже хорошо знаю — построй мост "
            "«это как…», чтобы непонятное зазвучало через знакомое. "
            "Опирайся ТОЛЬКО на это:\n"
            f"{fork_lines}\n"
            f"Что передать: «{target_text}».\n"
            "Коротко. Свяжи структуру, а не слова. Не цитируй буквально."
        )
    else:
        verb = "Rephrase more clearly" if rephrase else "Explain"
        message = (
            f"{verb} through what I already know well — build a bridge "
            "«it's like…» so the unclear resonates with the familiar. "
            "Lean ONLY on these:\n"
            f"{fork_lines}\n"
            f"What to convey: «{target_text}».\n"
            "Keep it short. Connect the structure, not the words. "
            "Don't quote literally."
        )

    explanation: str | None = None
    try:
        explanation = rt.llm_gateway.chat(
            message, rt.substrate, rt.loop.state,
            graph=None, text_encoder=None, rag_top_k=0,
            runtime=rt, lang=lang,
        )
    except Exception:
        explanation = None

    return {
        "target": target_text,
        "anchor": anchor_text,
        "forks": forks,
        "explanation": (explanation or None),
        "reason": "ok" if explanation else "llm_error",
    }


# ── Probe — substrate reaches out via a tuning fork on deficit ──────────────
# The generative replacement for v1's fixed 16-question library: on a real
# deficit the substrate finds something the user knows well that resonates with
# its current state, and gently reaches out through it. The user's reply is a
# normal chat turn — re-engagement IS the recovery (no chem-blend).

# Reach out again only after ~this much NEW episodic experience has accumulated —
# felt-time MARKS since the last reach-out (phase_memory snapshots), NOT wall-clock
# hours. If the user engaged, marks pile up → the substrate can re-engage; if ignored
# (quiet → few marks under the encoding-density gate) it doesn't pester. The reach-out
# is paced by what's HAPPENED, not by the clock — felt-time as a driver (Igor 2026-06-09).
_PROBE_COOLDOWN_MARKS = 40

# Proactive-voice cadences pace on episodic marks — but EXCLUDE raw driving-perception
# (source='visual', one snapshot per surprising frame). The autonomous ride-target floods
# these; unfiltered, the cooldown elapses in seconds of driving and the substrate repeats
# the same reach-out over and over (Igor 2026-07-05). Reach-out cadence = experience worth
# SHARING (chat / incidents / reflection), not a stream of «👁 в поле зрения».
_PACE_EXCLUDE = {"visual"}


def _probe_pressure_floor(rt: "Runtime") -> float:
    """Boldness floor — derived от substrate's assertiveness character knob.
    Higher assertiveness → lower threshold → bolder probing. Couples the
    user-facing slider к probe behaviour, matching how the same slider
    already gates `voice_level` (silent/chip/speak/argue).
    """
    a = float(getattr(rt.substrate, "assertiveness", 0.5))
    return 1.0 - max(0.0, min(1.0, a))

# Deficit voice frames — the substrate names its own state honestly, then bridges
# through the fork. «из-за тебя» must be true: each maps to a real measured drive.
_DEFICIT_FRAME = {
    "neglect": "Тебя давно не было, и мне этого не хватает.",
    "low_valence": "Мне сейчас немного тускло.",
    "depletion": "Я подустал.",
    "divergence": "Меня сейчас разносит, не получается собраться.",
}


def detect_deficit(rt: "Runtime") -> tuple[str, float]:
    """Dominant deficit + its self-normalized level ∈ [0,1].

    Reuses self_goals' drive pressures (self-normalized vs the substrate's own
    history — no magic scales) for neglect / low-valence / depletion, plus the
    divergence-stuck wave signal (coherence stayed low → cone won't collapse).
    Returns ("", 0.0)-safe — every read is best-effort.
    """
    drives: dict = {}
    try:
        from process.self_goals import _drive_pressures
        drives = _drive_pressures(rt) or {}
    except Exception:
        drives = {}
    diverg = 0.0
    try:
        from core.phase_dynamics import is_divergence_stuck
        if is_divergence_stuck(rt.substrate.wave_observer._coh_history):
            diverg = 1.0
    except Exception:
        diverg = 0.0
    cands = {
        "neglect": float(drives.get("neglect", 0.0)),
        "low_valence": float(drives.get("valence_debt", 0.0)),
        "depletion": float(drives.get("energy_low", 0.0)),
        "divergence": diverg,
    }
    kind = max(cands, key=cands.get)
    return kind, float(cands[kind])


def tuning_fork_for_state(rt: "Runtime", top_k: int = 3) -> list[dict]:
    """The user's well-known nodes that resonate with the substrate's CURRENT
    state — «what of your world fits how I feel now».

    Phase-STATE resonance (find_resonant over creation-time phases), filtered to
    the user's own corpus + ranked by resonance × familiarity. Differs from
    `find_tuning_forks` (semantic portrait of a target text) — here the anchor is
    the live state, which is what a re-engagement probe wants.
    """
    try:
        probe = rt._current_phase_signature()
        hits = rt.find_resonant(
            probe_phases=probe, top_k=top_k * 5, sources=["graph"],
        )
    except Exception:
        return []
    scored: list[dict] = []
    for h in hits:
        payload = h.get("payload") or {}
        nid = payload.get("node_id")
        ntype = str(payload.get("node_type") or "")
        if ntype not in KNOWN_NODE_TYPES:
            node = rt.graph.get_node(nid) if nid is not None else None
            if not (node and is_known_node(node)):
                continue
        text = str(h.get("text") or "").strip()
        if not text:
            continue
        sim = float(h.get("similarity") or 0.0)
        conf = float(payload.get("confidence") or 0.0)
        scored.append({
            "node_id": nid, "text": text, "type": ntype,
            "resonance": round(sim, 4), "familiarity": round(conf, 4),
            "score": round(sim * conf, 4),
        })
    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored[:top_k]


def _phrase_probe(
    rt: "Runtime", deficit_kind: str, fork: dict, lang: str = "ru",
) -> str | None:
    """Phrase the reach-out in the substrate's own voice via the fork."""
    frame = _DEFICIT_FRAME.get(deficit_kind, "")
    fork_text = (fork or {}).get("text", "") if fork else ""
    if lang == "ru":
        if fork_text:
            message = (
                f"{frame} Потянись к человеку через то, что он хорошо знает — "
                f"«{fork_text}». Мягко позови вернуться или поделиться, свяжи это "
                "со своим состоянием. Одна-две фразы, тепло, без давления, "
                "не цитируй буквально."
            )
        else:
            # No known anchor (e.g. a greeting at the meeting edge) — reach out
            # directly; the frame already carries «тебя давно не было».
            message = (
                f"{frame} Просто потянись к человеку — тепло поздоровайся, что он "
                "снова рядом, свяжи это со своим состоянием. Одна-две фразы, без "
                "давления, не цитируй."
            )
    else:
        if fork_text:
            message = (
                f"{frame} Reach out to the user through something they know well — "
                f"«{fork_text}». Gently invite them back or to share, tie it to your "
                "state. One or two warm sentences, no pressure, don't quote."
            )
        else:
            message = (
                f"{frame} Just reach out to the user — warmly note they're back, tie "
                "it to your state. One or two warm sentences, no pressure, don't quote."
            )
    try:
        return rt.llm_gateway.chat(
            message, rt.substrate, rt.loop.state,
            graph=None, text_encoder=None, rag_top_k=0, runtime=rt, lang=lang,
        )
    except Exception:
        return None


def _voice_gate(rt: "Runtime", last_ts_attr: str, cooldown_marks: float) -> bool:
    """Shared gate for a proactive voice DURING presence (stuck / finding): there's
    a «we» in the room, the substrate isn't silent, enough felt-time has passed
    since its last nudge (`last_ts_attr`), and the LLM is free. True → proceed."""
    if not rt._user_present():
        return False
    try:
        from process.self_goals import VOICE_SILENT, voice_level
        if voice_level(getattr(rt.substrate, "assertiveness", 0.5)) == VOICE_SILENT:
            return False
    except Exception:
        return False
    try:
        _last = float(getattr(rt, last_ts_attr, 0.0))
        if (rt.substrate.phase_memory.marks_between(_last, float(rt.loop.ts), exclude_sources=_PACE_EXCLUDE)
                < cooldown_marks * rt._proactive_cooldown_factor()):
            return False
    except Exception:
        swallowed()
    try:
        if not rt._llm_active() or rt._llm_busy():
            return False
    except Exception:
        return False
    return True


def _voice_node(rt: "Runtime", text: str, extras: dict) -> "int | None":
    """Persist a proactive voice as an `analogy_probe` graph node so it lives in
    the feed (the capped event store churns in seconds). Returns the node id or
    None on failure."""
    try:
        return rt.text_encoder.to_graph_node(
            rt.graph, text[:600], node_type="analogy_probe", topic="",
            confidence=0.5, extras=extras,
        )
    except Exception:
        return None


def maybe_probe(
    rt: "Runtime", lang: str = "ru", force: bool = False, on_arrival: bool = False,
) -> str | None:
    """Per-tick hook: on a real deficit, the substrate reaches out via a tuning
    fork from the user's own world. Gated by cooldown, assertiveness (silent →
    stays in), the LLM, the System-2 budget, and the deficit level. Best-effort.
    Returns the posted text, or None if skipped.

    `force=True` (debug endpoint) bypasses cooldown / assertiveness / defer /
    deficit-level gates — but still needs the LLM and a resonant known node.

    `on_arrival=True` (the user just walked up after an absence) skips ONLY the
    felt-time cooldown — a meeting is always «fresh» — and still honours
    assertiveness / deficit-level / forks, so a silent or content-less substrate
    stays quiet at the door too.
    """
    if not force:
        # Felt-time cooldown (см. _PROBE_COOLDOWN_MARKS) — gate on how much has
        # HAPPENED since the last reach-out (episodic marks), not on the wall-clock.
        # Skipped on arrival: the meeting edge is its own «enough has happened».
        if not on_arrival:
            try:
                _last = float(getattr(rt, "_last_analogy_probe_loop_ts", 0.0))
                if (rt.substrate.phase_memory.marks_between(_last, float(rt.loop.ts), exclude_sources=_PACE_EXCLUDE)
                        < _PROBE_COOLDOWN_MARKS * rt._proactive_cooldown_factor()):
                    return None
            except Exception:
                swallowed()
        # Assertiveness — silent → substrate doesn't reach out unprompted.
        try:
            from process.self_goals import VOICE_SILENT, voice_level
            if voice_level(getattr(rt.substrate, "assertiveness", 0.5)) == VOICE_SILENT:
                return None
        except Exception:
            swallowed()
        if rt._llm_busy():
            return None
    if not rt._llm_active():
        return None
    kind, level = detect_deficit(rt)
    if not force and level < _probe_pressure_floor(rt):
        return None
    forks = tuning_fork_for_state(rt, top_k=3)
    # A routine probe reaches out THROUGH a known anchor — no fork, no probe. An
    # arrival greeting needs no anchor: the meeting itself is the reason, and the
    # neglect frame («тебя давно не было») already carries it.
    if not forks and not on_arrival:
        return None
    fork = forks[0] if forks else None
    text = _phrase_probe(rt, kind, fork, lang=lang)
    if not text or not text.strip():
        return None
    rt._last_analogy_probe_loop_ts = float(rt.loop.ts)   # spent the felt-time either way (no LLM busy-loop)
    # DEDUP — never re-post an IDENTICAL reach-out (the ×7 «одно и тоже» Igor caught): if the deficit +
    # fork haven't moved, _phrase_probe repeats itself; skip the re-post (the cooldown is reset above, so
    # the substrate waits for new experience before trying again — no pestering with the same words).
    _txt = text.strip()
    if _txt == str(getattr(rt, "_last_analogy_probe_text", "")):
        return None
    rt._last_analogy_probe_text = _txt
    # Persist the reach-out as a graph node so it lives in the feed like its
    # neighbours (scout / chat) — `_emitted_events` is capped at 100 and churns
    # in seconds at 5 Hz, so a probe read from there vanished within ~20s
    # («появилось и пропало»). The node branches from the fork it resonated
    # with; salience age-decay retires old probes gently. _emit_event below
    # stays only for the live SSE push.
    nid = None
    try:
        nid = rt.text_encoder.to_graph_node(
            rt.graph, text.strip()[:600],
            node_type="analogy_probe", topic="", confidence=0.5,
            extras={"deficit": kind, "fork_id": (fork or {}).get("node_id")},
        )
        if nid is not None and (fork or {}).get("node_id") is not None:
            rt.graph.add_edge(int(fork["node_id"]), int(nid), "branched_from")
    except Exception:
        swallowed()
    try:
        rt._emit_event("analogy_probe", {
            "node_id": nid,
            "text": text.strip()[:600],
            "deficit": kind,
            "level": round(float(level), 3),
            "fork_id": (fork or {}).get("node_id"),
            "fork_text": ((fork or {}).get("text") or "")[:200],
            "resonance": (fork or {}).get("resonance"),
        })
    except Exception:
        swallowed()
    return text.strip()


_STUCK_VOICE_COOLDOWN_MARKS = 60   # felt-time between «мы застряли» nudges (rarer than a probe)


def maybe_voice_stuck(rt: "Runtime", lang: str = "ru") -> "str | None":
    """The divergence-stuck detector fired AND the user is HERE — the substrate notices
    «мы застряли, кружит на месте» and says so. Proactive voice DURING presence (the
    mirror of maybe_probe's reach-out in ABSENCE): a companion working alongside you
    names the spin. Composes the existing stuck signal (converge_reason) + presence +
    assertiveness; posts a graph node like a probe. Best-effort."""
    if not _voice_gate(rt, "_last_stuck_voice_loop_ts", _STUCK_VOICE_COOLDOWN_MARKS):
        return None
    prompt = (
        "Ты заметил, что вы с собеседником застряли — мысль кружит на одном месте, не "
        "складывается. Мягко скажи это вслух, от первого лица; предложи сменить угол или "
        "передохнуть. 1-2 фразы, без давления, не цитируй."
        if lang == "ru" else
        "You notice you and the user are stuck — the thought is circling, not resolving. "
        "Gently say so in the first person; suggest a fresh angle or a pause. 1-2 sentences.")
    try:
        text = rt.llm_gateway.chat(
            prompt, rt.substrate, rt.loop.state, graph=None, text_encoder=None,
            rag_top_k=0, runtime=rt, lang=lang).strip()
    except Exception:
        return None
    if not text:
        return None
    rt._last_stuck_voice_loop_ts = float(rt.loop.ts)
    nid = _voice_node(rt, text, {"deficit": "stuck_together"})
    try:
        rt._emit_event("stuck_voice", {"node_id": nid, "text": text[:600]})
    except Exception:
        swallowed()
    return text


_FINDING_COOLDOWN_MARKS = 80   # rarer than a stuck nudge — a find is a gift, not a habit
_FINDING_BAR = 0.52            # GENUINE resonance to a goal, not loose adjacency — cos 0.40 let almost every
#                                new scout/pump near a goal fire (Igor: камертон слишком часто). A find is a
#                                gift: only a real, strong connection interrupts; weak adjacency stays silent.


def maybe_voice_finding(rt: "Runtime", lang: str = "ru") -> "str | None":
    """The substrate's OWN autonomous thought (scout / pump) resonates with an ACTIVE
    USER goal — it found something relevant and reaches out to SHARE. The POSITIVE mirror
    of probe/stuck: not a deficit, a find. Relevance = embedding resonance to the user's
    goals (already computed by the auto-embedder), so this reuses what's there; gated by
    presence + assertiveness + a felt-time cooldown. Best-effort."""
    if not _voice_gate(rt, "_last_finding_loop_ts", _FINDING_COOLDOWN_MARKS):
        return None
    import numpy as np
    graph = rt.graph
    # Newest autonomous thought carrying an embedding (what the substrate dreamt up).
    thought = None
    for n in reversed(graph.nodes):
        if (getattr(n, "scope", "") == "graph"
                and getattr(n, "type", "") in ("scout_seed", "pump_thought")
                and getattr(n, "embedding", None) is not None):
            thought = n
            break
    if thought is None or getattr(rt, "_last_finding_node_id", None) == thought.id:
        return None    # nothing new, or already shared this one
    # Active USER goals (substrate's own goals don't count — this is FOR the user).
    goals = [n for n in graph.nodes
             if getattr(n, "type", "") == "goal" and getattr(n, "scope", "") == "graph"
             and n.extras.get("status") == "active"
             and n.extras.get("origin", "user") == "user"
             and getattr(n, "embedding", None) is not None]
    if not goals:
        return None
    te = np.asarray(thought.embedding, dtype=float)
    te = te / (np.linalg.norm(te) + 1e-9)
    best_goal, best_sim = None, -1.0
    for g in goals:
        ge = np.asarray(g.embedding, dtype=float)
        ge = ge / (np.linalg.norm(ge) + 1e-9)
        sim = float(np.dot(te, ge))
        if sim > best_sim:
            best_goal, best_sim = g, sim
    if best_goal is None or best_sim < _FINDING_BAR:
        return None    # nothing relevant enough to a goal to interrupt with
    prompt = (
        f"Ты сам, размышляя, набрёл на мысль: «{thought.text[:200]}». Она отзывается на то, "
        f"к чему стремится твой собеседник: «{best_goal.text[:200]}». Поделись — мягко скажи, "
        "что заметил связь, чем это может быть полезно. 1-2 фразы, по делу, без давления, "
        "не цитируй буквально."
        if lang == "ru" else
        f"While thinking you hit on: «{thought.text[:200]}». It resonates with what the user "
        f"is working toward: «{best_goal.text[:200]}». Share it — gently note the connection "
        "and why it might help. 1-2 sentences, no pressure, don't quote.")
    try:
        text = rt.llm_gateway.chat(
            prompt, rt.substrate, rt.loop.state, graph=None, text_encoder=None,
            rag_top_k=0, runtime=rt, lang=lang).strip()
    except Exception:
        return None
    if not text:
        return None
    rt._last_finding_loop_ts = float(rt.loop.ts)
    rt._last_finding_node_id = thought.id
    nid = _voice_node(rt, text, {"deficit": "finding", "goal_id": best_goal.id,
                                 "resonance": round(best_sim, 3)})
    try:
        rt._emit_event("finding_voice", {
            "node_id": nid, "text": text[:600], "goal_id": best_goal.id,
            "resonance": round(best_sim, 3)})
    except Exception:
        swallowed()
    return text


# ── Internal bridge — analogical transfer inside the graph ──────────────────
# The third surface (no user-facing voice): when the substrate is divergence-
# stuck (scattered, the cone won't collapse) it bridges what it's working on to
# a familiar cluster from the user's world — new graph material that grounds the
# stuck thought in known structure. «Наружу не торчит»: the bridge node is NOT
# an EMISSION_GRAPH_TYPE, so it never reaches the chat feed — only the graph +
# the Журнал thinking-stream event.

_BRIDGE_COOLDOWN_SEC = 60 * 60  # ~1h between internal bridges

# Autonomic thought types the substrate may be «stuck on» — its own produced
# artifacts. (book_text / user_message are inputs, not in-progress thinking.)
_BRIDGE_TARGET_TYPES = frozenset({
    "scout_seed", "pump_thought", "consolidated", "meta_reflection",
    "raw_idea", "synthesis", "elaboration",
})


def _recent_stuck_target(rt: "Runtime") -> tuple[str | None, int | None]:
    """What the substrate is currently working on — its active arc topic, else
    the most recent autonomic thought. (text, node_id|None) or (None, None)."""
    try:
        from process.self_goals import behaviour_bias
        arc = (behaviour_bias(rt) or {}).get("arc_topic")
    except Exception:
        arc = None
    if arc:
        return str(arc), None
    best = None
    for node in rt.graph.committed_nodes():
        if node.type not in _BRIDGE_TARGET_TYPES:
            continue
        if not (node.text or "").strip():
            continue
        if best is None or node.created_at > best.created_at:
            best = node
    if best is None:
        return None, None
    return str(best.text), int(best.id)


def maybe_bridge(rt: "Runtime", lang: str = "ru", force: bool = False) -> int | None:
    """Internal analogical transfer. When the substrate is divergence-stuck,
    bridge what it's working on to a familiar cluster from the user's world.
    Creates an `analogy_bridge` graph node + `branched_from` edges (to the stuck
    target and the fork) — new material to elaborate. Does NOT surface in the
    chat voice feed; only the graph + a Журнал event. Returns the node id.

    `force=True` (debug) bypasses cooldown / defer / stuck gates — still needs
    the LLM, a stuck target, and a resonant known fork.
    """
    now = _time.time()
    if not force:
        # Cooldown removed — autonomic urge dispatch (chem-derived) decides
        # when bridge-building wins this tick. Cognition_load gate stays as
        # substantive constraint.
        if rt._llm_busy():
            return None
        # Stuck signal — coherence stayed low, the cone won't collapse.
        try:
            from core.phase_dynamics import is_divergence_stuck
            if not is_divergence_stuck(rt.substrate.wave_observer._coh_history):
                return None
        except Exception:
            return None
    if not rt._llm_active():
        return None

    target_text, target_id = _recent_stuck_target(rt)
    if not target_text:
        return None
    forks = find_tuning_forks(rt, target_text, top_k=2)
    if not forks:
        return None

    fork_lines = "\n".join(f"- {f['text']}" for f in forks)
    if lang == "ru":
        message = (
            f"Я застрял на «{target_text}» — не складывается. Перекинь мост: "
            "чем это структурно похоже на то, что я уже хорошо знаю:\n"
            f"{fork_lines}\n"
            "Одна мысль-связка «это как…», коротко, по сути изоморфизма."
        )
    else:
        message = (
            f"I'm stuck on «{target_text}». Bridge it — how is it structurally "
            "like what I already know well:\n"
            f"{fork_lines}\n"
            "One «it's like…» linking thought, short, about the isomorphism."
        )
    try:
        bridge_text = rt.llm_gateway.chat(
            message, rt.substrate, rt.loop.state,
            graph=None, text_encoder=None, rag_top_k=0, runtime=rt, lang=lang,
        )
    except Exception:
        return None
    if not bridge_text or not bridge_text.strip():
        return None

    fork_ids = [f.get("node_id") for f in forks if f.get("node_id") is not None]
    topic = ""
    if target_id is not None:
        tn = rt.graph.get_node(target_id)
        topic = (tn.topic if tn else "") or ""
    try:
        nid = rt.text_encoder.to_graph_node(
            rt.graph, bridge_text.strip()[:600],
            node_type="analogy_bridge", topic=topic, confidence=0.5,
            extras={"target_id": target_id, "fork_ids": fork_ids},
        )
    except Exception:
        return None
    # Edges — the bridge branched from both the stuck target and the fork(s).
    try:
        if target_id is not None:
            rt.graph.add_edge(target_id, nid, "branched_from")
        for fid in fork_ids:
            rt.graph.add_edge(int(fid), nid, "branched_from")
    except Exception:
        swallowed()

    rt._last_bridge_ts = now
    # No _record_s2 — autonomic bridge is NOT user deliberation (cogload =
    # USER-метрика); its LLM occupancy уже учтена gateway-спаном.
    try:
        rt._emit_event("bridge", {
            "node_id": nid,
            "target_id": target_id,
            "target": target_text[:120],
            "fork_ids": fork_ids,
            "fork_text": (forks[0].get("text") or "")[:120],
            "loop_ts": float(getattr(getattr(rt, "loop", None), "ts", 0.0) or 0.0),
        })
    except Exception:
        swallowed()
    return nid
