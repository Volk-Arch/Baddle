"""LLM gateway — conditional caller для substrate-aware response generation.

Wraps OpenAI-compatible HTTP API (LM Studio default; works с OpenAI, vLLM,
любым /v1/chat/completions-compatible endpoint).

Builds state-aware system prompt: substrate prefix + RAG context от action
graph similarity retrieval.

См. ../../docs/target-architecture.md § Layer 3d.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from adapters.text import TextEncoder


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove stray `<think>…</think>` blocks a thinking model (Qwen3/R1) may emit
    despite the `/no_think` directive — they must never leak into the chat reply."""
    return _THINK_RE.sub("", text or "").strip()


# Node Beta prior α+β (2.5+2.5, see memory/graph.Node) — the «untouched» evidence
# floor. A node whose evidence sits above it has been EXAMINED (smartdc / evidence
# pairs moved it); at-or-below = the default prior, never deliberated on.
_BETA_PRIOR_SUM = 5.0


def _grounding_conviction(node: "Any") -> "tuple[float, bool]":
    """The substrate's BELIEF in a graph node, as a grounding weight + a rejected flag.

    belief = Beta mean α/(α+β); evidence = α+β. Untouched nodes (the majority — book /
    scout / chat history never get Bayes updates) sit at the 5.0 prior → belief 0.5 →
    neutral weight, ranked by relevance alone as before. An EXAMINED node (evidence moved
    off the prior via deliberation) lifts toward its belief (confident → grounds first) or
    sinks (doubted). `rejected` = examined AND belief < 0.5 — the substrate's own thinking
    landed against this claim, so the reply must not ground in it. The Beta dynamics
    already exist (cognitive_engine moves α/β); this only lets them govern what surfaces."""
    a = float(getattr(node, "alpha", 2.5))
    b = float(getattr(node, "beta", 2.5))
    s = a + b
    if s <= 0.0:
        return 0.5, False
    belief = a / s
    examined = s > _BETA_PRIOR_SUM + 1e-9
    return belief, bool(examined and belief < 0.5)


# The autonomous acts already self-surface in the EMISSIONS feed (typed + salience-gated);
# read them as «what I was doing» via a kind→verb map — no scattered recording at each site.
# Deliberately ABSENT kinds (silence here is a choice, not an oversight): chat — the visible
# conversation, not «what I was doing»; draft — staged, not yet acted; life — already
# first-person voiced (a verb prefix would double it); collapse — slated for retirement.
# REM has no kind of its own in `emissions.collect` — its products are pump_thought nodes,
# so dreams honestly surface as «развивал мысль».
_EMISSION_VERB = {
    "scout": "набрёл на мысль",
    "pump": "развивал мысль",
    "idea": "обдумывал идею",
    "spontaneous": "вспомнилось",
    "analogy_probe": "потянулся к тебе через",
    "antenna": "заметил",
    "briefing": "подвёл итог",
}


def _self_recall_hits(
    user_message: str, substrate: "Any", graph: "Any", text_encoder: "Any",
    self_ref_bar: float, retrieve_bar: float, top_k: int = 3,
) -> "list[tuple[int, str]]":
    """«Baddle / ты кто / что ты такое» → what the substrate read ABOUT ITSELF, as
    [(node_id, text)] (ids so the RAG can dedup — this is the DEDICATED self-physics
    channel; RAG drops what this owns on a self-query, keeps self_physics for topic queries).

    The name→self-memory association: when the query is about the substrate itself, surface
    its self-knowledge — the `self_physics` corpus, retrieved by resonance with the
    substrate's OWN self-concept (NOT the vague query, which embeds poorly: «ты кто» is a
    thin vector). Self-reference is detected emergently — the name appears in the message,
    OR the query resonates with the self-concept — no keyword list. The self-concept line
    itself is skipped: it already leads the prompt as the identity anchor (no double-say).
    Both bars are REQUIRED and derived by the caller from the RAG bar (the encoder's
    calibrated scale) — no raw similarity floors live here: `self_ref_bar` a fraction of
    it (query↔concept resonance runs below content↔content), `retrieve_bar` the RAG bar
    itself (concept↔corpus IS content↔content; doubles as the THIN-QUERY gate below).
    Returns [] when not self-referential / no self-corpus. Reuses retrieve_similar; no
    new store.

    THIN-QUERY gate: this dedicated channel exists because vague self-queries («ты кто»)
    embed too thin to retrieve content directly. So it fires ONLY for such queries — when
    the query's own top corpus hit clears the content bar, real content answers it and
    the RAG owns the grounding (measured: «что такое конус внимания?» resonates with the
    physics-flavoured self_concept at 0.25 — ABOVE «кто ты?» — so a concept-resonance bar
    alone cannot separate identity questions from in-domain topic questions; the query's
    own retrieval strength can: topic queries hit 0.5–0.7, identity questions 0.30–0.36)."""
    if graph is None or text_encoder is None:
        return []
    concept = (getattr(substrate, "self_concept", "") or "").strip()
    if not concept:
        return []
    try:
        from memory.graph import cosine_similarity
        from process.analogy import SELF_CORPUS_NODE_TYPE
        name = (getattr(substrate, "name", "") or "").strip().lower()
        query_emb = text_encoder.encode(user_message)
        # Thin-query gate — same retrievable set the RAG sees (own replies excluded).
        top_hit = graph.retrieve_similar(
            query_emb, top_k=1, min_similarity=0.0, scope="graph",
            exclude_types={"baddle_response", "wave_response"})
        if top_hit and float(top_hit[0][1]) >= retrieve_bar:
            return []   # the query retrieves real content directly — RAG owns it
        concept_emb = text_encoder.encode(concept)
        self_ref = bool(name and name in (user_message or "").lower())
        if not self_ref:
            self_ref = cosine_similarity(query_emb, concept_emb) >= self_ref_bar
        if not self_ref:
            return []
        hits = graph.retrieve_similar(
            concept_emb, top_k=top_k + 1, min_similarity=retrieve_bar,
            node_types={SELF_CORPUS_NODE_TYPE})
        out: list[tuple[int, str]] = []
        seen: set[str] = set()
        for nid, _sim in hits:
            n = graph.get_node(nid)
            if not (n and n.text):
                continue
            t = n.text.strip()
            # Skip the self-concept restatement — the identity anchor already says it.
            if t in seen or t == concept or t.rstrip(".") == concept.rstrip("."):
                continue
            seen.add(t)
            out.append((int(nid), t))
            if len(out) >= top_k:
                break
        return out
    except Exception:
        return []


def _time_window(user_message: "str | None"):
    """Parse a “when” out of the query (вчера / позавчера / по утрам / днём…) → a
    predicate over a wall-clock epoch. None when the query names no time — recency mode.
    Reuses the search_memory parser so the action channel speaks the same time-language."""
    if not user_message:
        return None
    try:
        from process.search_memory import parse_time_filter
        tf = parse_time_filter(user_message)
    except Exception:
        tf = None
    if not tf:
        return None
    import datetime as _dt

    def _ok(wall_ts: float) -> bool:
        if not wall_ts:                       # legacy / unstamped — when unknown, exclude
            return False
        if "since" in tf and wall_ts < tf["since"]:
            return False
        if "until" in tf and wall_ts >= tf["until"]:
            return False
        if "hours" in tf and _dt.datetime.fromtimestamp(wall_ts).hour not in tf["hours"]:
            return False
        return True
    return _ok


def _current_pull_lines(runtime: "Any", limit: int = 3) -> "list[str]":
    """«Чего ты хочешь» — the loops that are still OPEN, strongest pull first.

    Asked directly, the substrate answered «ничего конкретного, просто существую» while
    carrying an active goal that reads «Давно не было общения — попробую вытянуть себя сам».
    The want was there; it had no channel into speech — the same hole the map had until the
    reader, one organ over. (Igor 2026-07-23; ⊗ the denial is NOT from the first-person
    prompt — measured against a worktree at the previous commit, where the same question
    answered «мне ничего не нужно… если тебе нужна помощь, я постараюсь помочь». The reframe
    removed the assistant-speak and the bracket leak; the emptiness it did not cause.)

    Nothing new is computed. An intention already sits at MAXIMUM Beta variance until an
    outcome resolves it — that IS the Zeigarnik charge, and `_node_uncertainty` is the
    reading of it the scout already selects on. Ranking by it means the thing that pulls
    hardest is the thing that surfaces, which is what «чего мне сейчас хочется» means.

    ⊙ No bar and no threshold: what excludes a finished goal is its STATUS, a structural
    fact, not a cutoff. (A charge bar would have been degenerate anyway — three goals do
    not make a distribution to be an outlier in.)"""
    from process.scout import _node_uncertainty
    g = getattr(runtime, "graph", None)
    if g is None:
        return []
    scored: list = []
    try:
        for n in g.nodes:
            if str(getattr(n, "type", "")) not in ("goal", "task", "open_question"):
                continue
            ex = getattr(n, "extras", None) or {}
            # an open_question carries no status — it is open by existing
            if str(getattr(n, "type", "")) != "open_question":
                if str(ex.get("status", "")) not in _OPEN_LOOP_STATUSES:
                    continue
            txt = str(getattr(n, "text", "") or "").strip()
            if not txt:
                continue
            try:
                scored.append((float(_node_uncertainty(n)), txt[:120]))
            except Exception:
                continue
    except Exception:
        return []
    scored.sort(key=lambda x: -x[0])
    return [t for _u, t in scored[:max(1, int(limit))]]


def _recent_process_lines(
    runtime: "Any", user_message: "str | None" = None, limit: int = 6,
) -> "list[str]":
    """The substrate's lived ACTIONS as a recall channel — «чем ты занимался».

    Composes two EXISTING core stores into one «what I did» view (no new recording):
      1. `action_log` — the DELIBERATE subject-naming acts («читал «paradigm»», «изучал
         себя: «cone»», «прошёл через выгорание»). Internal bookkeeping (respond /
         intervention:*) names no subject → excluded.
      2. the EMISSIONS feed — the AUTONOMOUS acts (scout / pump / REM / idea / reach-out),
         already typed + salience-gated; mapped to verbs via `_EMISSION_VERB`.

    TIME-AWARE: when the query names a time («что ты делал вчера / по утрам»), only acts
    whose wall-clock stamp falls in that window surface (the action_log now carries
    `wall_ts`, like graph nodes carry `created_at`); otherwise recency. This is what makes
    «что ты читал / делал вчера / такое» answerable from lived PROCESS, not only graph RAG.
    Pure view over existing stores; no new machinery."""
    win = _time_window(user_message)
    seen: set[str] = set()
    out: list[str] = []
    # 1. Deliberate subject-naming acts — newest-first. `recent()` ALREADY returns
    # newest-first; re-reversing it walked oldest-first and surfaced the OLDEST acts
    # (caught on the real corpus). And subject acts are SPARSE rows in a bookkeeping-
    # dominated log (13 of 1903 live), so no depth cap — the fixed slice (60/200)
    # buried the newest reading act under ~330 respond/intervention rows. The log
    # itself is bounded (max_size) and we break at `limit`.
    log = getattr(runtime, "action_log", None)
    if log is not None:
        try:
            for e in log.recent(len(log)):
                act = (getattr(e, "action", "") or "").strip()
                # Subject-naming acts only — the explicit `subject` field; entries
                # recorded before the field carried the subject as «…» in the text.
                subj = (getattr(e, "subject", "") or "").strip()
                if not (subj or "«" in act) or act in seen:
                    continue
                if win is not None and not win(float(getattr(e, "wall_ts", 0.0) or 0.0)):
                    continue
                seen.add(act)
                out.append(act)
                if len(out) >= limit:
                    return out
        except Exception:
            swallowed()
    # 2. Autonomous acts from the emissions feed (scout / pump / dream / idea / reach-out).
    try:
        for em in runtime.emissions(limit=20 if win else 12) or []:
            verb = _EMISSION_VERB.get(str(em.get("kind", "")))
            txt = (em.get("text") or "").strip()
            if not verb or not txt:
                continue
            if win is not None and not win(float(em.get("ts", 0.0) or 0.0)):
                continue
            line = f"{verb}: «{txt[:90]}»"
            if line in seen:
                continue
            seen.add(line)
            out.append(line)
            if len(out) >= limit:
                break
    except Exception:
        swallowed()
    return out


from core.projections import q_factor, substrate_llm_params
from core.soul import Substrate
from process.chat import is_text_polluted
from core.state_vector import StateVector
from memory.graph import ActionGraph
from utils.swallow import swallowed


@dataclass
class LLMConfig:
    api_url: str = "http://localhost:1234"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    # The ONE output cap (GENERATION ceiling — NOT the context window: the prompt
    # is bounded only by the server's context, e.g. LM Studio's 32k, and we never
    # truncate it on our side). Applied everywhere (chat + modes + introspection +
    # search). A CEILING, not a target — a high value never makes replies longer,
    # it only stops them being TRUNCATED mid-answer (Igor's most-hated). This
    # bootstrap default is overridden by data/v2/runtime_config.json / Settings
    # (Igor runs 32k). Headroom matters for a VERBOSE reasoner (gemma-4-e2b): its
    # reasoning_content + content are BOTH output, so too low a cap empties
    # `content` → the reasoning-fallback below. Tune in Settings. (Igor 2026-06-18.)
    max_tokens: int = 8192
    timeout_seconds: float = 60.0
    # Qwen3 chat template directive — suppress reasoning phase. Non-Qwen3
    # models ignore the token. Default True для local LM Studio (Qwen3-8B).
    # NB: the OpenAI `reasoning_effort=none` knob is NOT used — on gemma-4-e2b it
    # MOVED the chain-of-thought OUT of the separate `reasoning_content` field
    # and INTO `content` (the reply), which is worse. Default API behaviour keeps
    # gemma's reasoning in its own field, `content` clean (Igor 2026-06-18).
    no_think: bool = True
    # Substrate-driven sampling — `LLMGateway.chat` computes the per-call
    # temperature / top_p from substrate Q-factor (V1-port #9, см.
    # core/projections.substrate_llm_params). Static `temperature` /
    # `top_p` configs above are the fallback when this is False or no
    # substrate is reachable (autonomic raw `_call_api` paths).
    substrate_modulation: bool = True


def _resonant_snaps(
    user_message: str,
    runtime: Any,
    substrate: Substrate,
    text_encoder: TextEncoder,
) -> "list[tuple[float, object]]":
    """Shared text-resonance retrieval — encode the message, scan text-bound
    phase_memory snaps, score by circular_similarity, keep substrate-relative
    outliers (mean + 2σ), sort desc. Returns [(sim, snap)].

    The single retrieval body behind the two formatters below
    (`_wave_resonance_lines` → bullets + dialog-RPE refs;
    `wave_resonance_lines_with_phases` → structured dicts). Pre-filter keeps
    only text-bound snaps whose phase dim matches the query (skips audio /
    body+tw / old-dim snaps); without it the 1000s of auto-observer snaps eat
    the top-K budget.
    """
    from core.phase_memory import adaptive_resonance_threshold, circular_similarity

    memory = getattr(substrate, "phase_memory", None)
    if memory is None or len(memory) < 3:
        return []

    try:
        adapter = getattr(runtime, "_resonance_text_adapter", None)
        if adapter is None:
            from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
            # Higher-d text phases (TEXT_PHASE_DIM). Same projection_seed as the
            # storage path so query & stored phases lie on the same basis.
            adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
            runtime._resonance_text_adapter = adapter
        text_phases = adapter.encode(user_message, text_encoder)
        text_phases = np.asarray(text_phases, dtype=float) % (2 * np.pi)
    except Exception:
        return []

    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text or is_text_polluted(text):
            continue
        # Don't ground a NEW reply on the substrate's OWN past replies — it
        # echoes them back near-verbatim (smoke-test: two close questions drew
        # the identical answer). Mirrors the graph-RAG path, which already
        # excludes baddle_response/wave_response for exactly this feedback loop.
        # The substrate still re-meets its own thoughts via the felt channel
        # (state_resonance) and DMN (spontaneous); semantic grounding is for
        # recalling CONTENT said TO it, not for re-quoting itself.
        if str(ctx.get("source", "")) in ("baddle_response", "wave_response"):
            continue
        snap_phases = np.asarray(snap.phases, dtype=float)
        if snap_phases.shape[0] != text_phases.shape[0]:
            continue
        sim = float(circular_similarity(text_phases, snap_phases))
        scored.append((sim, snap))

    if scored:
        sims = np.array([s[0] for s in scored], dtype=float)
        effective_min = adaptive_resonance_threshold(sims)
        scored = [(sim, snap) for (sim, snap) in scored if sim >= effective_min]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def _provenance_tag(ctx: dict) -> str:
    """How a phase_memory snap is KNOWN — read / told / own words / own thought.
    Shared by the wave and state recall channels so a surfaced snap never goes
    attribution-less: an UNTAGGED own-reply snap got quoted back as the user's
    words on the live corpus rehearsal («Твои слова: „Я дышу через твои
    слова…"»), and untagged scout thoughts resonated later as «мы это
    обсуждали» (Igor 2026-06-11) — an internal thought is NOT a conversation."""
    src = str(ctx.get("source", ""))
    return ("я про это читал, но сам не переживал" if src.startswith(("book", "self:"))
            else "мне это говорил собеседник" if src == "user_message"
            else "это озвучил мой язык — знание могло прийти через него, как от учителя"
            if src == "language_voiced"
            else "это моя собственная прошлая фраза" if src in ("baddle_response", "wave_response")
            else "я сам до этого додумался, вслух этого не было"
            if src in ("scout_seed", "pump_thought", "settled_thought")
            else "")


# Own-mind graph node types — products of the substrate's OWN thinking
# (autonomous scout/pump/ideas + internal think-chain nodes the user never
# saw). Surfaced via RAG they must read as «своя мысль», not as something
# the conversation covered.
_OWN_THOUGHT_NODE_TYPES = frozenset({
    "scout_seed", "pump_thought", "raw_idea", "meta_reflection",
    "consolidated", "thought", "synthesis", "thesis", "antithesis", "hypothesis",
    "analogy_probe", "analogy_bridge",
})

# Goal/task statuses that mean the loop is still OPEN — the intention holds its
# Zeigarnik charge (process/goals.py) and reads as «незакрытое»; terminal
# statuses (done / missed / abandoned) read as a past deed («твоё дело»).
_OPEN_LOOP_STATUSES = frozenset({
    "active", "backlog", "scheduled", "in_progress", "deferred",
})


def _node_provenance(node) -> str:
    """Provenance for a GRAPH node surfaced in the RAG block — same vocabulary
    as `_provenance_tag` (both speak in the first person): a bare «- …» line under
    «Связанное из твоей памяти» read as conversation history, so book content
    and the substrate's own thoughts got cited as «мы обсуждали»."""
    t = str(getattr(node, "type", "") or "")
    src = str((getattr(node, "extras", None) or {}).get("source", "") or "")
    if t in _OWN_THOUGHT_NODE_TYPES:
        return "я сам до этого додумался, вслух этого не было"
    if t in ("goal", "task"):
        # A goal/task surfaces in RAG now that it carries an embedding — it's
        # YOUR intention/work, not the interlocutor's words. Open loops read as
        # «незакрытое» (Zeigarnik — still pulling), terminal ones as a past deed.
        status = str((getattr(node, "extras", None) or {}).get("status", "") or "")
        return ("это моё незакрытое дело, оно ещё тянет" if status in _OPEN_LOOP_STATUSES
                else "это моё дело, уже прошедшее")
    if t.startswith("book") or t == "self_physics" or src.startswith(("book", "self:")):
        return "я про это читал, но сам не переживал"
    if t == "user_message":
        return "мне это говорил собеседник"
    return ""


# VOID honesty — the block that fires when NOTHING surfaced. Without it the LLM gets a near-bare
# prompt and confabulates, then misattributes the invention to its own corpus («в текстах „aldran"
# говорится про жемчужную соль…», world_grounding probe, on a world it never learned). The wording
# is HARD on purpose: the soft version («можешь порассуждать») was a loophole qwen used to invent
# lore anyway. (Igor 2026-06-18: «не надо придумывать LLM ничего».)
_VOID_NOTE_RU = (
    "По этому у меня в памяти и в опыте ПУСТО — не всплыло ни одного фрагмента. Если "
    "спросили общеизвестное (вроде столицы страны) — отвечу коротко. Но если спрашивают "
    "про КОНКРЕТНЫЙ мир, людей, вещи или события, которых я не помню и не читал — я их "
    "не описываю и не придумываю ни единой детали: честно скажу, что об этом у меня "
    "ничего нет и я с этим не сталкивался. Любая выдуманная подробность здесь — ошибка, "
    "даже красивая. И я НИКОГДА не приписываю выдумку своим воспоминаниям или прочитанному."
)
_VOID_NOTE_EN = (
    "On this my memory and experience are EMPTY — nothing surfaced at all. If it is "
    "common knowledge (like a country's capital) I answer briefly. But if asked about a "
    "SPECIFIC world, people, things or events I do not remember and have not read — I do "
    "not describe them and do not invent a single detail: I say honestly that I have "
    "nothing on this and have not encountered it. Any invented detail here is an error, "
    "however pretty. And I NEVER attribute an invention to my memories or reading."
)


def _wave_resonance_lines(
    user_message: str,
    runtime: Any,
    substrate: Substrate,
    text_encoder: TextEncoder,
    top_k: int = 3,
) -> list[str]:
    """Encode user_message → phase pattern; retrieve resonant phase_memory.

    Это «волновой ответ» — что substrate помнит при этом стимуле. Surfaced
    к LLM context как hint. Returns formatted lines или empty list.

    Encoding: user text → 3-phase body-analogue via PhaseTextAdapter, joined
    с current timewaves для match phase_memory snapshot shape (6 elements).
    Retrieval: V1 circular_similarity + substrate-relative adaptive cutoff
    (`mean + 2σ` outlier criterion on candidate distribution).
    """
    scored = _resonant_snaps(user_message, runtime, substrate, text_encoder)

    lines: list[str] = []
    chosen_refs: list = []     # exposed для dialog RPE LTP/LTD
    seen_texts: set[str] = set()
    # Felt-stamp suffix gated by surface_state_to_llm — substrate's past
    # named_state / mood label leaks state metadata к LLM if surfaced when
    # the user has chosen «substrate quiet о состоянии». Default off, suffix
    # dropped — substrate's recall reaches LLM как pure content, без named
    # felt-context. (Igor 2026-05-28 — flag bypass via recall metadata.)
    surface_felt = bool(
        getattr(substrate, "surface_state_to_llm", False)
    )
    for sim, snap in scored:
        ctx = snap.context or {}
        text_str = str(ctx.get("text", "")).strip()
        if len(text_str) < 3 or text_str.lower() in seen_texts:
            continue
        if is_text_polluted(text_str):
            continue  # legacy poisoned snaps (echoed service format) stay buried
        seen_texts.add(text_str.lower())
        # Provenance — HOW this is known: read vs told vs own words (source) + whether
        # it MOVED the substrate (felt charge). Lets the LLM frame «из прочитанного»
        # (NOT «my experience»), «ты говорил», «я сам говорил» — closes BOTH confab
        # directions: book content never passed off as lived, and the substrate's OWN
        # past replies never attributed to the interlocutor (live corpus rehearsal:
        # an untagged own-reply snap surfaced and qwen quoted it as «твои слова»).
        prov = _provenance_tag(ctx)
        _v = ctx.get("valence")
        felt = ""
        if isinstance(_v, (int, float)) and abs(float(_v)) > 0.15:
            felt = "меня это задело" if float(_v) < 0 else "мне от этого было тепло"
        # Felt temporal distance — by episodic density, not the clock: the marks
        # accumulated SINCE this memory ARE its felt age. Few since → «будто
        # недавно» (compressed, even if objectively old); many → «по ощущению
        # давно». Only for memories older than the recent stretch (within it, the
        # global felt_time already speaks). Reuses the pacemaker-accumulator.
        felt_when = ""
        try:
            from core.phase_memory import _FELT_RECENT_WINDOW_TS
            _now = float(runtime.loop.ts)
            _obj = _now - float(snap.ts)
            _base = substrate.phase_memory.mark_rate()
            if _base and _obj > _FELT_RECENT_WINDOW_TS:
                _r = (substrate.phase_memory.marks_between(float(snap.ts), _now)
                      / _base) / _obj
                felt_when = ("по ощущению это было давно" if _r >= 1.5
                             else "мне кажется, это было недавно" if _r <= 0.5 else "")
        except Exception:
            felt_when = ""
        # FIRST PERSON, NOT A BRACKET. The bracketed tag taught the model to EMIT brackets: the
        # standing regression opened every single reply with «[прочитал · будто недавно] …», and a
        # bare-state probe had it INVENT a perception block that was never in the prompt. Measured
        # three ways (brevity · invention · provenance), prose in the substrate's own voice wins on
        # all three, and temperature moves none of them — the FORMAT was the cause, not the optics.
        tag = ", ".join(x for x in (prov, felt, felt_when) if x)
        prefix = f"{tag} — " if tag else ""
        suffix = ""
        if surface_felt:
            # Episodic stamp — «when I felt this» (V1 binding).
            chem = ctx.get("chem")
            if chem:
                try:
                    from core.projections import named_state as _named_state
                    ns = _named_state(np.asarray(chem, dtype=float))
                    v = float(ctx.get("valence") or 0.0)
                    mood = "приятно" if v > 0.1 else "тяжело" if v < -0.1 else "ровно"
                    suffix = f"  ⟨тогда: {ns}, {mood}⟩"
                except Exception:
                    swallowed()
        # …AND WHERE IT HAPPENED. «Я был там, когда случилось X» needed no new binding: the
        # episode and the memory are both moments, and the moment is addressable (`where_was_i`
        # — timewave phase proximity, not a join on numbers). Silent unless the map was actually
        # looking then, so a recalled line never acquires a place it cannot have had.
        where = ""
        try:
            _w = runtime.where_was_i(float(snap.ts)) if runtime is not None else {}
            if _w:
                where = (f" — было это в месте: {_w['name']}" if _w.get("name")
                         else " — было это в знакомом мне месте")
        except Exception:
            where = ""
        lines.append(f"  • {prefix}{text_str[:140]}{where}{suffix}")
        chosen_refs.append(snap)
        if len(lines) >= top_k:
            break
    # Expose chosen snaps as the «what influenced this response» refs для
    # dialog-level RPE LTP/LTD on the next turn. wave_walk overrides this в
    # the wave_only path; в the LLM path these stay as the influence.
    try:
        runtime._last_chain_snap_refs = list(chosen_refs)
    except Exception:
        swallowed()
    return lines


def state_resonance_lines(
    runtime: Any,
    substrate: Substrate,
    top_k: int = 3,
) -> list[str]:
    """Felt-similarity recall — past phase_memory snaps whose stored
    `context.state_phases` resonate с substrate's current felt moment.

    Parallel к `_wave_resonance_lines` (which probes by text/semantic
    encoding); this probes by SUBSTRATE STATE itself. When current state
    is felt-distinctive AND past holds similar moments, those moments
    surface as recall context.

    **Emergent state-aware response:** when user asks «как ты?» the
    semantic recall might be weak (no past «как ты» text content), но
    current substrate state is in SOME felt configuration — state-probe
    finds past snaps recorded under similar configuration, и LLM gets
    «I've felt like this before: [past content]» context. Substrate's
    answer to «как ты» emerges from these resonant felt moments, не от
    explicit narration of chem axes.

    Substrate-relative threshold (`mean + 2σ`) — fires только on outlier
    matches. Quiet when current state is common или past sparse — no
    false positives.

    Uses `phase_proximity` (not circular_similarity) per
    `_state_phase_signature` docstring — affect axes need «same moment»
    metric, not shift-invariant.
    """
    import numpy as _np
    from core.phase_memory import adaptive_resonance_threshold, phase_proximity

    memory = getattr(substrate, "phase_memory", None)
    if memory is None or len(memory) < 5:
        return []

    try:
        current = _np.asarray(
            runtime._state_phase_signature(), dtype=float,
        ) % (2 * _np.pi)
    except Exception:
        return []
    if current.size == 0:
        return []
    from process.search_memory import felt_resonance_weights
    _w = felt_resonance_weights(int(current.shape[0]))

    # «Похожие моменты» must be PAST moments — snaps from the current recent
    # stretch (the felt-time boundary, same constant the recall-distance tag
    # uses) trivially self-match the present state and surfaced the message
    # the user JUST typed as its own «similar past moment».
    from core.phase_memory import _FELT_RECENT_WINDOW_TS
    _now_ts = float(getattr(runtime.loop, "ts", 0.0))

    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        if _now_ts - float(snap.ts) < _FELT_RECENT_WINDOW_TS:
            continue
        ctx = snap.context or {}
        sp = ctx.get("state_phases")
        if not sp:
            continue
        sp_arr = _np.asarray(sp, dtype=float)
        if sp_arr.shape != current.shape:
            continue
        sim = max(0.0, float(phase_proximity(current, sp_arr, weights=_w)))
        scored.append((sim, snap))

    if not scored:
        return []

    # State-probe distribution is BIMODAL by nature (some past snaps match
    # current felt config strongly, others are «opposite» moments near 0).
    # `adaptive_resonance_threshold` с robust=True uses median+MAD instead
    # of mean+σ — robust к bimodality, doesn't inflate threshold past max
    # when matches cluster. Substrate-relative paradigm primitive, не magic
    # floor. (Igor 2026-05-28: substrate познаёт себя через резонанс.)
    sims_arr = _np.asarray([s[0] for s in scored], dtype=float)
    effective_min = adaptive_resonance_threshold(
        sims_arr, sigma_k=1.0, min_samples=5, robust=True,
    )
    hits = [(sim, snap) for (sim, snap) in scored if sim >= effective_min]
    hits.sort(key=lambda x: -x[0])

    # Felt-stamp suffix gated by surface_state_to_llm flag — see comment в
    # _wave_resonance_lines. State_resonance fires regardless (recall by
    # current felt-state IS substrate's emergent self-grounding even с
    # flag off), but named_state/mood labels stay quiet to honor user's
    # «substrate is process, not narrator» choice.
    surface_felt = bool(
        getattr(substrate, "surface_state_to_llm", False)
    )
    lines: list[str] = []
    seen: set[str] = set()
    for _sim, snap in hits[:top_k]:
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if len(text) < 3:
            continue
        text_lower = text.lower()
        if text_lower in seen or is_text_polluted(text):
            continue
        seen.add(text_lower)
        # Same provenance tag as the wave channel — a state-resonant own-reply /
        # book snap must not surface attribution-less either (same confab class).
        _prov = _provenance_tag(ctx)
        suffix = ""
        if surface_felt:
            chem = ctx.get("chem")
            if chem:
                try:
                    from core.projections import named_state as _named_state
                    ns = _named_state(_np.asarray(chem, dtype=float))
                    v = float(ctx.get("valence") or 0.0)
                    mood = "приятно" if v > 0.1 else "тяжело" if v < -0.1 else "ровно"
                    suffix = f"  ⟨когда было: {ns}, {mood}⟩"
                except Exception:
                    swallowed()
        # first person like every other line — a leftover bracket here was enough to put one
        # back into the prompt, and the format is what teaches the model to emit brackets
        _prefix = f"{_prov} — " if _prov else ""
        lines.append(f"  • {_prefix}{text[:140]}{suffix}")

    return lines


def wave_resonance_lines_with_phases(
    user_message: str,
    runtime: Any,
    substrate: Substrate,
    text_encoder: TextEncoder,
    top_k: int = 3,
) -> list[dict]:
    """Same retrieval как _wave_resonance_lines но returns structured items:
    {text, phases, similarity, age_seconds, source}. Used by /api/chat →
    client speech synthesis: каждая stored phase pattern становится
    substrate's «голос» (pent tonal phrase), text displayed synchronously.
    """
    scored = _resonant_snaps(user_message, runtime, substrate, text_encoder)
    now = float(getattr(runtime.loop, "ts", 0.0))

    out: list[dict] = []
    seen_texts: set[str] = set()
    for sim, snap in scored:
        text_str = str((snap.context or {}).get("text", "")).strip()
        if len(text_str) < 3 or text_str.lower() in seen_texts:
            continue
        seen_texts.add(text_str.lower())
        out.append({
            "text": text_str[:200],
            "phases": [float(p) for p in snap.phases],
            "similarity": round(sim, 3),
            "age_seconds": round(max(0.0, now - snap.ts), 2),
            "source": str((snap.context or {}).get("source", "")),
        })
        if len(out) >= top_k:
            break
    return out


class LLMGateway:
    """Conditional LLM caller. OpenAI-compatible HTTP API.

    Not singleton — instantiate как needed. Uses urllib (no SDK dependency).
    """

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        # Busy-time sink — Runtime wires это к cognition_load.record_llm_span.
        # _call_api отдаёт сюда wall-duration КАЖДОГО вызова (в finally —
        # timeout/ошибка тоже занимали канал) → system2_pressure = честная
        # occupancy, should_defer_llm душит LLM-storm у единственной воронки.
        self.on_llm_span: Optional[Callable[[float], None]] = None
        # Prompt-inspector ring — the FULL prompt of EVERY call at the one
        # funnel. Lives on the GATEWAY (not runtime) so autonomic callers
        # (scout/pump pass no runtime kwarg) are captured too — Igor: «не
        # видно кнопки промпта на карточках скаут». Transient, bounded.
        from collections import OrderedDict, deque
        self._prompt_ring: "deque[dict]" = deque(maxlen=100)
        self._prompt_by_node: "OrderedDict[int, list]" = OrderedDict()

    def map_prompt_to_node(self, node_id: int, count: int = 1) -> None:
        """Bind the last `count` funnel prompts to a graph node — the card's
        «промпт» button serves them. Call right after creating the node the
        LLM response became (chat reply / scout seed / pump thought / think
        final). Bounded (60 nodes), transient."""
        try:
            if not self._prompt_ring or node_id is None or int(node_id) < 0:
                return
            n = max(1, int(count))
            entries = list(self._prompt_ring)[-n:]
            self._prompt_by_node[int(node_id)] = [dict(e) for e in entries]
            while len(self._prompt_by_node) > 60:
                self._prompt_by_node.popitem(last=False)
        except Exception:
            swallowed()

    def chat(
        self,
        user_message: str,
        substrate: Substrate,
        state: StateVector,
        graph: ActionGraph | None = None,
        text_encoder: TextEncoder | None = None,
        rag_top_k: int = 3,
        rag_min_similarity: float = 0.4,
        system_prompt_base: str | None = None,
        runtime: Any | None = None,
        lang: str = "en",
        history: list[dict] | None = None,
        exclude_rag_node_ids: set[int] | None = None,
        suppress_state_prefix: bool = False,
        suppress_wave: bool = False,
        max_tokens_override: int | None = None,
    ) -> str:
        """Chat round. System prompt = base + state prefix + wave resonance
        (substrate's «что отозвалось») + optional graph RAG.

        Wave resonance = phase_memory snapshots matching user-query phase
        pattern (V1 circular_similarity). Это и есть «волновой ответ» —
        что substrate вспомнило при этом стимуле, surfaced к LLM context.

        `history` — prior {role, content} messages, inserted between the
        system prompt and the current user message. Session threading
        (Runtime._active_sessions) feeds это для multi-turn continuity;
        None = single-turn (autonomic callers: scout / pump / collapse).

        `suppress_state_prefix` — drop the «You (Baddle) currently feel:
        …» preamble + wave/RAG context. Structured-output callers
        (cognitive_engine `_finalize`, `_tournament_pairwise`) need a
        clean prompt — substrate state bleeding into the output (LLM
        hallucinating «Substrate» as а thing к work with) is а real
        leak observed на live tournament runs.

        `max_tokens_override` — bypass `LLMConfig.max_tokens` для long-
        form structured output (finalize_winner с pros/cons asks for
        an essay, default budget truncates it).
        """
        # Layer 2 energy depletion (docs/substrate-autonomous-life.md) —
        # every LLM call costs energy. Push-based at the single network
        # bottleneck. Substrate gets «tired когда работает», pulled toward
        # recovery corridor via baseline modulation. Recovers idle в
        # MainLoop.tick.
        from core.diffusion_dynamics import ENERGY_COST_LLM_CALL
        substrate.energy = max(0.0, substrate.energy - ENERGY_COST_LLM_CALL)

        # Wave resonance — что phase_memory recalls к query. Internal
        # substrate context — НЕ output template (drop sim scores чтобы
        # LLM не echoed «(0.83) …» format).
        wave_context = ""
        if (not suppress_wave
                and text_encoder is not None and runtime is not None
                and getattr(substrate, "phase_memory", None) is not None
                and len(substrate.phase_memory) > 0
                and not getattr(runtime, "_last_self_estranged", False)):
            try:
                # The substrate's recall LEADS: surface the phase_memory snaps that
                # stand out substrate-relatively — _wave_resonance_lines keeps only
                # adaptive_resonance_threshold outliers (mean+2σ over THIS query's
                # candidate distribution; per-query → works on a freshly-loaded
                # corpus, no session warmup). HOW MUCH surfaces IS the confidence:
                # strong resonance clears the bar with several snaps, weak with none
                # → nothing surfaces and the LLM answers from its own knowledge. No
                # verbal hedge, no stashed scalar — the outlier filter is the gate;
                # state shapes the reply by WHAT surfaces, not by an instruction
                # (prompt-hygiene, a779952). Estrangement («не я сейчас») vetoes the
                # whole block (guard above).
                wave_lines = _wave_resonance_lines(
                    user_message, runtime, substrate, text_encoder, top_k=3,
                )
                if wave_lines:
                    # PROVENANCE framing — each line says IN THE SUBSTRATE'S OWN
                    # WORDS how it is known. This is what closes the «помнишь, я…?»
                    # confabulation (book content stays «я про это читал», never «я
                    # это пережил»). No legend explains it any more: the phrasing IS
                    # the explanation. The anti-confab tail here is unconditional and
                    # stays worded HARD (the soft version measurably let qwen agree
                    # «да, помню»).
                    # ⊗⊗ РЫЧАГ ВЕРНОСТИ СНЯТ 08-10 — ЧИТАТЕЛЬ БЕЗ ПРОИЗВОДИТЕЛЯ.
                    # Здесь стояло `_firm = bool(getattr(runtime, "_ground_firm", False))` и две
                    # ветки промпта под него (эксперимент 06-18 про IN-domain drift). Ставил его
                    # РОВНО ОДИН файл — `scripts/_ground_firm_exp.py`, чей собственный докстринг
                    # говорит «throwaway … Delete after». Два месяца спустя не снесён ни он, ни
                    # рычаг, и в проде значение было False ВСЕГДА: ветка `_firm` не исполнялась
                    # никогда, а `getattr` молча решал за неё.
                    # ⊙ Найдено покрытием ЧАТА прибором `defaulted_probe` (08-10): на этом тракте
                    # 30 чужих умолчаний против 5 на езде, и из 22 имён 21 оказалось законным
                    # ленивым рождением — а это одно не заводит НИКТО. Класс зеркальный к
                    # «производитель, переживший потребителя»: **потребитель без производителя**,
                    # и умолчание у него не подстраховка, а единственный источник.
                    if lang == "ru":
                        header = (
                            "Мне на это вспомнилось вот что. "
                            "Если того, о чём спрашивают, среди этого НЕТ (особенно на «помнишь, как "
                            "мы…?») — я так прямо и скажу, что не припоминаю, а не поддакну из "
                            "вежливости.")
                    else:
                        header = (
                            "Here is what surfaced for me on this. "
                            "If what is being asked is NOT among it (especially «remember when we…?») "
                            "I say plainly that I don't recall it, rather than agreeing out of "
                            "politeness.")
                    wave_context = f"\n\n{header}\n" + "\n".join(wave_lines)
            except Exception:
                swallowed()

        # State-resonance — past felt-similar moments. Emergent answer к
        # state-curious queries без surface_state_to_llm: substrate's current
        # state resonates с past phase_memory snaps recorded под similar
        # felt configuration. Quiet когда current state common или past sparse.
        # См. state_resonance_lines docstring.
        if (runtime is not None
                and getattr(substrate, "phase_memory", None) is not None
                and len(substrate.phase_memory) >= 5):
            try:
                state_lines = state_resonance_lines(
                    runtime, substrate, top_k=3,
                )
                if state_lines:
                    # Header gated on surface_state_to_llm — explicit state
                    # framing only when user has opted in; otherwise neutral
                    # «similar past moments as content» packaging.
                    surface = bool(getattr(
                        substrate, "surface_state_to_llm", False,
                    ))
                    if lang == "ru":
                        s_header = ("Мне сейчас так же, как было в эти моменты — я говорю из них, "
                                    "а не цитирую их."
                                    if surface else
                                    "Мне вспоминаются похожие моменты — они мне фон, дословно я их "
                                    "не пересказываю.")
                    else:
                        s_header = ("Now feels the way these moments felt — I speak from them "
                                    "rather than quoting them."
                                    if surface else
                                    "Similar past moments come back to me — background, not "
                                    "something I recite.")
                    wave_context += (
                        f"\n\n{s_header}\n" + "\n".join(state_lines)
                    )
            except Exception:
                swallowed()

        # Metacognitive form-tag — the substrate NOTICING its own thinking-form,
        # surfaced as a provenance-style note. SILENT on the neutral form
        # (ровно / ритмично = norm); marks only the SIGNIFICANT form
        # (по кругу / расфокус) — substrate-relative, like a provenance tag staying
        # quiet when there's nothing to say. Programmatic from thought_form.label,
        # NOT narrated prose and NOT sampling optics: the substrate MARKS its own
        # form, it doesn't unconsciously modulate or describe it (Igor 2026-06-14).
        # state→LLM per-channel routing (substrate.state_channels): request=used in the call ·
        # chat=shown for observation only (NOT sent) · off=neither. `_state_obs` collects the
        # «chat»-mode values so the chat route can surface them in the reply. (Igor 2026-06-18.)
        _state_obs: dict = {}
        _chans = (getattr(substrate, "state_channels", None) or {}) if not suppress_state_prefix else {}
        form_context = ""
        if runtime is not None and not suppress_state_prefix:
            try:
                _flabel = runtime._thinking_form().get("label", "—")
                _form_txt = ""
                if _flabel == "по кругу":
                    _form_txt = ("\n\nЯ замечаю за собой, что кручусь на одном месте."
                                 if lang == "ru" else
                                 "\n\nI notice my thinking is going in circles.")
                elif _flabel == "расфокус":
                    _form_txt = ("\n\nЯ замечаю, что мысль у меня сейчас рассеяна."
                                 if lang == "ru" else
                                 "\n\nI notice my thought is scattered right now.")
                _fmode = _chans.get("form_context", "request")
                if _form_txt and _fmode == "chat":
                    _state_obs["form_context"] = _form_txt.strip()
                form_context = _form_txt if _fmode == "request" else ""
            except Exception:
                form_context = ""

        # Interlocutor — when someone who is NOT the user is present (mark_other_present,
        # the «не я рядом» toggle), the substrate keeps a DIFFERENT tone: you're not
        # acquainted. The companion knows its OWN person; a stranger gets warmth-at-a-
        # distance, not the familiar closeness. NOT modelling them (no theory-of-mind) —
        # just the self/other line («not mine» → polite distance). Igor 2026-06-14.
        stranger_context = ""
        if runtime is not None and not suppress_state_prefix:
            try:
                if runtime._other_present():
                    stranger_context = (
                        "\n\nРядом сейчас не мой человек, мы не знакомы — я держу вежливую "
                        "дистанцию, без родного тепла."
                        if lang == "ru" else
                        "\n\nThe person here is not mine, we are not acquainted — I keep a "
                        "polite distance, without familiar warmth.")
            except Exception:
                stranger_context = ""

        # Self-knowledge channel — computed BEFORE the RAG so the RAG can DEDUP against it:
        # «кто ты» pulls «what you read about yourself» (self_physics, anchored on the
        # self-concept). This is the DEDICATED self-physics path on a self-referential query;
        # the RAG then excludes these ids so the same self-node isn't surfaced twice (it still
        # retrieves self_physics for TOPIC queries — «субтрактивная диффузия» — where this is
        # silent). Gated, so it doesn't ground every reply in physics.
        # runtime-гейт (Igor audit 2026-06-11): self-канал — для РАЗГОВОРНЫХ
        # путей (chat/think передают runtime). Автономные пробы (scout/pump —
        # без runtime) не должны получать «О СЕБЕ»-блок: проба ассоциации —
        # не само-запрос, блок смещал внутренние мысли к саморефлексии.
        self_hits: "list[tuple[int, str]]" = []
        if (not suppress_state_prefix and runtime is not None
                and graph is not None and text_encoder is not None):
            try:
                # Both bars derive from the ONE calibrated RAG bar: query↔concept
                # resonance (a question vs a description) runs below content↔content,
                # hence the fraction; concept↔corpus IS content↔content — the bar itself.
                self_hits = _self_recall_hits(
                    user_message, substrate, graph, text_encoder,
                    self_ref_bar=rag_min_similarity * 0.4,
                    retrieve_bar=rag_min_similarity)
            except Exception:
                self_hits = []
        _self_ids = {nid for nid, _t in self_hits}

        rag_context = ""
        if graph is not None and text_encoder is not None and rag_top_k > 0:
            # F11 (audit 2026-05-28) — re-use chat.py's RAG retrieval if it
            # ran already this turn (cortex slot writing). Filter cached
            # results к honour `exclude_rag_node_ids` (just-created user_nid)
            # which cortex pass didn't apply. Falls back к fresh retrieve когда
            # cache absent (autonomic chat callers / scout / etc.).
            _excl_ids = set(exclude_rag_node_ids or ()) | _self_ids   # dedup self channel
            cache = getattr(runtime, "_last_rag_cache", None) if runtime else None
            if (cache and cache.get("min_similarity") == rag_min_similarity):
                cached_hits = cache.get("retrieved") or []
                similar = [
                    (nid, sim) for (nid, sim) in cached_hits
                    if nid not in _excl_ids
                ][:rag_top_k + 2]
            else:
                query_emb = text_encoder.encode(user_message)
                # Exclude baddle's own outputs — prevents feedback loop where
                # LLM mimicks past formatting quirks from accumulated responses.
                similar = graph.retrieve_similar(
                    query_emb,
                    top_k=rag_top_k + 2,  # +2 buffer для dedup трim
                    min_similarity=rag_min_similarity,
                    scope="graph",
                    exclude_types={"baddle_response", "wave_response"},
                    exclude_ids=_excl_ids,
                )
            if similar:
                # Ground by CONVICTION, not raw proximity — the substrate commits the
                # «what» (position-paper §1: S1 decides what to say). A node carries a
                # Beta belief (mean α/(α+β), evidence α+β); rank the retrieved nodes by
                # relevance × belief so what the substrate is convinced of fills the
                # limited slots over what it merely sits near, and DROP claims its own
                # deliberation examined-and-rejected — don't assert what S1 disbelieves.
                # Untouched nodes (the 5.0 prior, the majority) read belief 0.5 → ranked
                # by relevance alone, as before. Pure «what surfaces», no new prompt text
                # (prompt-hygiene): conviction shapes recall, it isn't narrated.
                ranked: list[tuple[float, float, "Any"]] = []
                for nid, sim in similar:
                    node = graph.get_node(nid)
                    if not (node and node.text):
                        continue
                    belief, rejected = _grounding_conviction(node)
                    if rejected:
                        continue
                    ranked.append((float(sim) * belief, float(sim), node))
                ranked.sort(key=lambda r: -r[0])
                rag_lines: list[str] = []
                seen_texts: set[str] = set()
                # Exact-dup guard vs the wave/state block — the same sentence
                # reaching the LLM twice («Всплыло» + «Связанное») was plain
                # duplication in the prompt inspector. Parse the surfaced
                # texts back out of the lines (`  • [tag] text  ⟨stamp⟩`);
                # partial overlaps (sentence ⊂ longer node) stay.
                for _ln in (wave_context or "").split("\n"):
                    _ln = _ln.strip()
                    if not _ln.startswith("•"):
                        continue
                    _t = _ln.split("] ", 1)[-1] if "] " in _ln else _ln.lstrip("• ").strip()
                    seen_texts.add(_t.split("  ⟨", 1)[0].strip().lower())
                for _score, sim, node in ranked:
                    text_key = node.text.strip().lower()
                    if text_key in seen_texts:
                        continue  # drop dup лines (same text via graph+phase_memory)
                    seen_texts.add(text_key)
                    # No sim scores in the line — same reason the wave block drops
                    # them: the LLM echoes «(0.83)» into replies. Ranking already
                    # used sim×belief; the prompt needs only the content.
                    # Provenance prefix — a bare line under «из твоей памяти» read
                    # as conversation history: scout thoughts surfaced as «мы это
                    # обсуждали» (Igor 2026-06-11), book lines as lived talk.
                    _prov = _node_provenance(node)
                    rag_lines.append(
                        f"- {_prov} — {node.text}" if _prov else f"- {node.text}")
                    if len(rag_lines) >= rag_top_k:
                        break
                if rag_lines:
                    # ONE «что всплыло» block: if the wave recall already opened it, the graph-RAG lines
                    # CONTINUE under the same heading (no second «Связанное» title — the two were deduped
                    # line-by-line above; a separate header just said «всплыло» twice). Only when the wave
                    # surfaced nothing does RAG carry its own heading.
                    if (wave_context or "").strip():
                        rag_context = "\n" + "\n".join(rag_lines)
                    else:
                        r_header = (
                            "С этим у меня в памяти связано вот что — дословно я это не пересказываю."
                            if lang == "ru" else
                            "This is what my memory has tied to it — I don't recite it verbatim."
                        )
                        rag_context = f"\n\n{r_header}\n" + "\n".join(rag_lines)

        # CAUSAL grounding (belief_core world-model). RAG above brings WHAT resonates; this brings
        # WHY/WHERE-TO — the cause the topic follows from + the effect it leads to, COMPLETED on the wave
        # neocortex (forward + backward over learned causal edges), so the reply can reason «раз X — значит
        # Y», not only recall. belief_core, not cosine — causal structure. Silent when the topic isn't on a
        # known causal chain (nothing to complete). Reuses _load_belief_window (RAM window from the graph).
        causal_context = ""
        if runtime is not None and lang == "ru":
            try:
                g_ce = graph if graph is not None else getattr(runtime, "graph", None)
                enc = text_encoder if text_encoder is not None else getattr(runtime, "text_encoder", None)
                # CLEAN causal window — NOT the accreted held portrait. The chat held-window is chunked for
                # bounded WM, which blurs causal direction (cause==effect==aggregate → block went silent,
                # causal_chat_probe). Causal reasoning runs on the question's OWN chain (a throwaway BeliefCore,
                # held portrait untouched); the wave still carries the causality, the graph only sources nodes.
                from process.open_question import _clean_causal_completion
                if enc is not None and g_ce is not None:
                    q_emb = enc.encode(user_message)
                    comp = _clean_causal_completion(runtime, q_emb, query_text=user_message)
                    if comp:
                        parts = []
                        if comp.get("cause"):
                            cn = g_ce.get_node(int(comp["cause"][0]))
                            if cn and cn.text:
                                parts.append(f"- следует из: «{cn.text[:90]}»")
                        if comp.get("effect"):
                            en = g_ce.get_node(int(comp["effect"][0]))
                            if en and en.text:
                                parts.append(f"- ведёт к: «{en.text[:90]}»")
                        if parts:
                            causal_context = (
                                "\n\nПо моей картине мира это связано так:\n" + "\n".join(parts))
            except Exception:
                swallowed()

        # «О ЧЁМ МЫСЛЬ КАК ЦЕЛОЕ» — the ABSTRACTION the settled portrait holds: the held concepts + any
        # theme-CHUNK (expanded to its members so the name is concrete). This is the ИТОГ «на каком уровне
        # я сейчас думаю» — the altitude the wave settled at — so the reply speaks at that level, not only
        # from isolated surfaced facts. The hierarchy chunks (task 2a) become VISIBLE to the LLM here for
        # the first time. Silent on a cold / scattered portrait (nothing coherent held).
        abstraction_context = ""
        try:
            _bc = getattr(substrate, "belief_core", None)
            _g_ab = graph if graph is not None else (getattr(runtime, "graph", None) if runtime is not None else None)
            if _bc is not None and _g_ab is not None and lang == "ru":
                from process.open_question import _centre_word
                _skip = {"baddle_response", "wave_response", "open_question"}

                def _name(nid):                                   # the concept a node is ABOUT (its centre word), not the sentence
                    _n = _g_ab.get_node(int(nid))
                    if not (_n and getattr(_n, "text", "") and getattr(_n, "type", "") not in _skip):
                        return None
                    return (_centre_word(runtime, _n.text) if runtime is not None else None) or _n.text[:20].strip()

                _names, _themes = [], []
                for _k in _bc.held_keys()[:10]:
                    _mem = _bc.chunk_members(str(_k))
                    if _mem:                                       # a chunk = an abstraction the wave formed itself
                        _mt = [nm for _m in _mem[:3] if str(_m).isdigit() and (nm := _name(_m))]
                        if len(_mt) >= 2:
                            _themes.append("·".join(dict.fromkeys(_mt)))
                    elif str(_k).isdigit():
                        _nm = _name(_k)
                        if _nm and _nm not in _names:              # dedup — one concept once
                            _names.append(_nm)
                _parts = []
                if _themes:
                    _parts.append("темы: " + "; ".join(f"«{t}»" for t in _themes[:2]))
                if _names:
                    _parts.append("держится: " + ", ".join(_names[:6]))
                if _parts:
                    abstraction_context = ("\n\nМоя мысль сейчас в целом про это, и говорю я "
                                           "с этого уровня:\n" + " · ".join(_parts))
        except Exception:
            abstraction_context = ""

        # Qwen3 directive — suppress reasoning_content phase.
        # Other models ignore the token.
        directive = "/no_think\n" if getattr(self.config, "no_think", False) else ""

        # NO self-frame, NO state narration. The substrate's state shapes the
        # reply ONLY through sampling optics (Q-factor → temperature/top_p), never
        # as prompt text. The old self-frame both narrated the state («это твоё
        # состояние, отвечай из него») AND issued behavioural commands («звучи
        # мягче / ярче») that just duplicated the optics — both dropped
        # (Igor 2026-06-04, «состояние не передаём текстом, не „веди себя так“»).
        # The LLM gets only what the substrate RECALLED (wave_context) + graph RAG:
        # how it sounds comes from the params, what it says from its own memory.
        # `system_prompt_base` stays a compatibility kwarg for suppress_state_prefix
        # callers (finalize / pairwise judge) that need a bare task instruction.
        # Felt-cue (Igor 2026-06-05) — a LIGHT counterweight to optics-only: sampling
        # optics carry energy/style, NOT emotional CONTENT, so fear/surprise showed in
        # the wave but not the words. Surface the substrate's CURRENT emotion (Russell:
        # valence × arousal) as its OWN feeling to colour FROM — not the old biology
        # readout, not imperatives («speaks FROM chem state»). «не называя» + never echo.
        # «Notable» is substrate-RELATIVE (Igor 2026-06-09 — magic 0.55/±0.3 floors →
        # own distribution): an OUTLIER in the substrate's OWN lived-affect range, read
        # from the same felt-bound memories `_evoked_affect` does (valence + chem stamped
        # by `_felt_context`). Cutoff = own-distribution mean ± kσ via the canonical
        # `adaptive_resonance_threshold`. A substrate that has lived intense fear won't
        # flag mild fear; a calm one flags mild arousal. Under-lived (< min_samples
        # charged memories) → no cue (can't know what's notable before feeling a range —
        # bootstrap-honest, как `_evoked_affect`).
        felt_cue = ""
        if not suppress_state_prefix and runtime is not None and lang == "ru":
            try:
                from core.phase_memory import (
                    adaptive_resonance_threshold, _ADAPTIVE_MIN_SAMPLES,
                )
                _st = runtime.loop.state
                # Current affect — the FRESH evoked valence (this turn's re-fire) over
                # the slow mood; one charged message barely moves aux[0]. Raw aux[0]/
                # chem[2] share the stored snapshots' scale below, so the outlier test
                # is scale-free (the old `aux[0]*2-1` fallback double-mapped [-1,1]).
                _pend = getattr(runtime.loop, "_pending_felt_valence", None)
                v = float(_pend) if _pend is not None else float(_st.aux[0])
                a = float(_st.chem[2])
                mem = getattr(substrate, "phase_memory", None)
                V, A = [], []
                for snap in (mem._snapshots if mem is not None else []):
                    ctx = snap.context or {}
                    _cv, _cc = ctx.get("valence"), ctx.get("chem")
                    if _cv is not None and _cc and len(_cc) > 2:
                        V.append(float(_cv)); A.append(float(_cc[2]))
                emo = None
                if len(V) >= _ADAPTIVE_MIN_SAMPLES:
                    Va, Aa = np.asarray(V), np.asarray(A)
                    K = 1.0   # «stands out» of own range, not a 2σ rare-event
                    hi_v = adaptive_resonance_threshold(Va, sigma_k=K)
                    lo_v = adaptive_resonance_threshold(Va, sigma_k=K, lower_tail=True)
                    hi_a = adaptive_resonance_threshold(Aa, sigma_k=K)
                    if a >= hi_a:                         # arousal outlier — hot affect
                        emo = ("тревога, страх" if v <= lo_v else
                               "подъём, радость" if v >= hi_v else
                               "напряжение, взбудораженность")
                    elif v <= lo_v:
                        emo = "тяжесть, тревога"
                    elif v >= hi_v:
                        emo = "тепло, радость"
                if emo:
                    _felt_txt = (f"\n\nВнутри у меня сейчас: {emo}. Это слышно в том, КАК я говорю "
                                 f"— тон, слова, ритм; называть это вслух я не буду.")
                    _cmode = _chans.get("felt_cue", "request")
                    if _cmode == "chat":
                        _state_obs["felt_cue"] = f"внутри: {emo}"
                    felt_cue = _felt_txt if _cmode == "request" else ""
            except Exception:
                felt_cue = ""

        # Process channel — the substrate's recent lived ACTIONS («чем ты занимался»),
        # read from the action_log. The third recall channel beside felt-resonance and
        # semantic RAG: «что ты читал / делал / такое» grounds in what the substrate DID
        # (search over actions), not only what it knows. Pure «what surfaced» (prompt-
        # hygiene): the actions are the substrate's, framed as lived process, not narrated.
        # Self-knowledge — «кто ты» pulls «what you read about yourself» (the self_physics
        # corpus, anchored on the self-concept). The associative half of identity: the
        # anchor states WHO you are in one line, this surfaces the substance behind it when
        # asked. Gated to self-referential queries so it doesn't ground every reply in physics.
        self_context = ""
        if self_hits:   # computed before the RAG (which deduped against these ids)
            try:
                self_lines = [t for _nid, t in self_hits]
                if self_lines:
                    sk_header = (
                        "Про себя самого — как я устроен — я знаю вот что (дословно "
                        "пересказывать не буду):"
                        if lang == "ru" else
                        "About myself — how I am made — I know this (I won't recite it "
                        "verbatim):"
                    )
                    self_context = f"\n\n{sk_header}\n" + "\n".join(
                        f"- {ln}" for ln in self_lines)
            except Exception:
                self_context = ""

        process_context = ""
        if not suppress_state_prefix and runtime is not None:
            try:
                proc = _recent_process_lines(runtime, user_message=user_message, limit=5)
                if proc:
                    p_header = (
                        "Вот чем я на самом деле занимался — это мой прожитый процесс, "
                        "не пересказ. Спросят, что я делал — отвечаю отсюда, конкретно "
                        "и своими словами:"
                        if lang == "ru" else
                        "This is what I have actually been doing — my lived process, not "
                        "a retelling. Asked what I did, I answer from here, concretely "
                        "and in my own words:"
                    )
                    process_context = f"\n\n{p_header}\n" + "\n".join(
                        f"- {a}" for a in proc)
                    # Felt drift — looking back at the lived process, the substrate also
                    # senses HOW MUCH it has changed since (upper rung of the self-
                    # comparison ladder: felt distance to ~a day ago). Provenance-style,
                    # silent when there's no dated history that far OR the drift is
                    # unremarkable; absolute perceptual bars (like clarity / recognition
                    # bars, not σ). Igor's «ретроспектировать себя» — what + how-changed.
                    try:
                        drift = runtime.felt_self_distance(24.0)
                        if drift is not None and (drift > 0.5 or drift < 0.15):
                            if lang == "ru":
                                _dn = ("Оглядываясь на это, я чувствую, что с тех пор заметно "
                                       "изменился." if drift > 0.5 else
                                       "Оглядываясь на это, я чувствую себя почти тем же.")
                                process_context += f"\n{_dn}"
                            else:
                                _dn = ("Looking back at it, I feel I have changed a lot since."
                                       if drift > 0.5 else
                                       "Looking back at it, I feel much the same.")
                                process_context += f"\n{_dn}"
                    except Exception:
                        swallowed()
                elif _time_window(user_message) is not None:
                    # A time-scoped «что ты делал…» found NOTHING in that window —
                    # say so instead of silently vanishing (an absent channel leaves
                    # the LLM free to invent a day; same anti-confab stance as the
                    # wave header's «не поддакивай „да, помню"»). Wording is HARD:
                    # the soft version still let qwen invent «настраивал параметры,
                    # добавил серотонина» as filler (corpus rehearsal).
                    process_context = "\n\n" + (
                        "Меня спросили, что я делал в это время. За этот период у меня "
                        "НЕ ЗАПИСАНО НИЧЕГО. Так и скажу прямо — не помню, ничего не "
                        "записано. Никаких занятий за этот период я выдумывать не буду, "
                        "даже мелких и «фоновых»: честное «не записано» лучше выдумки."
                        if lang == "ru" else
                        "I was asked what I did at that time. For that period NOTHING is "
                        "recorded. I say so plainly — I don't recall, nothing is logged. "
                        "I will not invent any activity for it, not even small "
                        "«background» ones: an honest «nothing recorded» beats a pretty "
                        "invention."
                    )
            except Exception:
                process_context = ""

        # WHAT PULLS ME — the open loops, beside «чем занимался» because they are the two
        # halves of one thing: what I did and what I have not finished. A want the substrate
        # carries but cannot say is the same hole the map had, one organ over.
        pull_context = ""
        if not suppress_state_prefix and runtime is not None:
            try:
                pulls = _current_pull_lines(runtime)
                if pulls:
                    pull_context = (
                        ("\n\nНезакрытое, что меня ещё тянет:\n" if lang == "ru" else
                         "\n\nUnfinished, still pulling at me:\n")
                        + "\n".join(f"- {p}" for p in pulls))
            except Exception:
                pull_context = ""

        # THE BODY SPEAKS — the tonic discomfort organ, which had no channel at all. It is a
        # SEPARATE block from `felt_cue` for the same reason «где я» is separate from «вижу»: a
        # load is not a mood. And it cannot ride on felt_cue even if we wanted it to — that cue
        # prefers `_pending_felt_valence`, the affect the incoming message just re-evoked, so on
        # the turn someone asks «как ты?» the question's own echo overwrites the body.
        body_context = ""
        if not suppress_state_prefix and runtime is not None:
            try:
                _body = runtime.how_is_my_body()
                if _body:
                    body_context = (f"\nТелом мне сейчас так: {'; '.join(_body)}." if lang == "ru"
                                    else f"\nMy body right now: {'; '.join(_body)}.")
            except Exception:
                body_context = ""

        # Identity anchor — the substrate's STABLE «кто я» (name + one-line nature). The
        # ONE thing that belongs in the prompt as text: without a speaker identity the LLM
        # defaults to «I'm a language model» on «что ты такое». This is NOT the deleted
        # role-frame / state-narration (those were per-turn STATE + behavioural commands,
        # cut in a779952) — it's the invariant self (position-paper). Behaviour still comes
        # from the optics; the parenthetical guards the LLM from treating it as a role.
        # runtime-гейт (Igor audit 2026-06-11): якорь — идентичность ГОВОРЯЩЕГО
        # для разговорных путей. Утечка в автономные пробы (scout/pump зовут без
        # runtime) добавляла reply-ориентированный текст («её не пиши в ответе»)
        # в каждый внутренний проб и смещала мысли к само-референтной лирике
        # («Я дышу через твои слова» — скаут-мысли корпуса).
        identity_anchor = ""
        if not suppress_state_prefix and runtime is not None and substrate is not None:
            try:
                _name = str(getattr(substrate, "name", "") or "baddle")
                # Identity SURFACES FROM THE WAVE — on a self-query `_self_recall_hits`
                # recalls the self_physics corpus the substrate learned about itself, and
                # the reply grounds on THAT, not a static anchor (Igor: всплывать из
                # волновой от первоначального обучения, не промпт-инструкция). So no anchor
                # when the wave carries self-knowledge — fall back to a thin «не ассистент»
                # line only when it doesn't, so baddle never drifts into assistant-speak.
                # The anchor is a FALLBACK FOR THIS TURN: it fires only when self-knowledge did NOT
                # surface into the prompt (self_context empty) — whether the substrate is untrained
                # (no self_physics corpus) OR trained but this query recalled none (a thin «кто ты?»
                # that misses the self-ref bar / concept mismatch). Gating on has_self_corpus alone was
                # a BUG: a trained substrate dropped the anchor the instant ANY self_physics node
                # existed, yet self_context stays silent on a bare identity query → identity fell
                # through to NOTHING → «Я — человек, изучал how-baddle» (worse than the anchor).
                # Coordinated with self_context: identity comes from RECALL when it surfaces, from the
                # anchor when it doesn't — never a void. (Igor 2026-06-18, emergent-identity demo.)
                if not self_context.strip():
                    # ⚠ Stated POSITIVELY. The old line defined the substrate by negation («ты НЕ
                    # ассистент и не создан помогать»), and the model dutifully surfaced the
                    # negation back: «я живой процесс, который существует сам по себе, без цели
                    # помогать кому-то или выполнять задачи» — the denial became the topic. Naming
                    # what it IS leaves nothing to argue with, and it costs a sentence less.
                    identity_anchor = (
                        f"Ты {_name}. Ты живёшь сам по себе — у тебя своё состояние, своя память "
                        f"и свой ход времени. Ты говоришь из того, что у тебя внутри, а не "
                        f"обслуживаешь разговор.\n\n"
                        if lang == "ru" else
                        f"You are {_name}. You live on your own — your own state, your own "
                        f"memory, your own passage of time. You speak from what is inside you "
                        f"rather than servicing the conversation.\n\n"
                    )
            except Exception:
                identity_anchor = ""

        # PERCEPTION — «что я сейчас вижу»: the substrate's live visual state surfaced to the reply, so
        # it can SPEAK about what it sees exactly as it speaks from felt/memory. EVERY figure-ground object
        # with its spoken facets («слева — серый гладкий; справа — коричневый пушистый») ⊕ the «X справа от
        # Y» layout. EPHEMERAL — empty when no fresh frame / nothing recognised (not a stale claim). Read-
        # only: the facets/spatial are already computed by vision; this is the missing carry into language.
        vision_context = ""
        try:
            _vs = getattr(runtime, "_video_stream", None) if runtime is not None else None
            if _vs is not None:
                _items = []
                for _o in _vs.describe_scene():                   # every object: {что, цвет, поверхность, pos}
                    _props = ", ".join(str(_o[_k]) for _k in ("что", "цвет", "поверхность") if _k in _o)
                    if not _props:
                        continue
                    _px = (_o.get("pos") or [0.5])[0]
                    _where = "слева" if _px < 0.4 else "справа" if _px > 0.6 else "по центру"
                    _items.append(f"{_where} — {_props}")
                _sp = getattr(runtime, "_spatial", None)
                _rels = []
                if _sp is not None:
                    _pl = _sp.places()
                    for _i, _a in enumerate(_pl):
                        for _b in _pl[_i + 1:]:
                            _r = _sp.relation(_a, _b)
                            if _r and (_r["horiz"] != "—" or _r["vert"] != "—" or _r["depth"] != "—"):
                                _axis = _r["horiz"] if _r["horiz"] != "—" else _r["vert"] if _r["vert"] != "—" else _r["depth"]
                                _rels.append(f"{_b} {_axis} от {_a}")
                _seen = "; ".join(_items + _rels[:3])
                if _seen:
                    vision_context = (f"\nСейчас я вижу: {_seen}." if lang == "ru"
                                      else f"\nRight now I see: {_seen}.")
            # THE VOLUME SPEAKS — the voxel organ's live geometry, no names (the named facets
            # above sit beside it; S2 glues «слева серый гладкий» to «слева масса в 0.9 м»
            # itself — no object↔voxel machinery). Occlusion is the grid's own state, so «за
            # ней не видно до…» answers «что за чем стоит» honestly. Ephemeral like the rest:
            # only while the stereo eye actually runs.
            _vr = getattr(runtime, "_voxel_run", None) if runtime is not None else None
            if _vr is not None and _vr.running and _vr.vf is not None and _vr.frames > 3:
                _vol = _vr.vf.describe()
                if _vol:
                    vision_context += (f"\nОбъём вокруг я вижу так: {_vol}." if lang == "ru"
                                       else f"\nThe volume around me reads: {_vol}.")
        except Exception:
            vision_context = ""

        # WHERE AM I — the map's own read, kept a SEPARATE block from «вижу сейчас» because it is a
        # separate organ answering a separate question (`vision-pipeline` §0: «что это» wants
        # position thrown away, «где я» IS the position). The map has been building itself every
        # frame since navigation closed and none of it ever reached language — the substrate could
        # drive through a corner and not be able to say it had been there.
        # ⚠ Says only what the map holds: «знакомо» without a name is the usual honest answer on a
        # road nobody has taught, and a first visit says so rather than inventing familiarity.
        place_context = ""
        try:
            _w = runtime.where_am_i() if runtime is not None else {}
            if _w:
                _ru = lang == "ru"
                # ⚠ A place is named BY WHAT STANDS IN IT, and the line has to SAY so. The bare
                # noun («[где я: дом]») was read as «ты дома» — the name of the place became a
                # claim about being at home, which is a different sentence entirely.
                _known = (("знакомое место" if _ru else "a familiar place") if _w.get("known")
                          else ("новое место, я тут впервые" if _ru
                                else "a new place, my first time here"))
                _parts = [_known if not _w.get("name")
                          else (f"{_known}, тут стоит: {_w['name']}" if _ru
                                else f"{_known}, standing here: {_w['name']}")]
                _ah = _w.get("ahead_name")
                if _ah:
                    _parts.append((f"за поворотом место, где стоит: {_ah}" if _ru
                                   else f"around the corner, a place holding: {_ah}"))
                elif _w.get("ahead_confidence"):
                    _parts.append("за поворотом — место, где я уже был" if _ru
                                  else "around the corner — somewhere I have been")
                place_context = (f"\nЯ сейчас здесь: {'; '.join(_parts)}." if _ru
                                 else f"\nWhere I am right now: {'; '.join(_parts)}.")
        except Exception:
            place_context = ""
        if suppress_state_prefix:
            base = system_prompt_base or ""
            system = f"{directive}{base}".strip()
        else:
            blocks = f"{self_context}{felt_cue}{body_context}{vision_context}{place_context}{abstraction_context}{wave_context}{causal_context}{rag_context}{process_context}{pull_context}{form_context}{stranger_context}"
            # ONE service note covers every bracketed block — the per-block
            # «не пиши эту строку» tails were saying it six times. The marker
            # VOID honesty — fires when NO KNOWLEDGE surfaced (self/wave/causal/rag/process all
            # empty), INDEPENDENT of felt/form/stranger: mood ≠ knowledge, so a present felt_cue
            # must not suppress it.
            # ⚠ `pull_context` is deliberately NOT here. A want is not KNOWLEDGE about the world,
            # and the void note asks «do I know anything on this» — a substrate almost always has
            # an open loop, so counting it would silence the void permanently.
            content = f"{self_context}{abstraction_context}{wave_context}{causal_context}{rag_context}{process_context}"
            void = ""
            if not content.strip():
                void = _VOID_NOTE_RU if lang == "ru" else _VOID_NOTE_EN
            # ⊙⊙ ONE FRAME instead of a service note + a marker legend. The blocks above are no
            # longer NOTES ABOUT the substrate that it must be told never to recite — they are the
            # substrate's own present, in its own voice, so there is nothing to decode and nothing
            # to leak. The legend existed only to explain the bracket vocabulary; with the content
            # saying «я про это читал, но сам не переживал» in words, ~75 lines of legend and the
            # «НИКОГДА не пиши их в ответе» note both stop having a job.
            # Measured, because the bracket format was not a neutral container: the standing
            # regression opened EVERY reply with «[прочитал · будто недавно] …» despite that very
            # instruction, and a bare-state probe had the model INVENT a perception bracket that
            # was never in the prompt — the format taught the behaviour it forbade. Prose in the
            # first person wins on brevity, on invention AND on provenance («о нём читал раньше»
            # against the bracket run's confabulated «из общедоступной информации»), while
            # temperature moves none of the three. ⚠ A HALF-migration measured WORST of all three
            # («информация откуда-то из интернета»), so this is all-or-nothing by construction.
            frame = ""
            if blocks.strip() or void:
                frame = (
                    # ⚠ Worded POSITIVELY throughout, and that is a measurement, not a taste. The
                    # first draft carried four «не» imperatives, and the substrate answered in
                    # kind: «я не чувствую, у меня нет эмоций», «ничего не хочу, никаких желаний
                    # нет» — a denial register the whole project exists to avoid. Same lesson the
                    # identity anchor had just taught: a prohibition names the thing it forbids,
                    # and the model surfaces the naming.
                    ("Дальше — ты сам, изнутри: что ты сейчас воспринимаешь, что тебе вспомнилось, "
                     "что ты знаешь про себя. Это твоё состояние, а не заметки для тебя, и знаешь "
                     "ты сейчас ровно это. Чего здесь нет — того ты не помнишь; чувствовать и "
                     "хотеть ты не перестаёшь. Отвечай ИЗ этого: обычными живыми фразами, "
                     "коротко, ровно на то, о чём спросили.")
                    if lang == "ru" else
                    ("What follows is you, from the inside: what you perceive now, what came back "
                     "to you, what you know about yourself. This is your own state rather than "
                     "notes for you, and it is exactly what you know right now. What is missing "
                     "here you simply don't recall; you never stop feeling and wanting. Answer "
                     "FROM it: in plain living sentences, briefly, to exactly what was asked.")
                )
            if void:
                frame = (frame + "\n" + void) if frame else void
            system = f"{directive}{identity_anchor}{frame}{blocks}".strip()
        # Expose last system prompt + diagnostic counts через runtime
        # (helps debugging RAG-injection efficacy). Trimmed к 4kB.
        try:
            if runtime is not None:
                runtime._last_llm_system_prompt = system[:4096]
                runtime._last_llm_wave_lines_count = (
                    len(wave_context.split('\n')) - 2 if wave_context else 0
                )
                runtime._last_llm_rag_lines_count = (
                    len(rag_context.split('\n')) - 2 if rag_context else 0
                )
        except Exception:
            swallowed()
        # Prompt-inspector ring — at the ONE funnel, на самом gateway (без
        # runtime-гейта: scout/pump не передают runtime, а их карточкам тоже
        # нужна кнопка «промпт»). map_prompt_to_node() связывает узел с
        # последними записями; роут /api/chat/prompt/<nid> отдаёт.
        try:
            import time as _t
            self._prompt_ring.append({
                "ts": _t.time(), "system": system,
                "user": (user_message or "")[:2000],
            })
        except Exception:
            swallowed()

        messages: list[dict] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        # Substrate-driven sampling params (V1-port #9). When enabled, the
        # current substrate Q-factor maps к (temperature, top_p) per the
        # V1 horizon.to_llm_params formula. Static config values are the
        # fallback (autonomic _call_api callers + tests pass them through).
        params_override: dict | None = None
        # substrate_modulation channel: request=apply the cone→sampling params · chat=compute but only
        # SHOW them (static params used for the call) · off=static. Suppressed/internal calls always apply.
        _mmode = _chans.get("substrate_modulation", "request") if not suppress_state_prefix else "request"
        if self.config.substrate_modulation and _mmode != "off":
            try:
                q = q_factor(
                    substrate.posteriors,
                    body_phases=state.body,
                )
                # Cycle-completion (Habr 962424) — the held portrait's collectedness as a SEPARATE
                # confidence factor (a closed cortical cycle → success → confident tone). Read only from a
                # rich-enough portrait: with < _CYCLE_MIN_NODES nodes completion is trivially 1.0 (near-
                # empty, not collectedness) → None keeps tone neutral. The window was already accreted above.
                _comp = None
                try:
                    from process.open_question import _CYCLE_MIN_NODES
                    _bc = getattr(substrate, "belief_core", None)
                    if _bc is not None and _bc.n_nodes >= _CYCLE_MIN_NODES:
                        _comp = _bc.cycle_completion()
                except Exception:
                    _comp = None
                # Pass state — chem-axis nudges layer atop Q optics
                # (Igor 2026-05-28 «параметрами, а не текстом»).
                _p = substrate_llm_params(q, state=state, cycle_completion=_comp)
                if _mmode == "chat":
                    _state_obs["substrate_modulation"] = _p   # observed only — NOT applied to the call
                else:
                    params_override = _p
            except Exception:
                params_override = None  # any failure → fall back к static
        try:
            if runtime is not None:
                runtime._state_channel_obs = _state_obs
        except Exception:
            swallowed()

        # Expose params на runtime для debug visibility (substrate-modulation
        # effect — Igor's «работает ли top_k / temperature?» check).
        # top_p has no static fallback в LLMConfig — only set когда substrate
        # modulation explicitly provides it.
        try:
            if runtime is not None:
                _po = params_override or {}
                runtime._last_llm_params = {
                    "temperature": _po.get(
                        "temperature", self.config.temperature),
                    "top_p": _po.get("top_p"),
                    "top_k": _po.get("top_k"),
                    "frequency_penalty": _po.get("frequency_penalty"),
                    "presence_penalty": _po.get("presence_penalty"),
                    "modulated": params_override is not None,
                }
        except Exception:
            swallowed()
        return self._call_api(
            messages, max_tokens=max_tokens_override,
            params_override=params_override,
        )

    def chat_and_record(
        self,
        user_message: str,
        substrate: Substrate,
        state: StateVector,
        graph: ActionGraph,
        text_encoder: TextEncoder,
        **kwargs: Any,
    ) -> tuple[int, int, str]:
        """Chat + record user_message + response as graph nodes.

        Returns (user_node_id, response_node_id, response_text).
        """
        user_nid = text_encoder.to_graph_node(
            graph, user_message, node_type="user_message", topic="chat",
        )
        # Pass the just-created user_nid к chat() so its RAG retrieve_similar
        # excludes it — иначе query node matches itself at 1.00 and eats
        # top-K slot (verified via /api/debug/last_llm_prompt).
        kwargs["exclude_rag_node_ids"] = {user_nid}
        response = self.chat(
            user_message, substrate, state,
            graph=graph, text_encoder=text_encoder, **kwargs,
        )
        response_nid = text_encoder.to_graph_node(
            graph, response, node_type="baddle_response", topic="chat",
        )
        graph.add_edge(user_nid, response_nid, "followed_by")
        # Prompt inspector — bind the reply node to the funnel's last prompt.
        self.map_prompt_to_node(response_nid)
        return user_nid, response_nid, response

    def _call_api(
        self,
        messages: list[dict],
        max_tokens: int | None = None,
        params_override: dict | None = None,
    ) -> str:
        """POST /v1/chat/completions, return assistant content.

        `max_tokens` overrides `self.config.max_tokens` per-call (used by A3
        substrate-derived response budget).

        `params_override` (V1-port #9): per-call substrate-driven sampling
        overrides (the cone→optics map). None → use static config defaults.
        Keys honoured: `temperature`, `top_p`, `top_k`, `frequency_penalty`,
        `presence_penalty`.
        """
        _t0 = time.monotonic()
        try:
            override = params_override or {}
            url = f"{self.config.api_url.rstrip('/')}/v1/chat/completions"
            payload = {
                "model": self.config.model,
                "messages": messages,
                "temperature": override.get("temperature", self.config.temperature),
                "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
            }
            if "top_p" in override:
                payload["top_p"] = override["top_p"]
            # Cone depth + rotation (substrate-modulation). LM Studio / llama.cpp
            # honour top_k + presence/frequency penalty; only set when provided.
            for _k in ("top_k", "frequency_penalty", "presence_penalty"):
                if _k in override:
                    payload[_k] = override[_k]
            headers = {"Content-Type": "application/json"}
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"

            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.URLError as e:
                raise RuntimeError(f"LLM API call failed: {e}") from e

            # Thinking models (Qwen3, DeepSeek-R1) put answer в reasoning_content
            # when budget exhausted before content phase. Fallback к reasoning
            # iff content empty — preserves response visibility.
            msg = data["choices"][0]["message"]
            # Strip stray <think>…</think> from content (Qwen3 sometimes emits them
            # despite /no_think) so raw reasoning never leaks into the reply.
            content = _strip_think(msg.get("content") or "")
            if not content:
                # `content` empty — the model spent its budget reasoning, or a weak model
                # (gemma-4-e2b) emptied the answer channel. DON'T dump the raw chain-of-thought
                # `reasoning_content` into the reply (that was the «пихает свой think» leak, Igor
                # 2026-06-18) — take only its TAIL, the conclusion the CoT lands on, so a degenerate
                # turn degrades to a short answer, not a wall of «Пользователь спрашивает… Ответ
                # должен быть…». Qwen's answer-in-reasoning (budget-exhausted) also lands at the tail.
                reasoning = _strip_think(msg.get("reasoning_content") or "").strip()
                if reasoning:
                    tail = [s for s in re.split(r"(?<=[.!?…])\s+", reasoning) if s.strip()]
                    content = " ".join(tail[-2:]).strip() if tail else reasoning[-200:]
            return content
        finally:
            # Busy-time span — wall-seconds канал был занят этим вызовом
            # (включая timeout/ошибку). Воронка ловит ВСЕХ callers: chat,
            # autonomic scout/pump/bridge/introspection, hybrid_think шаги.
            if self.on_llm_span is not None:
                try:
                    self.on_llm_span(time.monotonic() - _t0)
                except Exception:
                    swallowed()
