"""LLM gateway — conditional caller для substrate-aware response generation.

Wraps OpenAI-compatible HTTP API (LM Studio default; works с OpenAI, vLLM,
любым /v1/chat/completions-compatible endpoint).

Builds the system prompt from what the substrate itself holds: what resonated in the hippocampus
(`_wave_resonance_lines`), what the field holds and expects (words, chunks, `W_asym`), the felt moment.
⊗ 09-12: graph RAG, the self-knowledge channel and the embedder are gone — the field is the memory.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.phase_memory import (
    _FELT_RECENT_WINDOW_TS, adaptive_resonance_threshold, circular_similarity, phase_proximity,
)
from core.projections import q_factor, substrate_llm_params
from core.soul import Substrate
from core.state_vector import StateVector
from process.chat import is_text_polluted, word_of
from utils.swallow import swallowed


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove stray `<think>…</think>` blocks a thinking model (Qwen3/R1) may emit
    despite the `/no_think` directive — they must never leak into the chat reply."""
    return _THINK_RE.sub("", text or "").strip()


# The held portrait's cycle completion is read only from a rich-enough portrait: with fewer
# nodes than this it is trivially 1.0 (near-empty, not collectedness) and the tone stays neutral.
_CYCLE_MIN_NODES = 3


@dataclass
class LLMConfig:
    api_url: str = "http://localhost:1234"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    # The ONE output cap (GENERATION ceiling — NOT the context window: the prompt
    # is bounded only by the server's context, e.g. LM Studio's 32k, and we never
    # truncate it on our side). A CEILING, not a target — a high value never makes
    # replies longer, it only stops them being TRUNCATED mid-answer (Igor's most-hated).
    # This bootstrap default is overridden by data/v2/runtime_config.json / Settings
    # (Igor runs 32k). Headroom matters for a VERBOSE reasoner (gemma-4-e2b): its
    # reasoning_content + content are BOTH output, so too low a cap empties
    # `content` → the reasoning-fallback in `_call_api`. (Igor 2026-06-18.)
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


def _resonant_snaps(query_code, substrate: Substrate) -> "list[tuple[float, object]]":
    """Shared text-resonance retrieval — encode the message, scan text-bound
    phase_memory snaps, score by circular_similarity, keep substrate-relative
    outliers (mean + 2σ), sort desc. Returns [(sim, snap)].

    The retrieval body behind `_wave_resonance_lines` (bullets + dialog-RPE refs).
    Pre-filter keeps only text-bound snaps whose phase dim matches the query (skips
    audio / body+tw / old-dim snaps); without it the 1000s of auto-observer snaps eat
    the top-K budget.
    """
    memory = substrate.phase_memory
    if len(memory) < 3:
        return []

    if query_code is None:
        return []
    text_phases = np.asarray(query_code, dtype=float) % (2 * np.pi)

    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text or is_text_polluted(text):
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
    обсуждали» (Igor 2026-06-11) — an internal thought is NOT a conversation.
    Read sources: `ingest_book`'s default «book», the etalon and tract readings
    («etalon:meori», «tracts:meori:{i}») and the self-physics («self:physics»)."""
    src = str(ctx.get("source", ""))
    return ("я про это читал, но сам не переживал" if src.startswith(("book", "etalon:", "tracts:", "self:"))
            else "мне это говорил собеседник" if src == "user_message"
            else "я сам до этого додумался, вслух этого не было" if src == "settled_thought"
            else "")


_VOID_NOTE_RU = (
    "По этому у меня в памяти и в опыте ПУСТО — не всплыло ни одного фрагмента. Если "
    "спросили общеизвестное (вроде столицы страны) — отвечу коротко. Но если спрашивают "
    "про КОНКРЕТНЫЙ мир, людей, вещи или события, которых я не помню и не читал — я их "
    "не описываю и не придумываю ни единой детали: честно скажу, что об этом у меня "
    "ничего нет и я с этим не сталкивался. Любая выдуманная подробность здесь — ошибка, "
    "даже красивая. И я НИКОГДА не приписываю выдумку своим воспоминаниям или прочитанному."
)


def _wave_resonance_lines(query_code, runtime: Any, substrate: Substrate, top_k: int = 3) -> list[str]:
    """Retrieve the phase_memory snaps resonant with the query's code (`process.chat.text_code`:
    the superposition of its words' codes) — «волновой ответ», what the substrate recalls at
    this stimulus, surfaced to the LLM context as first-person lines. Returns formatted lines
    or an empty list. Retrieval: circular_similarity + substrate-relative adaptive cutoff
    (`mean + 2σ` outlier criterion on the candidate distribution).
    """
    scored = _resonant_snaps(query_code, substrate)

    lines: list[str] = []
    chosen_refs: list = []     # exposed для dialog RPE LTP/LTD
    seen_texts: set[str] = set()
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
            _now = float(runtime.loop.ts)
            _obj = _now - float(snap.ts)
            _base = substrate.phase_memory.mark_rate()
            if _base and _obj > _FELT_RECENT_WINDOW_TS:
                _r = (substrate.phase_memory.marks_between(float(snap.ts), _now)
                      / _base) / _obj
                felt_when = ("по ощущению это было давно" if _r >= 1.5
                             else "мне кажется, это было недавно" if _r <= 0.5 else "")
        except Exception:
            swallowed()
        # FIRST PERSON, NOT A BRACKET. The bracketed tag taught the model to EMIT brackets: the
        # standing regression opened every single reply with «[прочитал · будто недавно] …», and a
        # bare-state probe had it INVENT a perception block that was never in the prompt. Measured
        # three ways (brevity · invention · provenance), prose in the substrate's own voice wins on
        # all three, and temperature moves none of them — the FORMAT was the cause, not the optics.
        tag = ", ".join(x for x in (prov, felt, felt_when) if x)
        prefix = f"{tag} — " if tag else ""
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
            swallowed()
        lines.append(f"  • {prefix}{text_str[:140]}{where}")
        chosen_refs.append(snap)
        if len(lines) >= top_k:
            break
    # Expose chosen snaps as the «what influenced this response» refs for the
    # dialog-level RPE LTP/LTD on the next turn.
    runtime._last_chain_snap_refs = list(chosen_refs)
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
    memory = substrate.phase_memory
    if len(memory) < 5:
        return []

    try:
        current = np.asarray(
            runtime._state_phase_signature(), dtype=float,
        ) % (2 * np.pi)
    except Exception:
        swallowed()
        return []
    if current.size == 0:
        return []
    _n_w = int(current.shape[0])
    _w = np.array([1.0] * min(3, _n_w) + [2.0] * max(0, _n_w - 3), dtype=float)   # аффект весит вдвое против фазы тела

    # «Похожие моменты» must be PAST moments — snaps from the current recent
    # stretch (the felt-time boundary, same constant the recall-distance tag
    # uses) trivially self-match the present state and surfaced the message
    # the user JUST typed as its own «similar past moment».
    _now_ts = float(runtime.loop.ts)

    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        if _now_ts - float(snap.ts) < _FELT_RECENT_WINDOW_TS:
            continue
        ctx = snap.context or {}
        sp = ctx.get("state_phases")
        if not sp:
            continue
        sp_arr = np.asarray(sp, dtype=float)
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
    sims_arr = np.asarray([s[0] for s in scored], dtype=float)
    effective_min = adaptive_resonance_threshold(
        sims_arr, sigma_k=1.0, min_samples=5, robust=True,
    )
    hits = [(sim, snap) for (sim, snap) in scored if sim >= effective_min]
    hits.sort(key=lambda x: -x[0])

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
        # Same provenance tag as the wave channel — a state-resonant book snap
        # must not surface attribution-less either (same confab class).
        _prov = _provenance_tag(ctx)
        # first person like every other line — a leftover bracket here was enough to put one
        # back into the prompt, and the format is what teaches the model to emit brackets
        _prefix = f"{_prov} — " if _prov else ""
        lines.append(f"  • {_prefix}{text[:140]}")

    return lines


class LLMGateway:
    """Conditional LLM caller. OpenAI-compatible HTTP API.

    Not singleton — instantiate как needed. Uses urllib (no SDK dependency).
    """

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()

    def chat(
        self,
        user_message: str,
        substrate: Substrate,
        state: StateVector,
        runtime: Any | None = None,
        history: list[dict] | None = None,
        query_code: Any = None,
        wave_lines: list[str] | None = None,
    ) -> str:
        """Chat round. System prompt = identity anchor + frame + what the substrate holds now,
        in its own voice: body, sight, place, the theme it holds, what resonated in the
        hippocampus (wave resonance ⊕ felt-similar moments), the causal completion of the
        last heard word. Otherwise the state reaches the reply ONLY through the sampling
        optics (`substrate_llm_params`), never as narrated state or a «behave like» line.

        `history` — prior {role, content} messages, inserted between the system prompt and
        the current user message (session threading); None = single-turn (the settled-thought
        voice, chunk naming, the listening reply).

        `wave_lines` — the hippocampal resonance the caller already computed this turn
        (`process.chat.execute` does it once); None → computed here from `query_code` when
        one is given.
        """
        # Layer 2 energy depletion (docs/substrate-autonomous-life.md) —
        # every LLM call costs energy. Push-based at the single network
        # bottleneck. Substrate gets «tired когда работает», pulled toward
        # recovery corridor via baseline modulation. Recovers idle в
        # MainLoop.tick.
        from core.diffusion_dynamics import ENERGY_COST_LLM_CALL
        substrate.energy = max(0.0, substrate.energy - ENERGY_COST_LLM_CALL)

        # Wave resonance — what phase_memory recalls at the query. Internal substrate
        # context, NOT an output template (no sim scores, so the LLM never echoes «(0.83) …»).
        wave_context = ""
        if ((wave_lines is not None or query_code is not None) and runtime is not None
                and len(substrate.phase_memory) > 0
                and not runtime._last_self_estranged):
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
            if wave_lines is None:
                wave_lines = _wave_resonance_lines(query_code, runtime, substrate, top_k=3)
            if wave_lines:
                # PROVENANCE framing — each line says IN THE SUBSTRATE'S OWN
                # WORDS how it is known. This is what closes the «помнишь, я…?»
                # confabulation (book content stays «я про это читал», never «я
                # это пережил»). No legend explains it any more: the phrasing IS
                # the explanation. The anti-confab tail here is unconditional and
                # stays worded HARD (the soft version measurably let qwen agree
                # «да, помню»).
                header = (
                    "Мне на это вспомнилось вот что. "
                    "Если того, о чём спрашивают, среди этого НЕТ (особенно на «помнишь, как "
                    "мы…?») — я так прямо и скажу, что не припоминаю, а не поддакну из "
                    "вежливости.")
                wave_context = f"\n\n{header}\n" + "\n".join(wave_lines)

        # State-resonance — past felt-similar moments: the substrate's current state
        # resonates with past phase_memory snaps recorded under a similar felt
        # configuration. Quiet when the current state is common or the past sparse.
        # См. state_resonance_lines docstring.
        if runtime is not None and len(substrate.phase_memory) >= 5:
            try:
                state_lines = state_resonance_lines(
                    runtime, substrate, top_k=3,
                )
                if state_lines:
                    s_header = ("Мне вспоминаются похожие моменты — они мне фон, дословно я их "
                                "не пересказываю.")
                    wave_context += (
                        f"\n\n{s_header}\n" + "\n".join(state_lines)
                    )
            except Exception:
                swallowed()

        # поле продолжает последнее слово само: один направленный шаг по `W_asym` вперёд и назад
        causal_context = ""
        if runtime is not None:
            try:
                _lh = runtime._last_heard
                _bcc = substrate.belief_core
                if _lh is not None and _bcc.n_nodes >= 2:
                    comp = _bcc.causal_completion(_lh[1])
                    parts = []
                    if comp.get("cause"):
                        parts.append(f"- перед «{_lh[0]}» у меня обычно стоит «{word_of(comp['cause'][0])}»")
                    if comp.get("effect"):
                        parts.append(f"- после «{_lh[0]}» само собой ждёт «{word_of(comp['effect'][0])}»")
                    if parts:
                        causal_context = ("\n\nМоё поле само продолжает последнее услышанное слово:\n"
                                          + "\n".join(parts))
            except Exception:
                swallowed()

        # о чём мысль как целое — что держит окно: слова и темы-чанки, которые поле свернуло само
        abstraction_context = ""
        try:
            _bc = substrate.belief_core
            _theme = [str(w) for w in (runtime._theme if runtime is not None else [])][:6]
            _names = []
            for _k in _bc.held_keys()[:10]:
                if str(_k).startswith("слово:"):
                    _nm = word_of(_k)
                    if _nm not in _names and _nm not in _theme:
                        _names.append(_nm)
            _parts = []
            if _theme:
                _parts.append("о чём: " + ", ".join(_theme))          # что выступает из привычной компании
            if _names:
                _parts.append("держится: " + ", ".join(_names[:6]))
            if _parts:
                abstraction_context = ("\n\nМоя мысль сейчас в целом про это, и говорю я "
                                       "с этого уровня:\n" + " · ".join(_parts))
        except Exception:
            swallowed()

        # Qwen3 directive — suppress reasoning_content phase.
        # Other models ignore the token.
        directive = "/no_think\n" if self.config.no_think else ""

        # NO self-frame, NO state narration. The substrate's state shapes the
        # reply ONLY through sampling optics (Q-factor → temperature/top_p), never
        # as prompt text. The old self-frame both narrated the state («это твоё
        # состояние, отвечай из него») AND issued behavioural commands («звучи
        # мягче / ярче») that just duplicated the optics — both dropped
        # (Igor 2026-06-04, «состояние не передаём текстом, не „веди себя так“»).
        # How it sounds comes from the params, what it says from its own memory.

        # THE BODY SPEAKS — the tonic discomfort organ. Its own block for the same reason
        # «где я» is separate from «вижу»: a load is not a mood.
        body_context = ""
        if runtime is not None:
            try:
                _body = runtime.how_is_my_body()
                if _body:
                    body_context = f"\nТелом мне сейчас так: {'; '.join(_body)}."
            except Exception:
                swallowed()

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
        if runtime is not None:
            _name = str(substrate.name or "baddle")
            # якорь личности — сказано ПОЛОЖИТЕЛЬНО (отрицание «ты не ассистент» модель возвращала темой)
            identity_anchor = (
                    f"Ты {_name}. Ты живёшь сам по себе — у тебя своё состояние, своя память "
                    f"и свой ход времени. Ты говоришь из того, что у тебя внутри, а не "
                    f"обслуживаешь разговор.\n\n"
                )

        # WHERE AM I — the map's own read, kept a SEPARATE block from «вижу сейчас» because it is a
        # separate organ answering a separate question (`docs/vision-laws.md` §3: «что это» wants
        # position thrown away, «где я» IS the position). The map has been building itself every
        # frame since navigation closed and none of it ever reached language — the substrate could
        # drive through a corner and not be able to say it had been there.
        # ⚠ Says only what the map holds: «знакомо» without a name is the usual honest answer on a
        # road nobody has taught, and a first visit says so rather than inventing familiarity.
        place_context = ""
        try:
            _w = runtime.where_am_i() if runtime is not None else {}
            if _w:
                # ⚠ A place is named BY WHAT STANDS IN IT, and the line has to SAY so. The bare
                # noun («[где я: дом]») was read as «ты дома» — the name of the place became a
                # claim about being at home, which is a different sentence entirely.
                _known = "знакомое место" if _w.get("known") else "новое место, я тут впервые"
                _parts = [_known if not _w.get("name") else f"{_known}, тут стоит: {_w['name']}"]
                _ah = _w.get("ahead_name")
                if _ah:
                    _parts.append(f"за поворотом место, где стоит: {_ah}")
                elif _w.get("ahead_confidence"):
                    _parts.append("за поворотом — место, где я уже был")
                place_context = f"\nЯ сейчас здесь: {'; '.join(_parts)}."
        except Exception:
            swallowed()
        blocks = f"{body_context}{place_context}{abstraction_context}{wave_context}{causal_context}"
        # VOID honesty — fires when NO KNOWLEDGE surfaced (abstraction / wave / causal all empty),
        # INDEPENDENT of body / sight / place: a felt body is not knowledge, so its presence must
        # not suppress the note.
        content = f"{abstraction_context}{wave_context}{causal_context}"
        void = ""
        if not content.strip():
            void = _VOID_NOTE_RU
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
                "Дальше — ты сам, изнутри: что ты сейчас воспринимаешь, что тебе вспомнилось, "
                "что ты знаешь про себя. Это твоё состояние, а не заметки для тебя, и знаешь "
                "ты сейчас ровно это. Чего здесь нет — того ты не помнишь; чувствовать и "
                "хотеть ты не перестаёшь. Отвечай ИЗ этого: обычными живыми фразами, "
                "коротко, ровно на то, о чём спросили."
            )
        if void:
            frame = (frame + "\n" + void) if frame else void
        system = f"{directive}{identity_anchor}{frame}{blocks}".strip()
        if runtime is not None:
            runtime._last_llm_system_prompt = system[:4096]    # window for the probes and the tsar run

        messages: list[dict] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        # Substrate-driven sampling params (V1-port #9). When enabled, the
        # current substrate Q-factor maps к (temperature, top_p) per the
        # V1 horizon.to_llm_params formula. Static config values are the fallback.
        params_override: dict | None = None
        if self.config.substrate_modulation:
            try:
                # ⊙ ОСТРОТА, А НЕ ЭРУДИЦИЯ: конус ведёт `q` ОТНОСИТЕЛЬНО своего обычного
                # (`Runtime._cone_q`, 08-11) — абсолютный живёт в нижних 4% шкалы и держал речь
                # на одной температуре. Без рантайма (голый вызов) остаётся прежний абсолют.
                q = (runtime._cone_q() if runtime is not None
                     else q_factor(substrate.posteriors, body_phases=state.body))
                # Cycle-completion (Habr 962424) — the held portrait's collectedness as a SEPARATE
                # confidence factor (a closed cortical cycle → success → confident tone). Read only from a
                # rich-enough portrait (`_CYCLE_MIN_NODES`) → None keeps tone neutral.
                _comp = None
                try:
                    _bc = substrate.belief_core
                    if _bc.n_nodes >= _CYCLE_MIN_NODES:
                        _comp = _bc.cycle_completion()
                except Exception:
                    swallowed()
                # Pass state — chem-axis nudges layer atop Q optics
                # (Igor 2026-05-28 «параметрами, а не текстом»).
                params_override = substrate_llm_params(q, state=state, cycle_completion=_comp)
            except Exception:
                swallowed()   # any failure → fall back to the static config

        # Expose params на runtime для debug visibility (substrate-modulation
        # effect — Igor's «работает ли top_k / temperature?» check).
        # top_p has no static fallback в LLMConfig — only set когда substrate
        # modulation explicitly provides it.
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
        return self._call_api(messages, params_override=params_override)

    def chat_and_record(self, user_message: str, substrate: Substrate, state: StateVector,
                        runtime: Any, **kwargs: Any) -> tuple[int, int, str]:
        """Круг с записью обеих реплик в ленту рантайма. Возвращает (индекс входа, индекс ответа, ответ)."""
        user_idx = runtime._record_turn("user", user_message)
        response = self.chat(user_message, substrate, state, runtime=runtime, **kwargs)
        response_idx = runtime._record_turn("baddle", response)
        return user_idx, response_idx, response

    def _call_api(
        self,
        messages: list[dict],
        params_override: dict | None = None,
    ) -> str:
        """POST /v1/chat/completions, return assistant content.

        `params_override` (V1-port #9): per-call substrate-driven sampling
        overrides (the cone→optics map). None → use static config defaults.
        Keys honoured: `temperature`, `top_p`, `top_k`, `frequency_penalty`,
        `presence_penalty`.
        """
        override = params_override or {}
        url = f"{self.config.api_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": override.get("temperature", self.config.temperature),
            "max_tokens": self.config.max_tokens,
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
